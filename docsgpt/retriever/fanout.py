"""Shared helpers for fanning one query out across several vector stores.

Attaching N sources used to cost N query embeddings and N serial round trips.
The pieces here collapse that to one embedding plus one bounded, order-
preserving thread pool, and are reused by :mod:`docsgpt.retriever.classic_rag`
and :mod:`docsgpt.services.search_service` so both paths behave the same.
"""

from __future__ import annotations

import contextvars
import logging
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple, TypeVar

from docsgpt import tracing
from docsgpt.core import log_context
from docsgpt.core.settings import settings
from docsgpt.tracing.retrieval import (
    mark_retrieval_degraded,
    mark_retrieval_partial,
    start_embedding_span,
)
from docsgpt.vectorstore.base import SOURCE_DEADLINE_KWARG

logger = logging.getLogger(__name__)

# Fallback fan-out width when ``RETRIEVAL_MAX_PARALLEL_SOURCES`` is unset.
DEFAULT_MAX_PARALLEL_SOURCES = 4

# Fallback total deadline when ``RETRIEVAL_SOURCE_TIMEOUT`` is unset. Zero
# means "wait for every source", the behaviour before the deadline existed.
DEFAULT_SOURCE_TIMEOUT = 30.0

# Attributes the vector stores keep their embeddings object on, in the order
# they are probed. Stores that build embeddings inline (elasticsearch)
# expose none of them and are handled by the ``_get_embeddings`` fallback.
EMBEDDING_ATTRS = ("_embedding", "_embeddings", "embeddings")

Job = TypeVar("Job")
Result = TypeVar("Result")


def max_parallel_sources(n_sources: int, settings_obj: Any = None) -> int:
    """Worker count for the per-source fan-out, bounded by the source count.

    Args:
        n_sources: Number of sources about to be searched.
        settings_obj: Settings to read ``RETRIEVAL_MAX_PARALLEL_SOURCES`` from;
            defaults to the global settings.

    Returns:
        int: Worker count, at least 1 and never above ``n_sources``.
    """
    config = settings if settings_obj is None else settings_obj
    configured = getattr(
        config, "RETRIEVAL_MAX_PARALLEL_SOURCES", DEFAULT_MAX_PARALLEL_SOURCES
    )
    try:
        configured = int(configured)
    except (TypeError, ValueError):
        configured = DEFAULT_MAX_PARALLEL_SOURCES
    return max(1, min(configured, n_sources))


def store_embeddings(docsearch) -> Optional[Any]:
    """Return the embeddings object a vector store searches with, if any."""
    for attr in EMBEDDING_ATTRS:
        embedder = getattr(docsearch, attr, None)
        if embedder is not None and hasattr(embedder, "embed_query"):
            return embedder
    getter = getattr(docsearch, "_get_embeddings", None)
    if callable(getter):
        try:
            return getter(settings.EMBEDDINGS_NAME, settings.EMBEDDINGS_KEY)
        except Exception as e:
            logger.debug("Could not resolve store embeddings: %s", e)
    return None


def embed_questions(docsearch, questions: Iterable[str]) -> Dict[str, List[float]]:
    """Embed each distinct query once for the whole retrieval.

    See :func:`_embed_questions`, which also reports why embedding failed.

    Args:
        docsearch: Any store of the retrieval; only its embedder is used.
        questions: Queries to embed (duplicates are embedded once).

    Returns:
        dict: ``{question: vector}``, or ``{}`` when no embedder is reachable
        or embedding fails.
    """
    return _embed_questions(docsearch, questions)[0]


def _embed_questions(
    docsearch, questions: Iterable[str]
) -> Tuple[Dict[str, List[float]], Optional[BaseException]]:
    """Embed each distinct query once for the whole retrieval.

    Every source of one retrieval shares a single embeddings config
    (``settings.EMBEDDINGS_NAME`` is global — nothing per-source overrides it),
    so a vector computed with one store's embedder is valid for all of them.
    That turns N sources from N query embeddings into one.

    Args:
        docsearch: Any store of the retrieval; only its embedder is used.
        questions: Queries to embed (duplicates are embedded once).

    Returns:
        tuple: ``({question: vector}, None)``; or ``({}, None)`` when no
        embedder is reachable and ``({}, error)`` when embedding fails. Either
        way every store then embeds its own query, exactly as before.
    """
    embedder = store_embeddings(docsearch)
    if embedder is None:
        return {}, None
    distinct = list(dict.fromkeys(questions))
    span = start_embedding_span(
        settings.EMBEDDINGS_NAME,
        inputs=len(distinct),
        **{"docsgpt.embeddings_backend": type(embedder).__name__},
    )
    try:
        vectors = {question: embedder.embed_query(question) for question in distinct}
    except Exception as e:
        span.end(error=e)
        if _same_text_would_fail_again(e):
            logger.warning(
                "Query embedding failed (%s); not re-sending it once per store.", e
            )
        else:
            logger.warning(
                "Query embedding failed (%s); each store will embed its own.", e
            )
        return {}, e
    span.end()
    return vectors, None


def _error_chain(error: BaseException) -> Iterator[BaseException]:
    """``error`` and everything it wraps, each once."""
    seen = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _same_text_would_fail_again(error: BaseException) -> bool:
    """True when the embedder itself failed, not one store.

    Every store of a retrieval embeds with the same embedder, so after a 5xx,
    a timeout or a connection error the same text fails again -- and sending
    it once per store multiplies the load that likely caused the failure: an
    oversized query that OOM-killed the embedder was re-sent N more times, in
    parallel. Anything else (a 4xx, a malformed response) keeps the per-store
    fallback.
    """
    import requests

    for exc in _error_chain(error):
        if isinstance(exc, (requests.Timeout, requests.ConnectionError, TimeoutError, ConnectionError)):
            return True
        if type(exc).__name__ in ("APITimeoutError", "APIConnectionError"):
            # The OpenAI client's own transport errors.
            return True
    status = _status_code(error)
    return status is not None and status >= 500


def _status_code(error: BaseException) -> Optional[int]:
    """The HTTP status behind ``error`` or anything it wraps, if there is one."""
    for exc in _error_chain(error):
        for holder in (exc, getattr(exc, "response", None)):
            status = getattr(holder, "status_code", None)
            if isinstance(status, int):
                return status
    return None


def _report_degraded(error: Optional[BaseException], source_count: int, *, searched: bool = True) -> None:
    """Log and trace a retrieval that will answer from no context at all.

    The query embed failed and either every source search failed after it or,
    when the embedder itself failed, no search ran. Either way the turn goes
    on with nothing retrieved. Each piece alone is a WARNING or a per-source
    ERROR; this is the one event that says the retrieval as a whole came back
    empty because of it. The same event covers a deadline every source
    exceeded: then there is no embedding error, only timed-out searches.

    Args:
        error: Why the query embed failed, or ``None`` when the sources
            themselves all failed or timed out.
        source_count: Sources the retrieval covered.
        searched: Whether the per-source searches ran (and all failed).
    """
    status_code = _status_code(error) if error is not None else None
    ctx = log_context.snapshot()
    if error is not None:
        logger.error(
            "retrieval_degraded status_code=%s source_count=%d activity_id=%s user_id=%s: "
            "query embedding failed (%s) and %s; answering without retrieved context",
            status_code,
            source_count,
            ctx.get("activity_id"),
            ctx.get("user_id"),
            error,
            "every source search failed" if searched else "no source was searched",
            extra={
                "event": "retrieval_degraded",
                "status_code": status_code,
                "source_count": source_count,
            },
        )
    else:
        logger.error(
            "retrieval_degraded status_code=%s source_count=%d activity_id=%s user_id=%s: "
            "every source search failed or timed out; answering without retrieved context",
            status_code,
            source_count,
            ctx.get("activity_id"),
            ctx.get("user_id"),
            extra={
                "event": "retrieval_degraded",
                "status_code": status_code,
                "source_count": source_count,
            },
        )
    mark_retrieval_degraded(status_code=status_code)


def _report_source_timeout(
    timed_out_labels: List[Any],
    *,
    succeeded: int,
    source_count: int,
    timeout_seconds: float,
) -> None:
    """Log and trace sources abandoned at the total deadline.

    One warning per fan-out (not one per source) carrying every abandoned
    source, so a partial retrieval and a total failure are distinguishable in
    the logs: a partial one is a WARNING with surviving sources, a total one
    is followed by the ERROR ``retrieval_degraded`` event.

    Args:
        timed_out_labels: Identifiers of the still-running sources, in order.
        succeeded: Sources whose search had returned before the deadline.
        source_count: Sources the retrieval covered.
        timeout_seconds: The configured deadline that fired.
    """
    ctx = log_context.snapshot()
    logger.warning(
        "retrieval_source_timeout source_count=%d succeeded=%d timed_out=%d "
        "deadline_s=%.3f activity_id=%s user_id=%s: abandoning slow source(s) %s; "
        "answering from the sources that returned",
        source_count,
        succeeded,
        len(timed_out_labels),
        timeout_seconds,
        ctx.get("activity_id"),
        ctx.get("user_id"),
        timed_out_labels,
        extra={
            "event": "retrieval_source_timeout",
            "source_count": source_count,
            "succeeded_count": succeeded,
            "timed_out_sources": [str(label) for label in timed_out_labels],
        },
    )
    mark_retrieval_partial(
        succeeded=succeeded,
        source_count=source_count,
        timed_out=timed_out_labels,
    )


def source_timeout(settings_obj: Any = None) -> float:
    """Configured total deadline in seconds for one retrieval's source searches.

    Args:
        settings_obj: Settings to read ``RETRIEVAL_SOURCE_TIMEOUT`` from;
            defaults to the global settings.

    Returns:
        float: The deadline in seconds; ``0.0`` disables it. Non-numeric or
        negative configuration falls back to :data:`DEFAULT_SOURCE_TIMEOUT`.
    """
    config = settings if settings_obj is None else settings_obj
    configured = getattr(config, "RETRIEVAL_SOURCE_TIMEOUT", DEFAULT_SOURCE_TIMEOUT)
    try:
        configured = float(configured)
    except (TypeError, ValueError):
        return DEFAULT_SOURCE_TIMEOUT
    return configured if configured >= 0 else DEFAULT_SOURCE_TIMEOUT


def run_source_jobs(
    fn: Callable[[Job], Result],
    jobs: Iterable[Job],
    workers: Optional[int] = None,
    *,
    deadline: Optional[float] = None,
    timeout_seconds: Optional[float] = None,
    on_timeout: Optional[Callable[[Job], None]] = None,
) -> Tuple[List[Optional[Result]], List[Job]]:
    """Run one job per source, concurrently when there are several.

    The wait is bounded by one *total* deadline: jobs still running when it
    fires are abandoned and reported in the second return value, while jobs
    that finished keep the original job order in the first. A job's own client
    receives the same deadline as a request timeout (see
    :data:`~docsgpt.vectorstore.base.SOURCE_DEADLINE_KWARG`), so cooperative
    clients typically fail on their own before the pool-level wait ends.

    Args:
        fn: Per-source callable; it must swallow its own errors, since a raise
            here aborts the whole fan-out.
        jobs: Job payloads, in source order.
        workers: Pool size; defaults to :func:`max_parallel_sources`.
        deadline: Absolute ``time.monotonic()`` timestamp to stop waiting at.
        timeout_seconds: Convenience form: a deadline this many seconds from
            now. Ignored when ``deadline`` is given.
        on_timeout: Called once per abandoned job, in job order, with the job.

    Returns:
        tuple: ``(results, timed_out_jobs)``. Results stay in the original job
        order, with ``None`` in each slot whose job was still running at the
        deadline; ``timed_out_jobs`` lists those jobs in order. A call without
        a deadline never reports a timeout.
    """
    jobs = list(jobs)
    if not jobs:
        return [], []
    if workers is None:
        workers = max_parallel_sources(len(jobs))
    if deadline is None and timeout_seconds:
        deadline = time.monotonic() + timeout_seconds
    if workers == 1:
        return _run_inline(fn, jobs, deadline, on_timeout)

    # Pool threads don't inherit context: carry the trace and its current
    # retrieval span in so per-source spans nest under it.
    traced_fn = tracing.wrap(fn)
    # Nor the caller's context variables -- the log ids and the OTel context
    # -- without which per-source log lines carry trace id 0. Each job gets
    # its own copy: one Context cannot be entered by two threads at once.
    contexts = [contextvars.copy_context() for _ in jobs]
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rag-source")
    futures = [
        pool.submit(lambda ctx, job: ctx.run(traced_fn, job), ctx, job)
        for ctx, job in zip(contexts, jobs)
    ]
    # Non-blocking shutdown first: the calling thread must return at the
    # deadline even though an abandoned job is still blocked in a client call.
    # Python cannot kill threads, but pool threads are daemon and exit as soon
    # as their call returns; nothing may submit new work after this point.
    pool.shutdown(wait=False)

    results: List[Optional[Result]] = []
    timed_out: List[Job] = []
    if deadline is None:
        # No deadline: block for every job in order, exactly as before.
        return [future.result() for future in futures], []
    # Wait once for everything that can finish inside the deadline.
    # Collecting per future with ``result(timeout=remaining)`` would spend
    # the whole budget on the first slow slot: a fast source sitting in a
    # later slot would then see a zero remaining wait and be marked timed
    # out despite having finished long ago.
    wait(futures, timeout=max(0.0, deadline - time.monotonic()))
    for job, future in zip(jobs, futures):
        if not future.done():
            # Still running when the deadline fired. Cancel is a no-op on an
            # in-flight future, so the slot stays None and the job is reported
            # separately; its daemon thread exits once the client call returns.
            future.cancel()
            results.append(None)
            timed_out.append(job)
            if on_timeout is not None:
                on_timeout(job)
            continue
        results.append(future.result())
    return results, timed_out


def _run_inline(
    fn: Callable[[Job], Result],
    jobs: List[Job],
    deadline: Optional[float],
    on_timeout: Optional[Callable[[Job]]],
) -> Tuple[List[Optional[Result]], List[Job]]:
    """Serial path (one worker): no pool, so only the client timeout can fire.

    A blocking custom client cannot be interrupted without a thread; with one
    source there is nothing else to answer anyway, so the deadline still
    reaches the client through the call's kwargs and the pool-level wait just
    stops scheduling the *remaining* jobs once the deadline has passed.
    """
    results: List[Optional[Result]] = []
    timed_out: List[Job] = []
    for job in jobs:
        if deadline is not None and time.monotonic() >= deadline:
            results.append(None)
            timed_out.append(job)
            if on_timeout is not None:
                on_timeout(job)
            continue
        results.append(fn(job))
    return results, timed_out


def fetch_per_source(
    items: List[Job],
    build_store: Callable[[Job], Any],
    search: Callable[[Job, Optional[Any], Optional[List[float]]], Result],
    question_of: Callable[[Job], str],
    label_of: Callable[[Job], Any] = str,
    workers_for: Optional[Callable[[int], int]] = None,
    timeout_seconds: Optional[float] = None,
    settings_obj: Any = None,
) -> List[Optional[Result]]:
    """Search every source: one store built up front, one embedding, one fan-out.

    The first store is built on the calling thread because its embeddings
    object supplies the shared query vector — and priming the embeddings
    singleton there keeps the workers off a concurrent model load. The searches
    then run on a bounded pool under one total deadline, and results come back
    in the original source order so the caller's merge stays deterministic.

    Args:
        items: One entry per source, in the order results must come back.
        build_store: Builds the vector store for an item; may raise.
        search: ``(item, store_or_None, query_vector_or_None) -> result``. It
            must swallow its own errors and report failure as ``None``, since a
            raise here aborts the whole fan-out. The retrieval's deadline is
            forwarded to the store under ``SOURCE_DEADLINE_KWARG`` by wrapping
            this callable.
        question_of: The query for an item, used to look up its shared vector.
        label_of: Item identifier for the store-construction and timeout logs.
        workers_for: Pool size from the job count; defaults to
            :func:`max_parallel_sources`.
        timeout_seconds: Total deadline for the per-source searches. ``None``
            reads ``RETRIEVAL_SOURCE_TIMEOUT`` from settings; ``0`` disables it
            and waits for every source, as before the deadline existed.
        settings_obj: Settings override for tests; defaults to global settings.

    Returns:
        list: One entry per item, in ``items`` order. ``None`` marks a source
        whose store could not be built, whose search reported failure, or
        which was still running when the deadline fired -- or every source,
        unsearched, when the shared query embed failed in the embedder itself
        (5xx, timeout, connection), since each store would only re-send the
        same text to it.
    """
    items = list(items)
    if not items:
        return []

    if timeout_seconds is None:
        timeout_seconds = source_timeout(settings_obj)
    deadline = time.monotonic() + timeout_seconds if timeout_seconds > 0 else None

    def _dispatch(jobs: List[Any]) -> Tuple[List[Optional[Result]], List[Any]]:
        if not jobs:
            return [], []
        workers = workers_for(len(jobs)) if workers_for is not None else None

        def _run(job: Tuple[Any, Optional[Any], Optional[List[float]], Optional[float]]) -> Result:
            item, store, vector, item_deadline = job
            # Forward the shared deadline as a keyword so the real callables
            # (ClassicRAG._search_source, the search service) and their stores
            # receive it. A three-arg callable that does not take it — custom
            # callers and older test doubles — keeps the old contract: retry
            # once without the kwarg, exactly as stores that ignore kwargs do.
            if item_deadline is None:
                return search(item, store, vector)
            try:
                return search(item, store, vector, **{SOURCE_DEADLINE_KWARG: item_deadline})
            except TypeError:
                return search(item, store, vector)

        return run_source_jobs(_run, jobs, workers=workers, deadline=deadline)

    first_store = None
    try:
        first_store = build_store(items[0])
    except Exception as e:
        logger.error(
            "Error searching vectorstore %s: %s", label_of(items[0]), e, exc_info=True
        )

    if first_store is None:
        # The first source is already a logged failure; the rest still run,
        # each embedding its own query (there is no store to borrow one from).
        rest, timed_out_jobs = _dispatch(
            [(item, None, None, deadline) for item in items[1:]]
        )
        results: List[Optional[Result]] = [None] + rest
        already_degraded = False
    else:
        vectors, embed_error = _embed_questions(
            first_store, [question_of(item) for item in items]
        )
        if embed_error is not None and _same_text_would_fail_again(embed_error):
            # Each store would re-send the same text to the same failing embedder.
            # No search runs, so no per-source error is logged: say it per source.
            for item in items:
                logger.warning("Source %s was not searched: the query embedding failed", label_of(item))
            _report_degraded(embed_error, len(items), searched=False)
            return [None] * len(items)
        results, timed_out_jobs = _dispatch(
            [
                (
                    item,
                    first_store if idx == 0 else None,
                    vectors.get(question_of(item)),
                    deadline,
                )
                for idx, item in enumerate(items)
            ]
        )
        # The embed failure path above already emitted the degraded event when
        # every source came back empty; a timeout-driven all-empty result below
        # must not emit a second one for the same turn.
        already_degraded = embed_error is not None and all(
            result is None for result in results
        )
        if already_degraded:
            _report_degraded(embed_error, len(items))

    if timed_out_jobs:
        # ``run_source_jobs`` reports the jobs it abandoned; each job is the
        # ``(item, store, vector, deadline)`` tuple ``_dispatch`` submitted.
        timed_out_items = [job[0] for job in timed_out_jobs]
        timed_out_labels = [label_of(item) for item in timed_out_items]
        succeeded = sum(1 for result in results if result is not None)
        _report_source_timeout(
            timed_out_labels,
            succeeded=succeeded,
            source_count=len(items),
            timeout_seconds=timeout_seconds,
        )
        if succeeded == 0 and not already_degraded:
            # No source produced anything: the turn answers without context,
            # which is the same outcome as an all-failed retrieval.
            _report_degraded(None, len(items))
    return results
