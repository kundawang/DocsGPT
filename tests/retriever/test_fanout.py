"""Unit tests for the shared multi-source fan-out helpers.

``docsgpt/retriever/fanout.py`` holds the pieces both ClassicRAG and the
search service reuse: the worker cap, the single query embedding, and the
order-preserving pool runner. These tests pin them directly, independent of
either caller.
"""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from docsgpt.retriever.fanout import (
    DEFAULT_MAX_PARALLEL_SOURCES,
    DEFAULT_SOURCE_TIMEOUT,
    SOURCE_DEADLINE_KWARG,
    embed_questions,
    fetch_per_source,
    max_parallel_sources,
    run_source_jobs,
    source_timeout,
    store_embeddings,
)


@pytest.mark.unit
class TestMaxParallelSources:
    def _cap(self, n_sources, configured=None):
        stub = SimpleNamespace()
        if configured is not None:
            stub.RETRIEVAL_MAX_PARALLEL_SOURCES = configured
        return max_parallel_sources(n_sources, stub)

    def test_default_when_setting_missing(self):
        assert self._cap(10) == DEFAULT_MAX_PARALLEL_SOURCES

    def test_never_more_workers_than_sources(self):
        assert self._cap(2) == 2

    def test_setting_is_honoured(self):
        assert self._cap(10, configured=8) == 8

    def test_floor_is_one(self):
        assert self._cap(10, configured=0) == 1
        assert self._cap(10, configured=-5) == 1

    def test_garbage_setting_falls_back_to_default(self):
        assert self._cap(10, configured="lots") == DEFAULT_MAX_PARALLEL_SOURCES
        assert self._cap(10, configured=None) == DEFAULT_MAX_PARALLEL_SOURCES

    def test_zero_sources_still_returns_one(self):
        assert self._cap(0) == 1

    def test_falls_back_to_module_settings(self, monkeypatch):
        import docsgpt.retriever.fanout as fanout

        monkeypatch.setattr(
            fanout, "settings", SimpleNamespace(RETRIEVAL_MAX_PARALLEL_SOURCES=3)
        )
        assert fanout.max_parallel_sources(10) == 3


@pytest.mark.unit
class TestSourceTimeout:
    def _value(self, configured=...):
        stub = SimpleNamespace()
        if configured is not ...:
            stub.RETRIEVAL_SOURCE_TIMEOUT = configured
        return source_timeout(stub)

    def test_setting_is_honoured(self):
        assert self._value(12.5) == 12.5

    def test_zero_means_disabled(self):
        assert self._value(0) == 0.0

    def test_missing_setting_uses_the_default(self):
        assert self._value() == DEFAULT_SOURCE_TIMEOUT

    def test_garbage_setting_falls_back_to_the_default(self):
        assert self._value("soon") == DEFAULT_SOURCE_TIMEOUT
        assert self._value(None) == DEFAULT_SOURCE_TIMEOUT

    def test_negative_setting_falls_back_to_the_default(self):
        assert self._value(-2) == DEFAULT_SOURCE_TIMEOUT

    def test_falls_back_to_module_settings(self, monkeypatch):
        import docsgpt.retriever.fanout as fanout

        monkeypatch.setattr(
            fanout, "settings", SimpleNamespace(RETRIEVAL_SOURCE_TIMEOUT=7.0)
        )
        assert source_timeout() == 7.0


@pytest.mark.unit
class TestRunSourceJobs:
    def test_empty_jobs_returns_empty(self):
        assert run_source_jobs(Mock(side_effect=AssertionError), []) == ([], [])

    def test_preserves_job_order(self):
        import time

        delays = {"a": 0.06, "b": 0.0, "c": 0.0}

        def _fn(job):
            time.sleep(delays[job])
            return job.upper()

        results, timed_out = run_source_jobs(_fn, ["a", "b", "c"], workers=3)
        assert results == ["A", "B", "C"]
        assert timed_out == []

    def test_jobs_run_concurrently(self):
        """The barrier only clears if three jobs overlap; a serial loop hangs."""
        barrier = threading.Barrier(3, timeout=10)

        def _fn(job):
            barrier.wait()
            return job

        results, timed_out = run_source_jobs(_fn, [1, 2, 3], workers=3)
        assert results == [1, 2, 3]
        assert timed_out == []

    def test_single_job_runs_inline(self):
        main_thread = threading.current_thread().name
        seen = []

        def _fn(job):
            seen.append(threading.current_thread().name)
            return job

        results, _ = run_source_jobs(_fn, ["only"])
        assert results == ["only"]
        assert seen == [main_thread]

    def test_one_worker_runs_inline(self):
        main_thread = threading.current_thread().name
        seen = []

        def _fn(job):
            seen.append(threading.current_thread().name)
            return job

        run_source_jobs(_fn, ["a", "b"], workers=1)
        assert seen == [main_thread, main_thread]

    def test_worker_count_defaults_to_the_cap(self):
        with patch(
            "docsgpt.retriever.fanout.max_parallel_sources", return_value=1
        ) as cap:
            run_source_jobs(lambda job: job, ["a", "b", "c"])
        cap.assert_called_once_with(3)

    def test_accepts_any_iterable_of_jobs(self):
        results, timed_out = run_source_jobs(lambda job: job * 2, iter([1, 2]))
        assert results == [2, 4]
        assert timed_out == []


@pytest.mark.unit
class TestRunSourceJobsDeadline:
    """A total deadline bounds the whole fan-out, not each job on its own."""

    def test_returns_results_and_no_timeouts_when_everything_finishes(self):
        results, timed_out = run_source_jobs(
            lambda job: job.upper(), ["a", "b"], workers=2, deadline=time.monotonic() + 5
        )

        assert results == ["A", "B"]
        assert timed_out == []

    def test_a_hung_job_is_abandoned_at_the_deadline(self):
        release = threading.Event()

        def _fn(job):
            if job == "slow":
                release.wait(5)
            return job

        started = time.monotonic()
        results, timed_out = run_source_jobs(
            _fn, ["fast", "slow"], workers=2, deadline=started + 0.2
        )
        elapsed = time.monotonic() - started
        release.set()  # let the orphaned worker finish so the test process exits cleanly

        assert elapsed < 1.0
        assert results == ["fast", None]
        assert timed_out == ["slow"]

    def test_the_deadline_measured_from_now_bounds_the_wait(self):
        started = time.monotonic()
        results, timed_out = run_source_jobs(
            lambda job: time.sleep(5) or job,
            ["a", "b"],
            workers=2,
            timeout_seconds=0.15,
        )

        assert time.monotonic() - started < 1.0
        assert results == [None, None]
        assert timed_out == ["a", "b"]

    def test_no_deadline_waits_for_every_job_like_before(self):
        results, timed_out = run_source_jobs(
            lambda job: time.sleep(0.05) or job, ["a", "b"], workers=2
        )

        assert results == ["a", "b"]
        assert timed_out == []

    def test_the_pool_is_shut_down_when_the_deadline_fires(self):
        """Resource release: no pool threads outlive the call once jobs unblock."""
        release = threading.Event()
        before = set(threading.enumerate())

        run_source_jobs(
            lambda job: release.wait(5),
            ["a", "b", "c"],
            workers=3,
            timeout_seconds=0.15,
        )
        # Unblock the abandoned jobs; their threads must then exit because the
        # executor was shut down (non-blocking) rather than left running.
        release.set()

        def mine():
            return [
                t for t in threading.enumerate()
                if t.name.startswith("rag-source") and t not in before
            ]

        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and mine():
            time.sleep(0.02)
        assert mine() == []


@pytest.mark.unit
class TestStoreEmbeddings:
    def test_finds_private_embedding_attribute(self):
        embedder = Mock()
        embedder.embed_query = Mock(return_value=[1.0])
        store = SimpleNamespace(_embedding=embedder)
        assert store_embeddings(store) is embedder

    def test_probes_attributes_in_order(self):
        first = Mock()
        first.embed_query = Mock()
        second = Mock()
        second.embed_query = Mock()
        store = SimpleNamespace(_embedding=first, _embeddings=second)
        assert store_embeddings(store) is first

    def test_skips_attributes_without_embed_query(self):
        embedder = Mock(spec=["embed_query"])
        store = SimpleNamespace(_embedding=object(), embeddings=embedder)
        assert store_embeddings(store) is embedder

    def test_falls_back_to_get_embeddings(self):
        embedder = Mock()
        store = SimpleNamespace(
            _embedding=None, _get_embeddings=Mock(return_value=embedder)
        )
        assert store_embeddings(store) is embedder

    def test_returns_none_when_nothing_is_reachable(self):
        store = SimpleNamespace(_embedding=None)
        assert store_embeddings(store) is None

    def test_get_embeddings_failure_returns_none(self):
        store = SimpleNamespace(
            _embedding=None, _get_embeddings=Mock(side_effect=RuntimeError("boom"))
        )
        assert store_embeddings(store) is None


@pytest.mark.unit
class TestEmbedQuestions:
    def test_embeds_each_distinct_question_once(self):
        embedder = Mock()
        embedder.embed_query = Mock(side_effect=lambda q: [len(q)])
        store = SimpleNamespace(_embedding=embedder)

        assert embed_questions(store, ["ab", "cde"]) == {"ab": [2], "cde": [3]}
        assert embedder.embed_query.call_count == 2

    def test_no_embedder_returns_empty_map(self):
        assert embed_questions(SimpleNamespace(_embedding=None), ["q"]) == {}

    def test_embedding_failure_returns_empty_map(self):
        embedder = Mock()
        embedder.embed_query = Mock(side_effect=RuntimeError("model down"))
        store = SimpleNamespace(_embedding=embedder)
        assert embed_questions(store, ["q"]) == {}


def _fanout_store(vector=(9.0,)):
    """A store whose embedder returns a fixed, recognisable vector."""
    embedder = Mock()
    embedder.embed_query = Mock(return_value=list(vector))
    return SimpleNamespace(_embedding=embedder)


@pytest.mark.unit
class TestFetchPerSource:
    """The whole per-source fan-out both ClassicRAG and the search service use."""

    def test_only_the_first_store_is_built_on_the_calling_thread(self):
        built = []
        store = _fanout_store()

        def _build(item):
            built.append(item)
            return store

        seen = []
        results = fetch_per_source(
            ["a", "b", "c"],
            _build,
            lambda item, docsearch, vector: seen.append((item, docsearch, vector))
            or f"hit-{item}",
            lambda item: "q",
        )

        assert results == ["hit-a", "hit-b", "hit-c"]
        # One construction up front; the workers build their own.
        assert built == ["a"]
        assert seen[0][1] is store
        assert [s[1] for s in seen[1:]] == [None, None]

    def test_the_query_is_embedded_once_for_every_source(self):
        store = _fanout_store(vector=(7.0,))

        vectors = []
        fetch_per_source(
            ["a", "b", "c"],
            lambda item: store,
            lambda item, docsearch, vector: vectors.append(vector),
            lambda item: "same question",
        )

        assert vectors == [[7.0], [7.0], [7.0]]
        assert store._embedding.embed_query.call_count == 1

    def test_per_item_questions_get_their_own_vectors(self):
        embedder = Mock()
        embedder.embed_query = Mock(side_effect=lambda q: [len(q)])
        store = SimpleNamespace(_embedding=embedder)

        vectors = []
        fetch_per_source(
            ["ab", "cde"],
            lambda item: store,
            lambda item, docsearch, vector: vectors.append(vector),
            lambda item: item,
        )

        assert vectors == [[2], [3]]

    def test_results_keep_source_order_regardless_of_finish_order(self):
        store = _fanout_store()
        started = threading.Barrier(3, timeout=5)

        def _search(item, docsearch, vector):
            started.wait()  # force genuine interleaving
            return item

        results = fetch_per_source(
            ["a", "b", "c"], lambda item: store, _search, lambda item: "q",
        )

        assert results == ["a", "b", "c"]

    def test_a_failed_first_store_still_runs_the_rest(self):
        def _build(item):
            raise RuntimeError("index is gone")

        results = fetch_per_source(
            ["a", "b", "c"],
            _build,
            lambda item, docsearch, vector: (item, docsearch, vector),
            lambda item: "q",
        )

        # The first slot is a logged failure; the rest run store-less and
        # vector-less, so each embeds its own query exactly as before.
        assert results[0] is None
        assert results[1:] == [("b", None, None), ("c", None, None)]

    def test_no_items_is_not_a_fan_out(self):
        build = Mock()

        assert fetch_per_source([], build, Mock(), Mock()) == []
        build.assert_not_called()

    def test_worker_cap_is_delegated_to_the_caller(self):
        store = _fanout_store()
        widths = []

        fetch_per_source(
            ["a", "b", "c"],
            lambda item: store,
            lambda item, docsearch, vector: item,
            lambda item: "q",
            workers_for=lambda n: widths.append(n) or 1,
        )

        assert widths == [3]


def _timed_store(name, *, delay=0.0, hits=("hit",)):
    """A fake store whose ``search`` blocks for ``delay`` and records its calls.

    ``delay`` is a real latency: the wait returns after it on its own, so a
    fast source finishes inside a normal deadline. A test that needs a source
    to hang until explicitly released passes a large ``delay`` and sets
    ``release``; the same event then interrupts it.
    """
    release = threading.Event()
    calls = []

    class _TimedStore:
        def __init__(self):
            self._embedding = _fanout_store()._embedding
            self.release = release
            self.calls = calls
            self.closed = False

        def search(self, question, **kwargs):
            calls.append(kwargs)
            if delay:
                # Event.wait: returns True early when released, False after the
                # delay — one primitive covers both latencies and hangs.
                release.wait(delay)
            return [f"{hits[0]}-{name}"]

        def close(self):
            self.closed = True

    return _TimedStore()


@pytest.mark.unit
class TestFetchPerSourceDeadline:
    """The configurable total deadline: one slow source can no longer hold the turn."""

    def test_one_waiting_store_is_abandoned_while_fast_sources_answer(self):
        """Acceptance: latency follows the fast sources, not the hung one."""
        fast_a = _timed_store("a")
        slow = _timed_store("slow", delay=5)
        fast_c = _timed_store("c")
        stores = {"a": fast_a, "b": slow, "c": fast_c}

        def _search(item, _docsearch, vector, **_kwargs):
            return stores[item].search("q", query_vector=vector)

        started = time.monotonic()
        results = fetch_per_source(
            ["a", "b", "c"],
            lambda item: stores[item],
            _search,
            lambda item: "q",
            timeout_seconds=0.2,
        )
        elapsed = time.monotonic() - started
        slow.release.set()

        # The slow source is a recorded failure (None); both fast sources answer.
        assert results == [["hit-a"], None, ["hit-c"]]
        assert elapsed < 1.0

    def test_completed_sources_keep_configured_order(self):
        fast_a = _timed_store("a", delay=0.02)
        slow = _timed_store("slow", delay=5)
        fast_c = _timed_store("c")
        stores = {"a": fast_a, "b": slow, "c": fast_c}

        results = fetch_per_source(
            ["a", "b", "c"],
            lambda item: stores[item],
            lambda item, _docsearch, vector, **_kw: stores[item].search("q"),
            lambda item: "q",
            timeout_seconds=0.3,
        )
        slow.release.set()

        # Slot order is the configured source order even though c finished first.
        assert [r for r in results if r is not None] == [["hit-a"], ["hit-c"]]
        assert results[1] is None

    def test_the_deadline_is_handed_to_every_store_client(self):
        """The same absolute deadline reaches each store's search call."""
        seen_deadlines = []

        class _CapturingStore:
            def __init__(self):
                self._embedding = _fanout_store()._embedding

            def search(self, question, **kwargs):
                seen_deadlines.append(kwargs.get(SOURCE_DEADLINE_KWARG))
                return ["hit"]

        store = _CapturingStore()
        before = time.monotonic()
        fetch_per_source(
            ["a", "b", "c"],
            lambda item: store,
            lambda item, _docsearch, vector, **kwargs: store.search(
                "q", query_vector=vector, **{
                    SOURCE_DEADLINE_KWARG: kwargs.get(SOURCE_DEADLINE_KWARG)
                }
            ),
            lambda item: "q",
            timeout_seconds=1.0,
        )

        assert len(seen_deadlines) == 3
        assert all(isinstance(d, float) for d in seen_deadlines)
        # One shared absolute deadline for the whole fan-out.
        assert seen_deadlines[0] == seen_deadlines[1] == seen_deadlines[2]
        assert seen_deadlines[0] >= before + 1.0 - 0.05

    def test_the_query_is_still_embedded_once_under_a_deadline(self):
        store = _fanout_store(vector=(4.0,))
        vectors = []

        fetch_per_source(
            ["a", "b", "c"],
            lambda item: store,
            lambda item, docsearch, vector: vectors.append(vector) or f"hit-{item}",
            lambda item: "q",
            timeout_seconds=2.0,
        )

        assert vectors == [[4.0], [4.0], [4.0]]
        assert store._embedding.embed_query.call_count == 1

    def test_no_timeout_setting_means_no_deadline(self, monkeypatch):
        """An unset/zero setting preserves the old unbounded wait."""
        import docsgpt.retriever.fanout as fanout

        monkeypatch.setattr(
            fanout,
            "settings",
            SimpleNamespace(RETRIEVAL_SOURCE_TIMEOUT=0, EMBEDDINGS_NAME="test-model"),
        )
        store = _fanout_store()
        deadlines = []

        def _search(item, docsearch, vector, **kwargs):
            deadlines.append(kwargs.get(SOURCE_DEADLINE_KWARG))
            return item

        results = fetch_per_source(
            ["a", "b"],
            lambda item: store,
            _search,
            lambda item: "q",
        )

        assert results == ["a", "b"]
        # A zero setting forwards no deadline at all.
        assert deadlines == [None, None]

    def test_a_timeout_frees_its_worker_threads(self):
        """Resource release: pool threads exit once the abandoned jobs unblock."""
        slow = _timed_store("slow", delay=5)
        stores = {"a": _timed_store("a"), "b": slow, "c": _timed_store("c")}
        before = set(threading.enumerate())

        fetch_per_source(
            ["a", "b", "c"],
            lambda item: stores[item],
            lambda item, _docsearch, vector, **_kw: stores[item].search("q"),
            lambda item: "q",
            timeout_seconds=0.15,
        )
        slow.release.set()

        # Only the threads this call created matter: another test's abandoned
        # worker may still be draining, but every thread started here must exit.
        def mine():
            return [
                t for t in threading.enumerate()
                if t.name.startswith("rag-source") and t not in before
            ]

        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and mine():
            time.sleep(0.02)
        assert mine() == []


@pytest.mark.unit
class TestFetchPerSourceTimeoutLogging:
    """Partial success and total failure get distinct, traceable events."""

    def _timeout_records(self, caplog):
        return [r for r in caplog.records if getattr(r, "event", None) == "retrieval_source_timeout"]

    def test_partial_success_logs_a_warning_and_marks_partial(self, caplog):
        slow = _timed_store("slow", delay=5)
        stores = {"a": _timed_store("a"), "b": slow}

        with caplog.at_level("WARNING"):
            results = fetch_per_source(
                ["a", "b"],
                lambda item: stores[item],
                lambda item, _docsearch, vector, **_kw: stores[item].search("q"),
                lambda item: "q",
                timeout_seconds=0.15,
            )
        slow.release.set()

        assert results == [["hit-a"], None]
        (record,) = self._timeout_records(caplog)
        assert record.levelname == "WARNING"
        assert record.timed_out_sources == ["b"]
        assert record.succeeded_count == 1
        assert record.source_count == 2
        # Partial success is not the all-failed "degraded" event.
        assert not _degraded_records(caplog)

    def test_all_sources_timing_out_is_a_degraded_retrieval(self, caplog):
        slow_one = _timed_store("one", delay=5)
        slow_two = _timed_store("two", delay=5)
        stores = {"a": slow_one, "b": slow_two}

        with caplog.at_level("WARNING"):
            results = fetch_per_source(
                ["a", "b"],
                lambda item: stores[item],
                lambda item, _docsearch, vector, **_kw: stores[item].search("q"),
                lambda item: "q",
                timeout_seconds=0.15,
            )
        slow_one.release.set()
        slow_two.release.set()

        assert results == [None, None]
        # One fan-out, one timeout event naming every abandoned source.
        (timeout_record,) = self._timeout_records(caplog)
        assert timeout_record.timed_out_sources == ["a", "b"]
        (degraded,) = _degraded_records(caplog)
        assert degraded.levelname == "ERROR"
        assert degraded.source_count == 2

    def test_mix_of_timeouts_and_failures_all_empty_is_degraded(self, caplog):
        slow = _timed_store("slow", delay=5)
        stores = {"a": _timed_store("a"), "b": slow}

        def _search(item, docsearch, vector, **_kwargs):
            if item == "a":
                # The fan-out contract: per-source errors are swallowed here
                # and reported as None, like ClassicRAG._search_source does.
                return None
            return stores[item].search("q")

        with caplog.at_level("ERROR"):
            results = fetch_per_source(
                ["a", "b"],
                lambda item: stores[item],
                _search,
                lambda item: "q",
                timeout_seconds=0.15,
            )
        slow.release.set()

        assert results == [None, None]
        assert len(_degraded_records(caplog)) == 1

    def test_embed_failure_and_timeouts_emit_only_one_degraded_event(self, caplog):
        slow = _timed_store("slow", delay=5)
        stores = {"a": slow, "b": _timed_store("b")}

        with caplog.at_level("ERROR"):
            results = fetch_per_source(
                ["a", "b"],
                lambda item: _failing_store(_http_error(503)),
                lambda item, docsearch, vector, **_kw: stores[item].search("q"),
                lambda item: "q",
                timeout_seconds=0.15,
            )
        slow.release.set()

        # The embedder itself failed (503): no search runs at all, so the
        # timeout path must not stack a second degraded event on the same turn.
        assert results == [None, None]
        assert len(_degraded_records(caplog)) == 1


@pytest.mark.unit
class TestBothCallersShareTheFanOut:
    """The duplication this helper replaced must not creep back in."""

    def test_classic_rag_and_the_search_service_both_delegate(self):
        import docsgpt.retriever.classic_rag as classic_rag
        import docsgpt.services.search_service as search_service

        assert classic_rag.fetch_per_source is fetch_per_source
        assert search_service.fetch_per_source is fetch_per_source


def _http_error(status):
    import requests

    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} Client Error", response=response)


def _failing_store(error):
    embedder = Mock()
    embedder.embed_query = Mock(side_effect=error)
    return SimpleNamespace(_embedding=embedder)


def _degraded_records(caplog):
    return [r for r in caplog.records if getattr(r, "event", None) == "retrieval_degraded"]


@pytest.mark.unit
class TestRetrievalDegraded:
    """A failed query embed that leaves every source empty must be loud.

    Before, the turn answered from no context while the only trace was a
    WARNING and one ERROR per source; nothing tied them to the turn.
    """

    def test_all_sources_failing_after_a_failed_embed_logs_one_event(self, caplog):
        from docsgpt.core import log_context

        token = log_context.bind(activity_id="act-1", user_id="user-1")
        try:
            with caplog.at_level("ERROR"):
                results = fetch_per_source(
                    ["a", "b", "c"],
                    lambda item: _failing_store(_http_error(401)),
                    lambda item, docsearch, vector: None,
                    lambda item: "q",
                )
        finally:
            log_context.reset(token)

        assert results == [None, None, None]
        (record,) = _degraded_records(caplog)
        assert record.levelname == "ERROR"
        assert record.status_code == 401
        assert record.source_count == 3
        message = record.getMessage()
        assert "act-1" in message and "user-1" in message

    def test_status_code_is_found_through_a_wrapping_error(self, caplog):
        try:
            raise RuntimeError("embed dispatch failed") from _http_error(403)
        except RuntimeError as wrapped:
            error = wrapped

        with caplog.at_level("ERROR"):
            fetch_per_source(
                ["a"], lambda item: _failing_store(error), lambda *job: None, lambda item: "q"
            )

        (record,) = _degraded_records(caplog)
        assert record.status_code == 403

    def test_error_without_a_status_still_reports(self, caplog):
        with caplog.at_level("ERROR"):
            fetch_per_source(
                ["a"],
                lambda item: _failing_store(RuntimeError("worker gone")),
                lambda *job: None,
                lambda item: "q",
            )

        (record,) = _degraded_records(caplog)
        assert record.status_code is None

    def test_one_surviving_source_is_not_degraded(self, caplog):
        with caplog.at_level("ERROR"):
            fetch_per_source(
                ["a", "b"],
                lambda item: _failing_store(_http_error(401)),
                lambda item, docsearch, vector: ["hit"] if item == "b" else None,
                lambda item: "q",
            )

        assert not _degraded_records(caplog)

    def test_failed_searches_after_a_good_embed_are_not_degraded(self, caplog):
        with caplog.at_level("ERROR"):
            fetch_per_source(
                ["a"], lambda item: _fanout_store(), lambda *job: None, lambda item: "q"
            )

        assert not _degraded_records(caplog)

    def test_marks_the_open_retrieval_span(self, monkeypatch):
        from docsgpt import tracing
        from docsgpt.core.settings import settings

        monkeypatch.setattr(settings, "TRACES_ENABLED", True)
        trace = tracing.start_trace(source="stream", capture_otel_context=False)
        with tracing.activate(trace):
            with tracing.span(tracing.KIND_RETRIEVAL, "retrieval") as outer:
                fetch_per_source(
                    ["a"],
                    lambda item: _failing_store(_http_error(401)),
                    lambda *job: None,
                    lambda item: "q",
                )

        assert outer.attributes["docsgpt.retrieval_degraded"] is True
        assert outer.attributes["docsgpt.retrieval_degraded.status_code"] == 401


@pytest.mark.unit
class TestEmbedderFailureIsNotResentPerStore:
    """Every store embeds with the same embedder, so its own failure repeats.

    Re-sending the query once per store turned one oversized query into 1 + N
    identical giant embeds in parallel, each of which OOM-killed a worker.
    """

    def _run(self, error, items=("a", "b", "c")):
        store = _failing_store(error)
        search = Mock(return_value=["hit"])
        results = fetch_per_source(list(items), lambda item: store, search, lambda item: "q")
        return results, search, store._embedding.embed_query

    def test_server_error_on_shared_embed_skips_store_searches(self):
        results, search, embed_query = self._run(_http_error(502))

        assert results == [None, None, None]
        search.assert_not_called()
        assert embed_query.call_count == 1

    def test_timeout_skips_store_searches(self):
        import requests

        results, search, _ = self._run(requests.Timeout("read timed out"))

        assert results == [None, None, None]
        search.assert_not_called()

    def test_connection_error_skips_store_searches(self):
        import requests

        results, search, _ = self._run(requests.ConnectionError("refused"))

        assert results == [None, None, None]
        search.assert_not_called()

    def test_a_wrapped_server_error_skips_store_searches(self):
        try:
            raise RuntimeError("embed dispatch failed") from _http_error(503)
        except RuntimeError as wrapped:
            error = wrapped

        results, search, _ = self._run(error)

        assert results == [None, None, None]
        search.assert_not_called()

    def test_an_openai_timeout_skips_store_searches(self):
        import httpx
        import openai

        error = openai.APITimeoutError(request=httpx.Request("POST", "https://api.openai.test"))
        results, search, _ = self._run(error)

        assert results == [None, None, None]
        search.assert_not_called()

    def test_client_error_still_lets_each_store_try(self):
        results, search, _ = self._run(_http_error(400))

        assert results == [["hit"], ["hit"], ["hit"]]
        assert search.call_count == 3

    def test_other_errors_still_let_each_store_try(self):
        results, search, _ = self._run(ValueError("unexpected response"))

        assert results == [["hit"], ["hit"], ["hit"]]

    def test_the_skip_is_reported_as_a_degraded_retrieval(self, caplog):
        with caplog.at_level("WARNING"):
            self._run(_http_error(502))

        (record,) = _degraded_records(caplog)
        assert record.status_code == 502
        assert any("not re-sending" in r.getMessage() for r in caplog.records)


@pytest.mark.unit
class TestPoolThreadsKeepTheCallersContext:
    """Per-source logs must join their request: ids, OTel trace and all.

    Pool threads start with an empty context, so ``Error searching
    vectorstore`` lines carried trace id 0 and no activity id.
    """

    def test_log_context_reaches_every_job(self):
        from docsgpt.core import log_context

        token = log_context.bind(activity_id="act-9")
        try:
            seen, _ = run_source_jobs(
                lambda job: log_context.snapshot().get("activity_id"), [1, 2, 3], workers=3
            )
        finally:
            log_context.reset(token)

        assert seen == ["act-9", "act-9", "act-9"]

    def test_otel_context_reaches_every_job(self):
        from opentelemetry import context as otel_context

        token = otel_context.attach(otel_context.set_value("probe", "request-ctx"))
        try:
            seen, _ = run_source_jobs(
                lambda job: otel_context.get_value("probe"), [1, 2, 3], workers=3
            )
        finally:
            otel_context.detach(token)

        assert seen == ["request-ctx"] * 3

    def test_a_job_cannot_leak_context_into_another(self):
        import contextvars

        var = contextvars.ContextVar("fanout_probe", default="unset")
        barrier = threading.Barrier(2, timeout=5)

        def job(value):
            var.set(value)
            barrier.wait()
            return var.get()

        results, _ = run_source_jobs(job, ["x", "y"], workers=2)
        assert results == ["x", "y"]
