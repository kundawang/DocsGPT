"""One numbering for every source an answer cites.

Pre-fetched chunks reach the model as ``<document index="n">`` and the client
shows the answer's sources in that order, so a ``[n]`` the model writes opens
the n-th source. The search tools number their hits from the same list: the
agent seeds a registry with its pre-fetched documents (``ToolExecutor``
holds it, never ``tools_dict``, which is saved with a paused turn), a tool
appends each new hit and labels it with its position, and the agent lists its
sources in registry order.

Identity is not text alone. The same paragraph can occur on two pages of one
PDF: those are two chunks with different locations (and often different store
row ids), and collapsing them onto one number makes the answer's page link
open the wrong duplicate. :func:`citation_key` therefore includes the chunk's
available location -- stable chunk id, page number or section -- alongside the
content key. Copies of the *same* chunk reached through different retrieval
paths still match through :func:`same_citation`, which treats each location
field as an independent signal and only rejects a pair whose shared location
fields contradict. Records saved before location metadata existed carry no
location and match on source plus content, so old sessions keep their numbering.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from docsgpt.retriever.labels import chunk_key


#: Fields carrying the vector store's own stable chunk row id. The row id is
#: unique per stored chunk (a SERIAL primary key in pgvector) and is the
#: strongest discriminator: two pages with identical text have different ids.
_CHUNK_ID_KEYS = ("chunk_id", "chunk_row_id", "row_id")

#: Fields carrying a chunk's 1-based page in its source document. The labels
#: layer (``docsgpt.retriever.labels``) normalises these to an int under the
#: canonical ``page`` key; the aliases are read here too for docs built by
#: other paths and for saved records.
_PAGE_KEYS = ("page", "page_number", "page_no", "pdf_page", "pageNumber")

#: Fields naming the section/chapter/heading the chunk belongs to, for sources
#: (Markdown, wiki pages, structured documents) without page numbers.
_SECTION_KEYS = (
    "section",
    "section_title",
    "chapter",
    "chapter_title",
    "heading",
    "heading_path",
    "section_path",
)

_PAGE_NUMBER = re.compile(r"\d+")


def _as_page_number(value: Any) -> Optional[int]:
    """Normalise a page label to an integer, or ``None`` when it has no number.

    Args:
        value: A page number as an int, float, numeric string or a label such
            as ``"p. 12"``.

    Returns:
        The parsed page number, or ``None`` for booleans and unparseable values.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        match = _PAGE_NUMBER.search(value)
        return int(match.group(0)) if match else None
    return None


def _first_value(doc: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    """Return the first present (non-``None``) value of ``keys`` on ``doc``.

    A citation doc may nest its stored metadata under ``metadata`` (some tool
    paths keep the raw Document shape); both levels are consulted, top-level
    first because the labels layer flattens location onto the citation dict.

    Args:
        doc: The citation document dict.
        keys: Candidate field names in priority order.

    Returns:
        The first usable value, or ``None``.
    """
    metadata = doc.get("metadata")
    nested = metadata if isinstance(metadata, dict) else {}
    for key in keys:
        value = doc.get(key)
        if value is not None and value != "":
            return value
        value = nested.get(key)
        if value is not None and value != "":
            return value
    return None


def location_parts(doc: Any) -> Dict[str, Any]:
    """The position identifiers a citation doc carries, as ``family -> value``.

    A doc can carry several signals at once (a store row id and a page); each is
    an independent identity signal. Values are normalised so copies of the same
    chunk label identically across retrieval paths.

    Args:
        doc: A retrieved document dict (or anything else; non-dicts yield no
            location).

    Returns:
        Dict with any subset of ``"chunk"`` (stable row id string),
        ``"page"`` (integer page) and ``"section"`` (normalised title string).
    """
    if not isinstance(doc, dict):
        return {}
    parts: Dict[str, Any] = {}

    chunk_id = _first_value(doc, _CHUNK_ID_KEYS)
    if chunk_id is not None:
        parts["chunk"] = str(chunk_id).strip()

    page = _as_page_number(_first_value(doc, _PAGE_KEYS))
    if page is not None:
        parts["page"] = page

    section = _first_value(doc, _SECTION_KEYS)
    if isinstance(section, str) and section.strip():
        parts["section"] = section.strip()

    return parts


def citation_location(doc: Any) -> Optional[Tuple[Tuple[str, Any], ...]]:
    """Hashable location signature for :func:`citation_key`.

    Args:
        doc: A retrieved document dict.

    Returns:
        Sorted ``(family, value)`` pairs, or ``None`` when the doc carries no
        location metadata (old records and paths that drop it).
    """
    parts = location_parts(doc)
    if not parts:
        return None
    return tuple(sorted(parts.items()))


def _content_identity(doc: Dict[str, Any]) -> Tuple[Any, Any, str]:
    """The source scope and content key shared by every copy of a chunk."""
    return (
        doc.get("source"),
        doc.get("title"),
        doc.get("chunk_key") or chunk_key(doc.get("text")),
    )


def citation_key(doc: Any) -> Tuple[Any, Any, Any, Any]:
    """Identity of a retrieved chunk across retrievers and tools.

    The key is ``(source, title, chunk_key, location)``. The first three
    collapse copies that differ only in extras (score, connector labels) and
    keep the historical content identity; the fourth separates chunks that
    share text but sit on different pages, sections or rows. A document
    without any location metadata (saved before this field existed) gets
    ``None`` as its location, preserving the old equality for legacy records.

    The same chunk reached through the vector store and through the graph
    carries different extras (score, connector labels), so whole-dict
    equality would give one passage two numbers. The text is compared by its
    ``chunk_key``, taken at retrieval, because a copy's text may have changed
    since: a retrieval guardrail redacts it, and a paused turn's sources come
    back trimmed. A document without a key (saved before keys) hashes its text.

    Args:
        doc: A retrieved document dict.

    Returns:
        tuple: The four-part identity key; ``(None, None, id(doc), None)`` for
        anything but a dict.
    """
    if isinstance(doc, dict):
        return (*_content_identity(doc), citation_location(doc))
    return (None, None, id(doc), None)


def same_citation(a: Any, b: Any) -> bool:
    """Whether two document copies name the same chunk and may share a number.

    Matching requires the same source scope and content key. Location fields
    are then checked for *contradiction*: if both copies name the same location
    family but with different values (page 2 vs page 5, two row ids), they are
    different chunks. A location present on only one copy -- a path that drops
    metadata, or an old saved record -- does not contradict the other, so the
    copies still reuse the number.

    This is deliberately broader than :func:`citation_key` equality: it is the
    predicate the registry scan uses, so a hit labelled with a row id matches
    a seed copy labelled with its page when both describe one stored chunk.

    Args:
        a: A registry document.
        b: An incoming retrieved document.

    Returns:
        True when the two documents are the same citation.
    """
    if not isinstance(a, dict) or not isinstance(b, dict):
        return citation_key(a) == citation_key(b)
    if _content_identity(a) != _content_identity(b):
        return False
    locations_a = location_parts(a)
    locations_b = location_parts(b)
    for family, value in locations_a.items():
        other = locations_b.get(family)
        if other is not None and other != value:
            return False
    return True


def find_citation(registry: Optional[List[Dict]], doc: Dict) -> Optional[int]:
    """Return the 1-based number of ``doc`` in ``registry``, or ``None``.

    Args:
        registry: The answer's shared source list, or ``None`` outside an agent.
        doc: The retrieved document to locate.

    Returns:
        int | None: The existing citation number, or ``None`` when the doc is
        not in the registry (or no registry was given).
    """
    if registry is None:
        return None
    for index, existing in enumerate(registry):
        if same_citation(existing, doc):
            return index + 1
    return None


def register_citation(registry: Optional[List[Dict]], doc: Dict) -> Optional[int]:
    """Add ``doc`` to the registry if new and return its 1-based number.

    Args:
        registry: The answer's shared source list, or ``None`` when the tool
            runs outside an agent (it then keeps its per-call labels).
        doc: The retrieved document to number.

    Returns:
        int | None: The document's citation number, or ``None`` without a
        registry.
    """
    existing_number = find_citation(registry, doc)
    if existing_number is not None:
        return existing_number
    if registry is None:
        return None
    registry.append(doc)
    return len(registry)
