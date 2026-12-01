"""Shared chunk-label derivation for retrievers."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional, Tuple


#: Metadata keys that carry a chunk's page in its source document, in priority
#: order. Every parser/store shape in the tree uses one of these spellings.
PAGE_METADATA_KEYS: Tuple[str, ...] = (
    "page",
    "page_number",
    "page_no",
    "pdf_page",
    "pageNumber",
)

#: Metadata keys that name the section/chapter/heading a chunk belongs to, for
#: sources without page numbers (Markdown, wiki pages, structured documents).
SECTION_METADATA_KEYS: Tuple[str, ...] = (
    "section",
    "section_title",
    "chapter",
    "chapter_title",
    "heading",
    "heading_path",
    "section_path",
)

#: Metadata keys that carry the vector store's own stable chunk row id.
CHUNK_ID_METADATA_KEYS: Tuple[str, ...] = ("chunk_id", "chunk_row_id")

_PAGE_DIGITS = re.compile(r"\d+")


def normalize_page_number(value: Any) -> Optional[int]:
    """Normalise a page label to a 1-based-ish integer, or ``None``.

    Numeric metadata stays numeric; string labels such as ``"p. 12"`` or
    ``"Page 3"`` yield their first number. Booleans are rejected (``True`` is
    not a page). The value is used only for identity and lookup matching, so
    0-based indices from a parser stay internally consistent between copies of
    the same chunk even without an offset conversion.

    Args:
        value: The raw metadata value.

    Returns:
        The parsed page number, or ``None`` when no number is available.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        match = _PAGE_DIGITS.search(value)
        return int(match.group(0)) if match else None
    return None


def metadata_location(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract the citation location signals a chunk's metadata carries.

    The returned dict only includes usable values, under the canonical citation
    keys (``page`` as an int, ``section`` as a stripped string, ``chunk_id`` as
    a string), so every retrieval path labels the same chunk identically.

    Args:
        metadata: The stored chunk's metadata.

    Returns:
        dict: Any subset of ``page``, ``section`` and ``chunk_id``.
    """
    metadata = metadata or {}
    location: Dict[str, Any] = {}

    for key in PAGE_METADATA_KEYS:
        page = normalize_page_number(metadata.get(key))
        if page is not None:
            location["page"] = page
            break

    for key in SECTION_METADATA_KEYS:
        section = metadata.get(key)
        if isinstance(section, str) and section.strip():
            location["section"] = section.strip()
            break

    for key in CHUNK_ID_METADATA_KEYS:
        chunk_id = metadata.get(key)
        if chunk_id is not None and str(chunk_id).strip():
            location["chunk_id"] = str(chunk_id).strip()
            break

    return location


def location_matches(
    metadata: Optional[Dict[str, Any]],
    *,
    chunk_id: Any = None,
    page: Any = None,
) -> bool:
    """Whether a stored chunk's metadata matches a cited location.

    Used by chunk lookup to choose the right row when duplicate texts share a
    content key. An explicit ``chunk_id`` is an exact row match; otherwise a
    ``page`` must agree with the page metadata under any known page key. When
    neither locator is given the call is unconstrained (legacy first-copy
    behaviour).

    Args:
        metadata: The candidate chunk's stored metadata.
        chunk_id: The citation's stable chunk row id, if any.
        page: The citation's page number, if any.

    Returns:
        True when the candidate satisfies every supplied locator.
    """
    metadata = metadata or {}
    if chunk_id is not None and str(chunk_id).strip():
        stored_id = metadata.get("chunk_id")
        if stored_id is None:
            # pgvector search labels the row id onto the citation doc but the
            # stored JSONB may not contain it; the SQL lookup handles that
            # path by primary key directly. For metadata scans compare the
            # common row-id spellings too.
            stored_id = metadata.get("chunk_row_id")
        if str(stored_id or "").strip() != str(chunk_id).strip():
            return False
    if page is not None:
        wanted = normalize_page_number(page)
        if wanted is None:
            return False
        stored_page = None
        for key in PAGE_METADATA_KEYS:
            stored_page = normalize_page_number(metadata.get(key))
            if stored_page is not None:
                break
        if stored_page != wanted:
            return False
    return True


def labels_from_metadata(
    metadata: Dict[str, Any], text: str, fallback_source: str
) -> Dict[str, Any]:
    """Derive a chunk's citation labels from its metadata.

    Falls back to the chunk text for the title and to ``fallback_source`` (the
    vectorstore/source id) when metadata carries no source. Used by both
    ClassicRAG and GraphRAG so citation labels stay identical across retrievers.

    Besides ``title``/``source``/``filename`` the result carries the chunk's
    identity, so a citation can find the chunk again: ``source_id`` (the source
    it belongs to: the store it was retrieved from, the metadata's only when no
    store id is given) and ``chunk_key`` (see :func:`chunk_key`). Retrieval
    drops the raw metadata after this point, so anything a citation needs has
    to be handed on here. Location fields (``page``/``section``/``chunk_id``)
    are handed on the same way: they keep two same-text pages apart in the
    citation numbering and let the chunk reader resolve the exact duplicate.

    Args:
        metadata: The stored chunk's metadata.
        text: The chunk's text.
        fallback_source: The id of the store the chunk was retrieved from.

    Returns:
        dict: ``title``, ``source``, ``filename``, ``source_id``, ``chunk_key``
        plus any available ``page``, ``section`` or ``chunk_id``.
    """
    metadata = metadata or {}

    title = metadata.get("title", metadata.get("post_title", text))
    if not isinstance(title, str):
        title = str(title)
    title = title.split("/")[-1]

    filename = (
        metadata.get("filename")
        or metadata.get("file_name")
        or metadata.get("source")
    )
    if isinstance(filename, str):
        filename = os.path.basename(filename) or filename
    else:
        filename = title
    if not filename:
        filename = title

    source = metadata.get("source") or fallback_source
    return {
        "title": title,
        "source": source,
        "filename": filename,
        # The store's id, not the chunk's own: chunk metadata can be written through the chunk API, and a
        # ``source_id`` in it would hand the citation (and the analytics keyed on it) another user's source.
        "source_id": normalize_source_id(fallback_source or metadata.get("source_id")),
        "chunk_key": chunk_key(text),
        **metadata_location(metadata),
    }


def chunk_key(text: Any) -> str:
    """Content key of a chunk: the MD5 of its UTF-8 text, as Postgres ``md5(text)``.

    The store's row id changes on every re-ingest, so a citation saved with a
    conversation would go stale the first time the source is rebuilt. The text
    does not, and Postgres can match the key with its own ``md5()`` without a
    schema change.

    Args:
        text: The chunk's text; ``None`` hashes as the empty string.

    Returns:
        str: 32 lowercase hex characters.
    """
    from docsgpt.utils import get_hash

    return get_hash(str(text or ""))


def normalize_source_id(source_id: Any) -> str:
    """Strip the legacy index prefix a vectorstore id may still carry.

    Args:
        source_id: A source id, possibly ``docsgpt/indexes/<id>/``.

    Returns:
        str: The bare id, or ``""``.
    """
    return str(source_id or "").replace("docsgpt/indexes/", "").rstrip("/")
