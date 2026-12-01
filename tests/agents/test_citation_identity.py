"""Location-aware citation identity.

A PDF can carry the same paragraph on two pages. The old identity
``(source, title, chunk_key)`` hashed only the chunk text, so the two page
chunks collapsed onto one citation number and the reader's content-key lookup
always opened the lowest-id duplicate (the wrong page). The identity now also
carries the chunk's available location -- page, section or stable chunk id --
while copies of the *same* chunk reached through another retrieval path still
share a number, and sessions saved before location metadata keep working.

The three acceptance scenarios from the task:

* the same text on two pages gets two numbers and two locations;
* the same page/chunk recalled twice (or via another path) reuses its number;
* an old record without metadata restores its positional numbering.
"""

from types import SimpleNamespace

import pytest

from docsgpt.agents.base import BaseAgent
from docsgpt.agents.citations import (
    citation_key,
    register_citation,
    same_citation,
)
from docsgpt.retriever.labels import chunk_key, labels_from_metadata

SAME_PARAGRAPH = (
    "The committee approved the revised budget after the hearing, and the "
    "minutes record the same wording on every copy of the report."
)
SAME_KEY = chunk_key(SAME_PARAGRAPH)


def _page_doc(page, *, chunk_id=None, text=SAME_PARAGRAPH, **extra):
    doc = {
        "title": "annual-report.pdf",
        "source": "annual-report.pdf",
        "filename": "annual-report.pdf",
        "text": text,
        "chunk_key": SAME_KEY if text == SAME_PARAGRAPH else chunk_key(text),
        "page": page,
    }
    if chunk_id is not None:
        doc["chunk_id"] = str(chunk_id)
    doc.update(extra)
    return doc


@pytest.mark.unit
class TestTwoPagesSameText:
    """Two chunks with identical text but different pages are two citations."""

    def test_register_numbers_each_page_separately(self):
        registry = []
        assert register_citation(registry, _page_doc(2)) == 1
        assert register_citation(registry, _page_doc(5)) == 2
        assert [doc["page"] for doc in registry] == [2, 5]
        assert len(registry) == 2

    def test_citation_keys_differ_by_page(self):
        assert citation_key(_page_doc(2)) != citation_key(_page_doc(5))

    def test_the_later_page_hit_does_not_reuse_the_first_pages_number(self):
        # The registry was seeded with the pre-fetched list (both pages).
        registry = [_page_doc(2), _page_doc(5)]
        # A search-tool hit for the page-5 chunk, with score extras and the
        # store row id the vector search now labels it with.
        hit = _page_doc(5, chunk_id=417, score=0.91, score_kind="cosine")
        assert register_citation(registry, hit) == 2
        assert len(registry) == 2

    def test_source_merge_keeps_both_page_entries_in_client_order(self):
        page2, page5 = _page_doc(2), _page_doc(5)
        executor = SimpleNamespace(
            citation_registry=[page2, page5],
            _loaded_tools={},
        )
        agent = SimpleNamespace(retrieved_docs=[page2, page5], tool_executor=executor, user="u")
        agent._search_tool_docs = lambda: BaseAgent._search_tool_docs(agent)

        BaseAgent._collect_internal_sources(agent)

        assert [doc["page"] for doc in agent.retrieved_docs] == [2, 5]
        assert [register_citation(executor.citation_registry, d) for d in agent.retrieved_docs] == [1, 2]


@pytest.mark.unit
class TestSamePageDuplicateRecall:
    """The same chunk recalled twice, or via another path, keeps one number."""

    def test_duplicate_recall_on_the_same_page_reuses_the_number(self):
        registry = [_page_doc(3, chunk_id=101)]
        # A second recall of the same row: different score/extras, same identity.
        duplicate = _page_doc(3, chunk_id=101, score=0.77, connector_name="Drive")
        assert register_citation(registry, duplicate) == 1
        assert len(registry) == 1

    def test_same_chunk_via_a_path_that_drops_the_row_id_still_matches(self):
        registry = [_page_doc(3, chunk_id=101)]
        # The graph/keyword path labels page + content key but not the SQL row id.
        via_other_path = _page_doc(3)
        assert "chunk_id" not in via_other_path
        assert same_citation(registry[0], via_other_path)
        assert register_citation(registry, via_other_path) == 1
        assert len(registry) == 1

    def test_same_chunk_via_a_path_that_only_carries_the_row_id_matches(self):
        registry = [_page_doc(3)]  # page + key, no row id on the seed copy
        via_row = {"title": "annual-report.pdf", "source": "annual-report.pdf",
                   "text": SAME_PARAGRAPH, "chunk_key": SAME_KEY, "chunk_id": "101"}
        assert register_citation(registry, via_row) == 1
        assert len(registry) == 1

    def test_repeated_tool_calls_do_not_renumber(self):
        registry = []
        first = _page_doc(7)
        assert register_citation(registry, first) == 1
        # Second tool call returns the same hit plus a new page-9 chunk.
        assert register_citation(registry, _page_doc(7, score=0.5)) == 1
        assert register_citation(registry, _page_doc(9)) == 2
        assert [d["page"] for d in registry] == [7, 9]


@pytest.mark.unit
class TestSectionIdentity:
    """A chapter/section label separates same-text chunks without page numbers."""

    def test_same_text_in_two_sections_is_two_citations(self):
        base = {
            "title": "guide.md",
            "source": "guide.md",
            "text": "Run the migration before the cutover.",
            "chunk_key": chunk_key("Run the migration before the cutover."),
        }
        install = {**base, "section": "Installation"}
        upgrade = {**base, "section": "Upgrading"}
        registry = []
        assert register_citation(registry, install) == 1
        assert register_citation(registry, upgrade) == 2

    def test_same_section_copy_reuses_number(self):
        doc = {"title": "guide.md", "source": "guide.md", "text": "t",
               "chunk_key": chunk_key("t"), "section": "Configuration"}
        registry = [doc]
        assert register_citation(registry, {**doc, "score": 1.0}) == 1
        assert len(registry) == 1


@pytest.mark.unit
class TestOldRecordRecovery:
    """Sessions saved before location/chunk-key metadata must keep their numbers."""

    def test_old_sources_without_any_identity_fields_restore_positions(self):
        old_sources = [
            {"title": "old.pdf", "source": "/data/old.pdf", "text": "legacy passage one"},
            {"title": "old.pdf", "source": "/data/old.pdf", "text": "legacy passage two"},
        ]
        # Resume rebuilds the registry from the saved client source list.
        registry = list(old_sources)

        # A fresh retrieval hit for the first old chunk now carries the new
        # labels; it must resolve to the saved position, not append a third.
        fresh = {
            "title": "old.pdf",
            "source": "/data/old.pdf",
            "text": "legacy passage one",
            "chunk_key": chunk_key("legacy passage one"),
            "page": 1,
        }
        assert register_citation(registry, fresh) == 1
        assert len(registry) == 2
        assert registry[0] is old_sources[0]
        assert registry[1] is old_sources[1]

    def test_an_old_trimmed_excerpt_record_matches_a_full_hit(self):
        full = "z" * 1600
        saved = {"title": "old.pdf", "source": "old.pdf", "text": full[:1000] + "...",
                 "chunk_key": chunk_key(full)}
        registry = [saved]
        fresh = {"title": "old.pdf", "source": "old.pdf", "text": full,
                 "chunk_key": chunk_key(full)}
        assert register_citation(registry, fresh) == 1
        assert len(registry) == 1
        # The saved client excerpt is not overwritten by the fresh copy.
        assert registry[0]["text"].endswith("...")

    def test_old_duplicate_texts_without_locations_keep_both_positions(self):
        # Two distinct saved entries that predate location keys and happen to
        # share text: the persisted list is the client's source of truth, so
        # restoring the registry never collapses the seeded entries.
        old = [
            {"title": "dup.pdf", "source": "dup.pdf", "text": "identical line"},
            {"title": "dup.pdf", "source": "dup.pdf", "text": "identical line"},
        ]
        registry = list(old)
        assert len(registry) == 2
        # A content-only hit matches the first slot (legacy behaviour).
        assert register_citation(registry, {**old[0], "chunk_key": chunk_key("identical line")}) == 1
        assert len(registry) == 2


@pytest.mark.unit
class TestPauseResumeNumbering:
    """The numbering a paused turn saved is the numbering the resume continues."""

    def test_resume_registry_continues_after_the_saved_pages(self):
        # What the pause persisted as agent_config.retrieved_docs (the same
        # list the client's source panel renders, in citation order).
        saved = [_page_doc(2, text=SAME_PARAGRAPH[:100] + "..."),
                 _page_doc(5, text=SAME_PARAGRAPH[:100] + "...")]
        # The saved excerpts are trimmed; their keys/locations survive.
        saved[0]["chunk_key"] = SAME_KEY
        saved[1]["chunk_key"] = SAME_KEY

        registry = list(saved)
        # The approved pending search re-runs after resume and returns the
        # page-5 chunk through the retriever (full text, row id, score).
        assert register_citation(registry, _page_doc(5, chunk_id=417, score=0.9)) == 2
        # A hit from a tool round after the resume takes the next number.
        later = {
            "title": "annual-report.pdf", "source": "annual-report.pdf",
            "text": "a brand new passage", "chunk_key": chunk_key("a brand new passage"),
            "page": 12,
        }
        assert register_citation(registry, later) == 3
        assert [doc["page"] for doc in registry] == [2, 5, 12]

    def test_resume_merge_does_not_reorder_the_client_list(self):
        saved = [_page_doc(2), _page_doc(5)]
        executor = SimpleNamespace(citation_registry=list(saved), _loaded_tools={})
        agent = SimpleNamespace(retrieved_docs=list(saved), tool_executor=executor, user="u")
        agent._search_tool_docs = lambda: BaseAgent._search_tool_docs(agent)

        BaseAgent._collect_internal_sources(agent)

        assert [doc["page"] for doc in agent.retrieved_docs] == [2, 5]
        assert agent.retrieved_docs == executor.citation_registry or [
            d["page"] for d in agent.retrieved_docs
        ] == [d["page"] for d in executor.citation_registry]


@pytest.mark.unit
class TestLabelsCarryLocation:
    """Retrieval labels hand location metadata on to citation dicts."""

    def test_page_and_section_metadata_are_labelled(self):
        labels = labels_from_metadata(
            {"title": "report.pdf", "source": "report.pdf", "page": "5", "section": "Chapter 3"},
            SAME_PARAGRAPH,
            "source-uuid",
        )
        assert labels["page"] == 5
        assert labels["section"] == "Chapter 3"
        assert labels["chunk_key"] == SAME_KEY
        assert labels["source_id"] == "source-uuid"

    def test_chunk_row_id_is_labelled(self):
        labels = labels_from_metadata(
            {"page_number": 9, "chunk_id": "88"},
            "body",
            "src",
        )
        assert labels["page"] == 9
        assert labels["chunk_id"] == "88"

    def test_metadata_without_location_still_labels_as_before(self):
        labels = labels_from_metadata({"title": "notes.md"}, "hello", "src")
        assert labels == {
            "title": "notes.md",
            "source": "src",
            "filename": "notes.md",
            "source_id": "src",
            "chunk_key": chunk_key("hello"),
        }
