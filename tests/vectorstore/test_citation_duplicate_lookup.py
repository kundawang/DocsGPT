"""Resolving a cited chunk among duplicate texts (same paragraph, two pages).

The citation identity now carries a page/row locator; the chunk lookup has to
use it so the reader opens the exact duplicate instead of the lowest-id row.
These tests exercise the mocked pgvector path and the scan-based base path
without a database.
"""


import pytest

from docsgpt.retriever.labels import chunk_key, location_matches

pytestmark = pytest.mark.unit

KEY = chunk_key("identical paragraph on two pages")


def _store():
    from tests.vectorstore.test_pgvector import _make_store

    store, _conn, cursor, _emb = _make_store(source_id="src-1")
    return store, cursor


class TestPgVectorDuplicateResolution:
    def test_page_locator_picks_the_matching_duplicate_row(self):
        store, cursor = _store()
        # Id-ordered rows: page 2 has the lower id, page 5 the cited one.
        cursor.fetchall.return_value = [
            (11, "identical paragraph on two pages", {"page": 2, "title": "r.pdf"}),
            (27, "identical paragraph on two pages", {"page": 5, "title": "r.pdf"}),
        ]

        found = store.get_chunk_by_key(KEY, page=5)

        assert found["doc_id"] == "27"
        assert found["metadata"]["page"] == 5
        # The page path scans all key rows (fetchall), not the LIMIT-1 helper.
        sql = " ".join(cursor.execute.call_args[0][0].split())
        assert "md5(text) = %s" in sql
        assert cursor.fetchall.called

    def test_page_without_a_matching_metadata_falls_back_to_lowest_id(self):
        store, cursor = _store()
        cursor.fetchall.return_value = [
            (11, "identical paragraph on two pages", {"page": 2}),
            (27, "identical paragraph on two pages", {"page": 5}),
        ]

        found = store.get_chunk_by_key(KEY, page=99)

        assert found["doc_id"] == "11"

    def test_chunk_id_uses_the_primary_key_lookup(self):
        store, cursor = _store()
        cursor.fetchone.return_value = (27, "identical paragraph on two pages", {"page": 5})

        found = store.get_chunk_by_key(KEY, chunk_id="27")

        assert found["doc_id"] == "27"
        sql, params = cursor.execute.call_args[0]
        assert "id = %s" in " ".join(sql.split())
        assert params == ("src-1", 27)
        cursor.fetchone.assert_called_once()

    def test_without_locators_the_legacy_lowest_id_lookup_is_used(self):
        store, cursor = _store()
        cursor.fetchone.return_value = (11, "identical paragraph on two pages", {"page": 2})

        found = store.get_chunk_by_key(KEY)

        assert found["doc_id"] == "11"
        sql = " ".join(cursor.execute.call_args[0][0].split())
        assert sql.endswith("ORDER BY id LIMIT 1;")

    def test_page_disambiguation_also_filters_the_excerpt_fallback(self):
        store, cursor = _store()
        # Key query finds nothing; the excerpt scan returns two containing rows.
        cursor.fetchall.side_effect = [[], [
            (11, "prefix identical paragraph on two pages suffix", {"page": 2}),
            (27, "prefix identical paragraph on two pages suffix", {"page": 5}),
        ]]

        found = store.get_chunk_by_key(KEY, excerpt="identical paragraph", page=5)

        assert found["doc_id"] == "27"
        assert cursor.execute.call_count == 2


class TestBaseScanDuplicateSelection:
    def _store_with_chunks(self, chunks):
        from docsgpt.vectorstore.base import BaseVectorStore

        class _ScanStore(BaseVectorStore):
            def search(self, *args, **kwargs):
                return []

            def add_texts(self, texts, metadatas=None, *args, **kwargs):
                return []

            def get_chunks(self):
                return chunks

        return _ScanStore()

    def test_page_selects_between_duplicate_scanned_chunks(self):
        chunks = [
            {"doc_id": "11", "text": "same", "metadata": {"page": 2}},
            {"doc_id": "27", "text": "same", "metadata": {"page": 5}},
        ]
        store = self._store_with_chunks(chunks)
        found = store.get_chunk_by_key(chunk_key("same"), page=5)
        assert found["doc_id"] == "27"

    def test_chunk_id_selects_exact_scanned_row(self):
        chunks = [
            {"doc_id": "11", "text": "same", "metadata": {"page": 2}},
            {"doc_id": "27", "text": "same", "metadata": {"page": 5}},
        ]
        store = self._store_with_chunks(chunks)
        found = store.get_chunk_by_key(chunk_key("same"), chunk_id="27")
        assert found["doc_id"] == "27"

    def test_no_locator_keeps_first_copy(self):
        chunks = [
            {"doc_id": "11", "text": "same", "metadata": {"page": 2}},
            {"doc_id": "27", "text": "same", "metadata": {"page": 5}},
        ]
        store = self._store_with_chunks(chunks)
        found = store.get_chunk_by_key(chunk_key("same"))
        assert found["doc_id"] == "11"

    def test_location_matches_known_page_keys(self):
        assert location_matches({"page_number": 3}, page="3")
        assert location_matches({"page": 3}, chunk_id=None)
        assert not location_matches({"page": 3}, page=4)
        assert location_matches({"chunk_id": "9"}, chunk_id="9")
        assert not location_matches({"chunk_id": "9"}, chunk_id="10")
        # No locator supplied is unconstrained.
        assert location_matches({"page": 3})
