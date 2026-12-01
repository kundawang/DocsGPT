"""Per-source search deadlines reach the actual store clients.

The fan-out computes one absolute monotonic deadline for the whole retrieval
and forwards it to every store's ``search`` under
``SOURCE_DEADLINE_KWARG``. These tests pin what each client does with it:

* remote backends turn the remaining time into their own request timeout;
* local/in-process backends (faiss) ignore it safely;
* a client that does not understand the kwarg must never crash on it.
"""

import inspect
import time
from unittest.mock import MagicMock, Mock

import pytest

from docsgpt.retriever.fanout import SOURCE_DEADLINE_KWARG
from docsgpt.vectorstore.base import remaining_seconds


@pytest.mark.unit
class TestRemainingSeconds:
    def test_none_deadline_is_unbounded(self):
        assert remaining_seconds(None) is None

    def test_past_deadline_clamps_to_a_positive_floor(self):
        assert remaining_seconds(time.monotonic() - 5) == 0.001

    def test_future_deadline_returns_remaining_time(self):
        remaining = remaining_seconds(time.monotonic() + 1.25)
        assert 1.2 < remaining <= 1.25

    def test_non_numeric_deadline_is_ignored(self):
        assert remaining_seconds("soon") is None


@pytest.mark.unit
class TestPgVectorDeadline:
    def _store(self):
        from tests.vectorstore.test_pgvector import _make_store

        store, mock_conn, mock_cursor, _ = _make_store()
        mock_cursor.fetchall.return_value = []
        return store, mock_cursor

    def test_sets_a_statement_timeout_for_the_search(self):
        store, mock_cursor = self._store()
        deadline = time.monotonic() + 0.8

        store.search_with_scores("q", k=2, query_vector=[0.1], **{SOURCE_DEADLINE_KWARG: deadline})

        timeout_calls = [
            c.args[0]
            for c in mock_cursor.execute.call_args_list
            if "statement_timeout" in c.args[0]
        ]
        assert len(timeout_calls) == 1
        # A local SET LOCAL in whole milliseconds (a bare integer is ms),
        # derived from the remaining seconds rather than interpolated elsewhere.
        assert timeout_calls[0].startswith("SET LOCAL statement_timeout = ")
        assert timeout_calls[0].rstrip().endswith(";")
        millis = int(timeout_calls[0].split("=")[1].strip().rstrip(";"))
        assert 700 <= millis <= 800

    def test_no_deadline_sets_no_timeout(self):
        store, mock_cursor = self._store()

        store.search_with_scores("q", k=2, query_vector=[0.1])

        assert all(
            "statement_timeout" not in c.args[0] for c in mock_cursor.execute.call_args_list
        )

    def test_a_canceled_statement_raises_as_a_timeout(self):
        import psycopg

        store, mock_cursor = self._store()
        # ``_make_store`` mocks the psycopg module in sys.modules; the real
        # exception hierarchy is what production's isinstance check uses.
        store._psycopg = psycopg
        mock_cursor.execute.side_effect = psycopg.errors.QueryCanceled("statement timeout")

        with pytest.raises(TimeoutError):
            store.search_with_scores(
                "q", k=2, query_vector=[0.1], **{SOURCE_DEADLINE_KWARG: time.monotonic() + 1}
            )


@pytest.mark.unit
class TestQdrantDeadline:
    def _store(self):
        from docsgpt.vectorstore.qdrant import QdrantStore

        embedder = Mock()
        embedder.embed_query = Mock(return_value=[0.1, 0.2, 0.3])
        store = QdrantStore.__new__(QdrantStore)
        store._embeddings = embedder
        store._collection = "col"
        store._filter = object()
        store._client = Mock()
        store._client.query_points.return_value = Mock(points=[])
        return store

    def test_query_points_gets_the_remaining_timeout(self):
        store = self._store()

        store.search_with_scores(
            "q", k=2, query_vector=[0.1], **{SOURCE_DEADLINE_KWARG: time.monotonic() + 2}
        )

        kwargs = store._client.query_points.call_args.kwargs
        assert 1.9 < kwargs["timeout"] <= 2.0

    def test_no_deadline_forwards_no_timeout_override(self):
        store = self._store()

        store.search_with_scores("q", k=2, query_vector=[0.1])

        assert "timeout" not in store._client.query_points.call_args.kwargs


@pytest.mark.unit
class TestMilvusDeadline:
    def _store(self):
        from docsgpt.vectorstore.document_class import Document
        from docsgpt.vectorstore.milvus import MilvusStore

        store = MilvusStore.__new__(MilvusStore)
        store._embeddings = Mock()
        store._collection = "col"
        store._source_id = "x"
        store._client = Mock()
        store._client.search.return_value = [[]]

        def _to_document(row):
            return Document(page_content=row.get("text", ""), metadata=row.get("metadata") or {})

        store._to_document = staticmethod(_to_document)
        return store

    def test_search_gets_the_remaining_timeout(self):
        store = self._store()

        store.search_with_scores(
            "q", k=2, query_vector=[0.1], **{SOURCE_DEADLINE_KWARG: time.monotonic() + 3}
        )

        kwargs = store._client.search.call_args.kwargs
        assert 2.9 < kwargs["timeout"] <= 3.0

    def test_no_deadline_forwards_no_timeout_override(self):
        store = self._store()

        store.search_with_scores("q", k=2, query_vector=[0.1])

        assert "timeout" not in store._client.search.call_args.kwargs


@pytest.mark.unit
class TestMongoDeadline:
    def _store(self):
        from docsgpt.vectorstore.mongodb import MongoDBVectorStore

        store = MongoDBVectorStore.__new__(MongoDBVectorStore)
        store._embedding = Mock()
        store._embedding_key = "embedding"
        store._text_key = "text"
        store._index_name = "idx"
        store._source_id = "src"
        store._collection = Mock()
        store._collection.aggregate.return_value = iter([])
        return store

    def test_aggregate_cursor_gets_max_time_ms(self):
        store = self._store()

        store.search_with_scores(
            "q", k=2, query_vector=[0.1], **{SOURCE_DEADLINE_KWARG: time.monotonic() + 1.5}
        )

        kwargs = store._collection.aggregate.call_args.kwargs
        assert 1400 < kwargs["maxTimeMS"] <= 1500

    def test_no_deadline_forwards_no_max_time(self):
        store = self._store()

        store.search_with_scores("q", k=2, query_vector=[0.1])

        assert "maxTimeMS" not in store._collection.aggregate.call_args.kwargs


@pytest.mark.unit
class TestElasticAndFaissSwallowTheDeadline:
    def test_faiss_ignores_an_unknown_deadline_kwarg(self):
        from docsgpt.vectorstore.faiss import FaissStore

        store = FaissStore.__new__(FaissStore)
        store.index = None

        # Empty index returns before touching anything; the kwarg must not raise.
        assert store.search("q", k=2, **{SOURCE_DEADLINE_KWARG: time.monotonic() + 1}) == []

    def test_elasticsearch_search_accepts_the_deadline_kwarg(self):
        from docsgpt.vectorstore.elasticsearch import ElasticsearchStore

        store = ElasticsearchStore.__new__(ElasticsearchStore)
        store.source_id = "src"
        store.index_name = "idx"
        store.embeddings_key = None
        store.docsearch = Mock()
        store.docsearch.search.return_value = {"hits": {"hits": []}}

        results = store.search(
            "q", k=2, query_vector=[0.1], **{SOURCE_DEADLINE_KWARG: time.monotonic() + 1}
        )

        assert results == []
        store.docsearch.search.assert_called_once()


@pytest.mark.unit
class TestDeadlineContract:
    """Every concrete search signature keeps **kwargs so the kwarg never breaks a store."""

    def test_every_store_search_accepts_var_keyword(self):
        from docsgpt.vectorstore import faiss, milvus, mongodb, pgvector, qdrant
        from docsgpt.vectorstore.elasticsearch import ElasticsearchStore

        classes = (
            faiss.FaissStore,
            qdrant.QdrantStore,
            milvus.MilvusStore,
            mongodb.MongoDBVectorStore,
            pgvector.PGVectorStore,
            ElasticsearchStore,
        )
        for cls in classes:
            params = inspect.signature(cls.search).parameters.values()
            assert any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params), cls

    def test_a_mock_store_used_by_retriever_tests_accepts_the_kwarg(self):
        mock_store = MagicMock()
        mock_store.search.return_value = []
        mock_store.search("q", k=2, **{SOURCE_DEADLINE_KWARG: time.monotonic() + 1})
        mock_store.search.assert_called_once()
