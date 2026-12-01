"""The chunk-by-key route forwards citation location locators to the store.

Two chunks can share a ``chunk_key`` (same paragraph on two pages). The
reader sends the cited ``chunk_id``/``page`` so the store resolves the exact
row; callers that send neither keep the historical ``(key, excerpt)`` call.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

pytestmark = pytest.mark.unit

KEY = "0123456789abcdef" * 2
SOURCE_ID = "00000000-0000-0000-0000-000000000001"


@pytest.fixture
def app():
    return Flask(__name__)


@contextmanager
def _readonly():
    yield MagicMock()


def _call(app, query_string, store):
    from docsgpt.api.user.sources.chunks import ChunkByKey

    access = SimpleNamespace(payload=lambda: {})
    with (
        patch("docsgpt.api.user.sources.chunks.db_readonly", _readonly),
        patch(
            "docsgpt.api.user.sources.chunks.load_source",
            return_value=({"id": SOURCE_ID}, access),
        ),
        patch(
            "docsgpt.api.user.sources.chunks.get_vector_store",
            return_value=store,
        ),
        patch(
            "docsgpt.api.user.sources.chunks._citation_source",
            return_value={"id": SOURCE_ID, "name": "r.pdf", "type": "file", "kind": "classic"},
        ),
        app.test_request_context(
            f"/api/sources/{SOURCE_ID}/chunk", query_string=query_string
        ),
    ):
        from flask import request

        request.decoded_token = {"sub": "user-1"}
        response = ChunkByKey().get(SOURCE_ID)
    return response


def test_locator_params_are_forwarded_to_the_store(app):
    store = MagicMock()
    store.get_chunk_by_key.return_value = {
        "doc_id": "27",
        "text": "same paragraph",
        "metadata": {"page": 5, "token_count": 3},
    }

    response = _call(
        app,
        {"chunk_key": KEY, "chunk_id": "27", "page": "5"},
        store,
    )

    assert response.status_code == 200
    store.get_chunk_by_key.assert_called_once_with(
        KEY, excerpt=None, chunk_id="27", page=5
    )
    assert response.json["chunk"]["doc_id"] == "27"


def test_no_locator_keeps_the_legacy_call_shape(app):
    store = MagicMock()
    store.get_chunk_by_key.return_value = {
        "doc_id": "11",
        "text": "same paragraph",
        "metadata": {"page": 2, "token_count": 3},
    }

    response = _call(app, {"chunk_key": KEY}, store)

    assert response.status_code == 200
    store.get_chunk_by_key.assert_called_once_with(KEY, excerpt=None)


def test_non_numeric_page_is_ignored(app):
    store = MagicMock()
    store.get_chunk_by_key.return_value = {
        "doc_id": "11",
        "text": "t",
        "metadata": {"token_count": 1},
    }

    response = _call(app, {"chunk_key": KEY, "page": "fifth"}, store)

    assert response.status_code == 200
    kwargs = store.get_chunk_by_key.call_args.kwargs
    assert "page" not in kwargs
    assert "chunk_id" not in kwargs
