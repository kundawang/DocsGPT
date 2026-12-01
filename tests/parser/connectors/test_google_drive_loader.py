"""Tests for GoogleDriveLoader."""

import copy
import os
import json
from unittest.mock import MagicMock, patch

import httplib2
import pytest
from googleapiclient.errors import HttpError

from tests.parser.connectors.token_patch import patch_tokens

from docsgpt.parser.schema.base import Document


def _make_loader(service=None):
    """Create a GoogleDriveLoader with mocked dependencies."""
    with patch("docsgpt.parser.connectors.google_drive.loader.GoogleDriveAuth") as MockAuth:
        mock_auth = MagicMock()
        token_info = {
            "access_token": "at",
            "refresh_token": "rt",
        }
        mock_creds = MagicMock()
        mock_creds.token = "at"
        mock_creds.expired = False
        mock_creds.refresh_token = "rt"
        mock_auth.create_credentials_from_token_info.return_value = mock_creds
        mock_auth.build_drive_service.return_value = service or MagicMock()
        MockAuth.return_value = mock_auth

        from docsgpt.parser.connectors.google_drive.loader import GoogleDriveLoader
        with patch_tokens(token_info):
            loader = GoogleDriveLoader("session_tok")
    return loader


@pytest.fixture
def mock_service():
    return MagicMock()


@pytest.fixture
def loader(mock_service):
    return _make_loader(mock_service)


class TestGoogleDriveLoaderInit:

    @pytest.mark.unit
    def test_init_sets_attributes(self, loader):
        assert loader.session_token == "session_tok"
        assert loader.credentials is not None
        assert loader.service is not None
        assert loader.next_page_token is None

    @pytest.mark.unit
    def test_init_service_failure_sets_none(self):
        with patch("docsgpt.parser.connectors.google_drive.loader.GoogleDriveAuth") as MockAuth:
            mock_auth = MagicMock()
            token_info = {
                "access_token": "at", "refresh_token": "rt"
            }
            mock_creds = MagicMock()
            mock_creds.token = "at"
            mock_auth.create_credentials_from_token_info.return_value = mock_creds
            mock_auth.build_drive_service.side_effect = Exception("service fail")
            MockAuth.return_value = mock_auth

            from docsgpt.parser.connectors.google_drive.loader import GoogleDriveLoader
            with patch_tokens(token_info):
                loader = GoogleDriveLoader("st")
            assert loader.service is None


class TestProcessFile:

    @pytest.mark.unit
    def test_supported_mime_type_with_content(self, loader):
        loader._download_file_content = MagicMock(return_value="file content")
        metadata = {
            "id": "f1",
            "name": "test.pdf",
            "mimeType": "application/pdf",
            "size": 1024,
            "createdTime": "2025-01-01T00:00:00Z",
            "modifiedTime": "2025-01-02T00:00:00Z",
            "parents": ["root"],
        }
        doc = loader._process_file(metadata, load_content=True)
        assert doc is not None
        assert doc.text == "file content"
        assert doc.doc_id == "f1"
        assert doc.extra_info["file_name"] == "test.pdf"
        assert doc.extra_info["source"] == "google_drive"

    @pytest.mark.unit
    def test_supported_mime_type_no_content(self, loader):
        metadata = {
            "id": "f1",
            "name": "test.pdf",
            "mimeType": "application/pdf",
        }
        doc = loader._process_file(metadata, load_content=False)
        assert doc is not None
        assert doc.text == ""
        assert doc.doc_id == "f1"

    @pytest.mark.unit
    def test_unsupported_mime_type_returns_none(self, loader):
        metadata = {
            "id": "f1",
            "name": "test.zip",
            "mimeType": "application/zip",
        }
        doc = loader._process_file(metadata)
        assert doc is None

    @pytest.mark.unit
    def test_download_failure_returns_none(self, loader):
        loader._download_file_content = MagicMock(return_value=None)
        metadata = {
            "id": "f1",
            "name": "test.txt",
            "mimeType": "text/plain",
        }
        doc = loader._process_file(metadata, load_content=True)
        assert doc is None

    @pytest.mark.unit
    def test_exception_returns_none(self, loader):
        loader._download_file_content = MagicMock(side_effect=Exception("fail"))
        metadata = {
            "id": "f1",
            "name": "test.txt",
            "mimeType": "text/plain",
        }
        doc = loader._process_file(metadata, load_content=True)
        assert doc is None


class TestLoadData:

    @pytest.mark.unit
    def test_load_specific_files(self, loader):
        doc = Document(text="content", doc_id="f1", extra_info={"file_name": "test.pdf"})
        loader._load_file_by_id = MagicMock(return_value=doc)

        result = loader.load_data({"file_ids": ["f1"]})
        assert len(result) == 1
        assert result[0].doc_id == "f1"

    @pytest.mark.unit
    def test_load_files_with_search_filter(self, loader):
        doc = Document(text="c", doc_id="f1", extra_info={"file_name": "report.pdf"})
        loader._load_file_by_id = MagicMock(return_value=doc)

        result = loader.load_data({"file_ids": ["f1"], "search_query": "report"})
        assert len(result) == 1

        result = loader.load_data({"file_ids": ["f1"], "search_query": "other"})
        assert len(result) == 0

    @pytest.mark.unit
    def test_load_files_error_continues(self, loader):
        loader._load_file_by_id = MagicMock(side_effect=Exception("fail"))
        result = loader.load_data({"file_ids": ["f1", "f2"]})
        assert len(result) == 0

    @pytest.mark.unit
    def test_browse_mode_uses_list_items(self, loader):
        docs = [Document(text="", doc_id="f1", extra_info={})]
        loader._list_items_in_parent = MagicMock(return_value=docs)

        result = loader.load_data({"folder_id": "folder1", "limit": 50})
        loader._list_items_in_parent.assert_called_once_with(
            "folder1", limit=50, load_content=True, page_token=None, search_query=None
        )
        assert len(result) == 1

    @pytest.mark.unit
    def test_browse_mode_defaults_to_root(self, loader):
        loader._list_items_in_parent = MagicMock(return_value=[])
        loader.load_data({})
        loader._list_items_in_parent.assert_called_once_with(
            "root", limit=100, load_content=True, page_token=None, search_query=None
        )

    @pytest.mark.unit
    def test_session_token_mismatch_logs_warning(self, loader):
        loader._list_items_in_parent = MagicMock(return_value=[])
        loader.load_data({"session_token": "different_token"})
        # Should not raise, just logs

    @pytest.mark.unit
    def test_load_data_with_list_only(self, loader):
        loader._list_items_in_parent = MagicMock(return_value=[])
        loader.load_data({"list_only": True})
        loader._list_items_in_parent.assert_called_once_with(
            "root", limit=100, load_content=False, page_token=None, search_query=None
        )

    @pytest.mark.unit
    def test_load_data_with_page_token(self, loader):
        loader._list_items_in_parent = MagicMock(return_value=[])
        loader.load_data({"page_token": "next_page"})
        loader._list_items_in_parent.assert_called_once_with(
            "root", limit=100, load_content=True, page_token="next_page", search_query=None
        )

    @pytest.mark.unit
    def test_401_retry_is_inside_load_by_id(self, loader):
        """The refresh + single retry happens in ``_load_file_by_id``; load_data just collects."""
        doc = Document(text="c", doc_id="f1", extra_info={"file_name": "test.pdf"})
        loader._load_file_by_id = MagicMock(return_value=doc)

        result = loader.load_data({"file_ids": ["f1"]})
        assert len(result) == 1
        assert result[0].doc_id == "f1"
        # The old _credential_refreshed flag hook is gone: one call per file.
        loader._load_file_by_id.assert_called_once_with("f1", load_content=True)
        assert not hasattr(loader, "_credential_refreshed")

    @pytest.mark.unit
    def test_connector_auth_error_stops_the_file_batch(self, loader):
        """A terminal auth failure (no refresh / refresh rejected) is explicit, not skipped."""
        from docsgpt.parser.connectors.base import ConnectorAuthError

        loader._load_file_by_id = MagicMock(side_effect=ConnectorAuthError("reconnect"))
        with pytest.raises(ConnectorAuthError, match="reconnect"):
            loader.load_data({"file_ids": ["f1", "f2"]})
        # The first dead sign-in aborts the batch instead of trying every file.
        assert loader._load_file_by_id.call_count == 1

    @pytest.mark.unit
    def test_outer_exception_raises(self, loader):
        """The outer try/except in load_data re-raises unexpected errors."""
        loader._list_items_in_parent = MagicMock(side_effect=RuntimeError("unexpected"))
        with pytest.raises(RuntimeError, match="unexpected"):
            loader.load_data({})


class TestLoadFileById:

    @pytest.mark.unit
    def test_loads_file_metadata_and_processes(self, loader, mock_service):
        mock_service.files.return_value.get.return_value.execute.return_value = {
            "id": "f1", "name": "test.txt", "mimeType": "text/plain"
        }
        loader._process_file = MagicMock(return_value=Document(text="t", doc_id="f1", extra_info={}))
        doc = loader._load_file_by_id("f1")
        assert doc is not None

    @pytest.mark.unit
    def test_http_401_refreshes_and_retries_once(self, loader, mock_service):
        """A 401 triggers one connection-service refresh and one retry of the metadata call."""
        from docsgpt.parser.connectors.base import ConnectorAuthError  # noqa: F401

        resp = MagicMock()
        resp.status = 401
        ok_metadata = {"id": "f1", "name": "test.txt", "mimeType": "text/plain"}
        execute = mock_service.files.return_value.get.return_value.execute
        execute.side_effect = [HttpError(resp, b"unauth"), ok_metadata]

        refreshed = {"access_token": "new-at", "refresh_token": "rt", "expiry": None}
        loader._refresh_rejected_token = MagicMock(return_value=refreshed)
        doc = Document(text="t", doc_id="f1", extra_info={})
        loader._process_file = MagicMock(return_value=doc)

        result = loader._load_file_by_id("f1")

        assert result is doc
        # The rejected token is the one the failed request carried.
        loader._refresh_rejected_token.assert_called_once_with("at")
        # Exactly one original attempt + one retried attempt.
        assert execute.call_count == 2
        # The renewed token is applied to the credentials the client wraps.
        assert loader.credentials.token == "new-at"
        loader._process_file.assert_called_once_with(ok_metadata, load_content=True)

    @pytest.mark.unit
    def test_http_401_without_refresh_token_raises_auth_error(self, loader, mock_service):
        """The connection service reports no refresh token: an explicit ConnectorAuthError."""
        from docsgpt.connectors.service import ConnectionUnavailable
        from docsgpt.parser.connectors.base import ConnectorAuthError

        resp = MagicMock()
        resp.status = 401
        mock_service.files.return_value.get.return_value.execute.side_effect = HttpError(resp, b"unauth")
        loader._refresh_rejected_token = MagicMock(
            side_effect=ConnectionUnavailable(
                "The sign-in expired and cannot be renewed. Reconnect to continue.",
                connection_id="conn-1",
            )
        )

        with pytest.raises(ConnectorAuthError) as excinfo:
            loader._load_file_by_id("f1")
        assert isinstance(excinfo.value.__cause__, ConnectionUnavailable)
        # The original 401 request was not retried after the failed refresh.
        assert mock_service.files.return_value.get.return_value.execute.call_count == 1

    @pytest.mark.unit
    def test_http_401_refresh_failure_raises_auth_error(self, loader, mock_service):
        """A refresh that fails (grant rejected / provider error) is an explicit auth error."""
        from docsgpt.connectors.service import ConnectionUnavailable
        from docsgpt.parser.connectors.base import ConnectorAuthError

        resp = MagicMock()
        resp.status = 401
        mock_service.files.return_value.get.return_value.execute.side_effect = HttpError(resp, b"unauth")
        loader._refresh_rejected_token = MagicMock(
            side_effect=ConnectionUnavailable("The provider rejected the stored sign-in: RefreshError")
        )

        with pytest.raises(ConnectorAuthError):
            loader._load_file_by_id("f1")

    @pytest.mark.unit
    def test_http_401_after_refresh_still_401_raises_auth_error(self, loader, mock_service):
        """The single retry still answering 401 is terminal, never a refresh loop."""
        from docsgpt.parser.connectors.base import ConnectorAuthError

        resp = MagicMock()
        resp.status = 401
        execute = mock_service.files.return_value.get.return_value.execute
        execute.side_effect = HttpError(resp, b"still unauth")
        loader._refresh_rejected_token = MagicMock(
            return_value={"access_token": "new-at", "refresh_token": "rt"}
        )

        with pytest.raises(ConnectorAuthError):
            loader._load_file_by_id("f1")
        assert execute.call_count == 2
        loader._refresh_rejected_token.assert_called_once_with("at")

    @pytest.mark.unit
    def test_http_403_is_not_refreshed_and_returns_none(self, loader, mock_service):
        """A permission refusal (403) is not a refreshable auth error: no refresh, file reported as None."""
        resp = MagicMock()
        resp.status = 403
        resp_reason = _http_error(403, "insufficientFilePermissions")
        mock_service.files.return_value.get.return_value.execute.side_effect = resp_reason
        loader._refresh_rejected_token = MagicMock()

        result = loader._load_file_by_id("f1")

        assert result is None
        loader._refresh_rejected_token.assert_not_called()
        assert mock_service.files.return_value.get.return_value.execute.call_count == 1

    @pytest.mark.unit
    def test_http_500_returns_none(self, loader, mock_service):
        from googleapiclient.errors import HttpError
        resp = MagicMock()
        resp.status = 500
        mock_service.files.return_value.get.return_value.execute.side_effect = HttpError(resp, b"server error")
        result = loader._load_file_by_id("f1")
        assert result is None

    @pytest.mark.unit
    def test_general_exception_returns_none(self, loader, mock_service):
        mock_service.files.return_value.get.return_value.execute.side_effect = Exception("fail")
        result = loader._load_file_by_id("f1")
        assert result is None

    @pytest.mark.unit
    def test_ensure_service_called(self, loader):
        loader.service = None
        loader.auth.build_drive_service.return_value = MagicMock()
        loader.auth.build_drive_service.return_value.files.return_value.get.return_value.execute.return_value = {
            "id": "f1", "name": "t.txt", "mimeType": "text/plain"
        }
        loader._process_file = MagicMock(return_value=None)
        loader._load_file_by_id("f1")
        loader.auth.build_drive_service.assert_called()


class TestListItemsInParent:

    @pytest.mark.unit
    def test_lists_files_and_folders(self, loader, mock_service):
        mock_service.files.return_value.list.return_value.execute.return_value = {
            "files": [
                {"id": "folder1", "name": "Docs", "mimeType": "application/vnd.google-apps.folder"},
                {"id": "file1", "name": "test.txt", "mimeType": "text/plain"},
            ],
            "nextPageToken": None,
        }
        loader._process_file = MagicMock(return_value=Document(text="", doc_id="file1", extra_info={}))
        docs = loader._list_items_in_parent("root", limit=100)
        assert len(docs) == 2
        assert docs[0].extra_info.get("is_folder") is True

    @pytest.mark.unit
    def test_search_query_modifies_drive_query(self, loader, mock_service):
        mock_service.files.return_value.list.return_value.execute.return_value = {
            "files": [], "nextPageToken": None
        }
        loader._list_items_in_parent("root", search_query="report")
        call_args = mock_service.files.return_value.list.call_args
        assert "name contains 'report'" in call_args.kwargs.get("q", "")

    @pytest.mark.unit
    def test_limit_stops_early(self, loader, mock_service):
        mock_service.files.return_value.list.return_value.execute.return_value = {
            "files": [
                {"id": f"f{i}", "name": f"file{i}.txt", "mimeType": "text/plain"} for i in range(10)
            ],
            "nextPageToken": "next",
        }
        loader._process_file = MagicMock(side_effect=lambda m, **kw: Document(text="", doc_id=m["id"], extra_info={}))
        docs = loader._list_items_in_parent("root", limit=3)
        assert len(docs) == 3

    @pytest.mark.unit
    def test_pagination_stores_next_page_token(self, loader, mock_service):
        mock_service.files.return_value.list.return_value.execute.return_value = {
            "files": [{"id": "f1", "name": "f.txt", "mimeType": "text/plain"}],
            "nextPageToken": "page2",
        }
        loader._process_file = MagicMock(return_value=Document(text="", doc_id="f1", extra_info={}))
        loader._list_items_in_parent("root", limit=1)
        assert loader.next_page_token == "page2"

    @pytest.mark.unit
    def test_limit_breaks_loop_when_remaining_zero(self, loader, mock_service):
        """When limit is exactly met after first page, the while loop breaks via remaining==0."""
        call_count = [0]
        def list_side_effect(**kw):
            call_count[0] += 1
            mock = MagicMock()
            if call_count[0] == 1:
                mock.execute.return_value = {
                    "files": [
                        {"id": "f1", "name": "f1.txt", "mimeType": "text/plain"},
                        {"id": "f2", "name": "f2.txt", "mimeType": "text/plain"},
                    ],
                    "nextPageToken": "page2",
                }
            else:
                # Should not reach here if break works correctly
                mock.execute.return_value = {"files": [], "nextPageToken": None}
            return mock

        mock_service.files.return_value.list.side_effect = list_side_effect
        loader._process_file = MagicMock(side_effect=lambda m, **kw: Document(text="", doc_id=m["id"], extra_info={}))
        # limit=2, first page returns exactly 2 files with nextPageToken
        # Since items don't hit the inner limit check (it checks after each item),
        # it should loop back and break at remaining==0
        docs = loader._list_items_in_parent("root", limit=2)
        assert len(docs) == 2

    @pytest.mark.unit
    def test_exception_returns_partial_results(self, loader, mock_service):
        mock_service.files.return_value.list.return_value.execute.side_effect = Exception("api error")
        docs = loader._list_items_in_parent("root")
        assert docs == []


class TestBrowseSharedDrives:

    @pytest.mark.unit
    def test_top_level_lists_shared_drives_first(self, loader, mock_service):
        mock_service.drives.return_value.list.return_value.execute.return_value = {
            "drives": [{"id": "drive-1", "name": "Engineering"}],
        }
        my_drive = [Document(text="", doc_id="f1", extra_info={"file_name": "a.txt"})]
        loader._list_items_in_parent = MagicMock(return_value=my_drive)

        result = loader.load_data({"limit": 10})

        assert [d.doc_id for d in result] == ["drive-1", "f1"]
        assert result[0].extra_info["is_folder"] is True
        assert result[0].extra_info["file_name"] == "Engineering"
        loader._list_items_in_parent.assert_called_once_with(
            "root", limit=9, load_content=True, page_token=None, search_query=None
        )
        assert mock_service.drives.return_value.list.call_args.kwargs["pageSize"] == 9

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "inputs",
        [{"folder_id": "folder1"}, {"page_token": "next"}, {"search_query": "report"}],
    )
    def test_shared_drives_only_on_the_first_top_level_page(self, loader, mock_service, inputs):
        loader._list_items_in_parent = MagicMock(return_value=[])
        loader.load_data(inputs)
        mock_service.drives.return_value.list.assert_not_called()

    @pytest.mark.unit
    def test_shared_drive_listing_failure_still_lists_my_drive(self, loader, mock_service):
        mock_service.drives.return_value.list.return_value.execute.side_effect = Exception("403")
        my_drive = [Document(text="", doc_id="f1", extra_info={})]
        loader._list_items_in_parent = MagicMock(return_value=my_drive)
        assert loader.load_data({}) == my_drive

    @pytest.mark.unit
    def test_folder_in_shared_drive_listed_within_its_drive(self, loader, mock_service):
        mock_service.files.return_value.get.return_value.execute.return_value = {"driveId": "drive-1"}
        mock_service.files.return_value.list.return_value.execute.return_value = {"files": []}
        loader._list_items_in_parent("drive-1")
        kwargs = mock_service.files.return_value.list.call_args.kwargs
        assert kwargs["corpora"] == "drive"
        assert kwargs["driveId"] == "drive-1"

    @pytest.mark.unit
    @pytest.mark.parametrize("folder, metadata", [("root", None), ("folder1", {})])
    def test_my_drive_listing_uses_default_corpus(self, loader, mock_service, folder, metadata):
        mock_service.files.return_value.get.return_value.execute.return_value = metadata
        mock_service.files.return_value.list.return_value.execute.return_value = {"files": []}
        loader._list_items_in_parent(folder)
        assert "corpora" not in mock_service.files.return_value.list.call_args.kwargs

    @pytest.mark.unit
    def test_unreadable_folder_scope_falls_back_to_default(self, loader, mock_service):
        mock_service.files.return_value.get.return_value.execute.side_effect = Exception("404")
        mock_service.files.return_value.list.return_value.execute.return_value = {"files": []}
        loader._list_items_in_parent("folder1")
        assert "corpora" not in mock_service.files.return_value.list.call_args.kwargs


class TestDownloadFileContent:

    @pytest.mark.unit
    def test_download_regular_file(self, loader, mock_service):
        mock_request = MagicMock()
        mock_service.files.return_value.get_media.return_value = mock_request

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload") as MockDownload:
            mock_dl = MagicMock()
            mock_dl.next_chunk.side_effect = [(None, False), (None, True)]
            MockDownload.return_value = mock_dl

            with patch("io.BytesIO") as MockBytesIO:
                mock_bio = MagicMock()
                mock_bio.getvalue.return_value = b"file content"
                MockBytesIO.return_value = mock_bio

                content = loader._download_file_content("f1", "text/plain")

        assert content == "file content"

    @pytest.mark.unit
    def test_download_google_workspace_file_uses_export(self, loader, mock_service):
        mock_request = MagicMock()
        mock_service.files.return_value.export_media.return_value = mock_request

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload") as MockDownload:
            mock_dl = MagicMock()
            mock_dl.next_chunk.return_value = (None, True)
            MockDownload.return_value = mock_dl

            with patch("io.BytesIO") as MockBytesIO:
                mock_bio = MagicMock()
                mock_bio.getvalue.return_value = b"exported"
                MockBytesIO.return_value = mock_bio

                content = loader._download_file_content("f1", "application/vnd.google-apps.document")

        mock_service.files.return_value.export_media.assert_called_once()
        assert content == "exported"

    @pytest.mark.unit
    def test_unicode_decode_error_returns_none(self, loader, mock_service):
        mock_request = MagicMock()
        mock_service.files.return_value.get_media.return_value = mock_request

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload") as MockDownload:
            mock_dl = MagicMock()
            mock_dl.next_chunk.return_value = (None, True)
            MockDownload.return_value = mock_dl

            with patch("io.BytesIO") as MockBytesIO:
                mock_bio = MagicMock()
                mock_bio.getvalue.return_value = MagicMock()
                mock_bio.getvalue.return_value.decode.side_effect = UnicodeDecodeError("utf-8", b"", 0, 1, "bad")
                MockBytesIO.return_value = mock_bio

                result = loader._download_file_content("f1", "application/pdf")
        assert result is None

    @pytest.mark.unit
    def test_download_401_refreshes_and_retries_the_download_once(self, loader, mock_service):
        """A 401 from the chunk loop refreshes and replays the whole download once."""
        resp = MagicMock()
        resp.status = 401
        mock_request = MagicMock()
        mock_service.files.return_value.get_media.return_value = mock_request
        loader._refresh_rejected_token = MagicMock(
            return_value={"access_token": "new-at", "refresh_token": "rt"}
        )

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload") as MockDownload:
            mock_dl = MagicMock()
            mock_dl.next_chunk.side_effect = [HttpError(resp, b"unauth"), (None, True)]
            MockDownload.return_value = mock_dl
            with patch("io.BytesIO") as MockBytesIO:
                mock_bio = MagicMock()
                mock_bio.getvalue.return_value = b"after-refresh"
                MockBytesIO.return_value = mock_bio
                content = loader._download_file_content("f1", "text/plain")

        assert content == "after-refresh"
        loader._refresh_rejected_token.assert_called_once_with("at")
        assert mock_dl.next_chunk.call_count == 2
        # Two download attempts: the failed one and the retried one.
        assert MockDownload.call_count == 2

    @pytest.mark.unit
    def test_download_401_refresh_failure_raises_auth_error(self, loader, mock_service):
        from docsgpt.connectors.service import ConnectionUnavailable
        from docsgpt.parser.connectors.base import ConnectorAuthError

        resp = MagicMock()
        resp.status = 401
        mock_service.files.return_value.get_media.return_value = MagicMock()
        loader._refresh_rejected_token = MagicMock(
            side_effect=ConnectionUnavailable("cannot renew", connection_id="conn-1")
        )

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload") as MockDownload:
            mock_dl = MagicMock()
            mock_dl.next_chunk.side_effect = HttpError(resp, b"unauth")
            MockDownload.return_value = mock_dl
            with pytest.raises(ConnectorAuthError):
                loader._download_file_content("f1", "text/plain")

    @pytest.mark.unit
    def test_download_403_is_a_plain_failure_without_refresh(self, loader, mock_service):
        """A download 403 (permission) is returned as None by the content helper; no refresh."""
        mock_service.files.return_value.get_media.return_value = MagicMock()
        loader._refresh_rejected_token = MagicMock()

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload") as MockDownload:
            mock_dl = MagicMock()
            mock_dl.next_chunk.side_effect = _http_error(403, "insufficientFilePermissions")
            MockDownload.return_value = mock_dl
            result = loader._download_file_content("f1", "text/plain")

        assert result is None
        loader._refresh_rejected_token.assert_not_called()

    @pytest.mark.unit
    def test_http_error_during_download_chunk_returns_none(self, loader, mock_service):
        from googleapiclient.errors import HttpError
        mock_request = MagicMock()
        mock_service.files.return_value.get_media.return_value = mock_request

        resp = MagicMock()
        resp.status = 500

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload") as MockDownload:
            mock_dl = MagicMock()
            mock_dl.next_chunk.side_effect = HttpError(resp, b"server error")
            MockDownload.return_value = mock_dl
            with patch("io.BytesIO") as MockBytesIO:
                MockBytesIO.return_value = MagicMock()
                result = loader._download_file_content("f1", "text/plain")
        assert result is None

    @pytest.mark.unit
    def test_general_error_during_download_chunk_returns_none(self, loader, mock_service):
        mock_request = MagicMock()
        mock_service.files.return_value.get_media.return_value = mock_request

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload") as MockDownload:
            mock_dl = MagicMock()
            mock_dl.next_chunk.side_effect = RuntimeError("chunk fail")
            MockDownload.return_value = mock_dl
            with patch("io.BytesIO") as MockBytesIO:
                MockBytesIO.return_value = MagicMock()
                result = loader._download_file_content("f1", "text/plain")
        assert result is None

    @pytest.mark.unit
    def test_http_500_returns_none(self, loader, mock_service):
        from googleapiclient.errors import HttpError
        resp = MagicMock()
        resp.status = 500
        mock_service.files.return_value.get_media.side_effect = HttpError(resp, b"error")
        result = loader._download_file_content("f1", "text/plain")
        assert result is None

    @pytest.mark.unit
    def test_general_exception_returns_none(self, loader, mock_service):
        mock_service.files.return_value.get_media.side_effect = RuntimeError("fail")
        result = loader._download_file_content("f1", "text/plain")
        assert result is None


FOLDER = "application/vnd.google-apps.folder"
SHORTCUT = "application/vnd.google-apps.shortcut"
GDOC = "application/vnd.google-apps.document"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _http_error(status, reason="forbidden"):
    body = json.dumps({"error": {"message": reason, "errors": [{"reason": reason}]}}).encode()
    return HttpError(httplib2.Response({"status": status}), body)


class _Request:
    def __init__(self, fn, calls):
        self._fn = fn
        self._calls = calls

    def execute(self, num_retries=0):
        self._calls.append(num_retries)
        return self._fn()


class FakeDrive:
    """A Drive ``files()`` resource over an in-memory tree.

    ``items`` maps id → metadata (with a ``parent``), ``contents`` maps id →
    bytes served by downloads, and ``errors`` maps id → the exception a
    download (or, for ``get_errors``, a metadata read) raises.
    """

    def __init__(self, items, contents=None, errors=None, get_errors=None):
        self.items = items
        self.contents = contents or {}
        self.errors = errors or {}
        self.get_errors = get_errors or {}
        self.retries = []
        self.list_calls = []
        self.media_calls = []
        self.service = MagicMock()
        self.service.files.return_value = self

    def _meta(self, item_id):
        meta = {k: v for k, v in self.items[item_id].items() if k != "parent"}
        return {"id": item_id, **meta}

    def get(self, fileId, fields, supportsAllDrives):
        def run():
            if fileId in self.get_errors:
                raise self.get_errors[fileId]
            if fileId not in self.items:
                raise _http_error(404, "notFound")
            return self._meta(fileId)
        return _Request(run, self.retries)

    def list(self, q, fields, pageToken, pageSize, supportsAllDrives, includeItemsFromAllDrives, **kwargs):
        parent = q.split("'")[1]
        self.list_calls.append({"parent": parent, **kwargs})
        children = [self._meta(i) for i, m in self.items.items() if m.get("parent") == parent]
        return _Request(lambda: {"files": children}, self.retries)

    def get_media(self, fileId, supportsAllDrives):
        self.media_calls.append(fileId)
        return ("media", fileId)

    def export_media(self, fileId, mimeType):
        self.media_calls.append(fileId)
        return ("export", fileId)


class FakeDownloader:
    drive = None

    def __init__(self, fh, request):
        self.fh = fh
        self.file_id = request[1]

    def next_chunk(self, num_retries=0):
        self.drive.retries.append(num_retries)
        self.fh.write(b"partial")
        if self.file_id in self.drive.errors:
            raise self.drive.errors[self.file_id]
        self.fh.seek(0)
        self.fh.truncate()
        self.fh.write(self.drive.contents.get(self.file_id, b"data"))
        return None, True


@pytest.fixture
def drive_loader():
    def build(items, **kwargs):
        drive = FakeDrive(items, **kwargs)
        FakeDownloader.drive = drive
        return _make_loader(drive.service), drive

    with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload", FakeDownloader):
        yield build


def _files(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


class TestDownloadToDirectory:

    @pytest.mark.unit
    def test_downloads_selected_files(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "f1": {"name": "a.pdf", "mimeType": "application/pdf"},
            "f2": {"name": "b.txt", "mimeType": "text/plain"},
        })
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["f1", "f2"]})
        assert result["files_downloaded"] == 2
        assert result["empty_result"] is False
        assert result["source_type"] == "google_drive"
        assert _files(tmp_path) == ["a.pdf", "b.txt"]

    @pytest.mark.unit
    def test_single_id_string(self, drive_loader, tmp_path):
        loader, _ = drive_loader({"f1": {"name": "a.pdf", "mimeType": "application/pdf"}})
        result = loader.download_to_directory(str(tmp_path), {"file_ids": "f1"})
        assert result["files_downloaded"] == 1

    @pytest.mark.unit
    def test_folder_walked_recursively_into_its_own_directory(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "Reports", "mimeType": FOLDER},
            "sub": {"name": "2026", "mimeType": FOLDER, "parent": "root"},
            "f1": {"name": "q1.pdf", "mimeType": "application/pdf", "parent": "root"},
            "f2": {"name": "q2.pdf", "mimeType": "application/pdf", "parent": "sub"},
        })
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 2
        assert _files(tmp_path) == ["Reports/2026/q2.pdf", "Reports/q1.pdf"]

    @pytest.mark.unit
    def test_non_recursive_skips_subfolders(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "Reports", "mimeType": FOLDER},
            "sub": {"name": "2026", "mimeType": FOLDER, "parent": "root"},
            "f1": {"name": "q1.pdf", "mimeType": "application/pdf", "parent": "root"},
            "f2": {"name": "q2.pdf", "mimeType": "application/pdf", "parent": "sub"},
        })
        loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"], "recursive": False})
        assert _files(tmp_path) == ["Reports/q1.pdf"]

    @pytest.mark.unit
    def test_google_docs_exported_with_extension(self, drive_loader, tmp_path):
        loader, _ = drive_loader({"d1": {"name": "Plan", "mimeType": GDOC}})
        loader.download_to_directory(str(tmp_path), {"file_ids": ["d1"]})
        assert _files(tmp_path) == ["Plan.docx"]

    @pytest.mark.unit
    def test_extension_added_when_name_has_none(self, drive_loader, tmp_path):
        loader, _ = drive_loader({"f1": {"name": "invoice", "mimeType": "application/pdf"}})
        loader.download_to_directory(str(tmp_path), {"file_ids": ["f1"]})
        assert _files(tmp_path) == ["invoice.pdf"]

    @pytest.mark.unit
    def test_file_urls_name_each_downloaded_file(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "Reports", "mimeType": FOLDER},
            "f1": {"name": "q1.pdf", "mimeType": "application/pdf", "parent": "root",
                   "webViewLink": "https://drive.google.com/file/d/f1/view"},
            "d1": {"name": "Plan", "mimeType": GDOC, "webViewLink": "https://docs.google.com/document/d/d1/edit"},
            "f2": {"name": "bad.pdf", "mimeType": "application/pdf",
                   "webViewLink": "https://drive.google.com/file/d/f2/view"},
            "f3": {"name": "nolink.pdf", "mimeType": "application/pdf"},
        }, errors={"f2": _http_error(500, "backendError")})
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"], "file_ids": ["d1", "f2", "f3"]})
        assert result["file_urls"] == {
            "Reports/q1.pdf": "https://drive.google.com/file/d/f1/view",
            "Plan.docx": "https://docs.google.com/document/d/d1/edit",
        }

    @pytest.mark.unit
    def test_item_fields_ask_for_the_web_link(self):
        from docsgpt.parser.connectors.google_drive.loader import _ITEM_FIELDS

        assert "webViewLink" in _ITEM_FIELDS.split(",")

    @pytest.mark.unit
    def test_unsupported_types_skipped(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "Mixed", "mimeType": FOLDER},
            "form": {"name": "Survey", "mimeType": "application/vnd.google-apps.form", "parent": "root"},
            "zip": {"name": "a.zip", "mimeType": "application/zip", "parent": "root"},
            "f1": {"name": "ok.txt", "mimeType": "text/plain", "parent": "root"},
        })
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 1
        assert result["files_skipped"] == 2
        assert result["files_failed"] == 0

    @pytest.mark.unit
    def test_no_ids_returns_error(self, drive_loader, tmp_path):
        loader, _ = drive_loader({})
        result = loader.download_to_directory(str(tmp_path), {})
        assert "error" in result
        assert result["empty_result"] is True

    @pytest.mark.unit
    def test_none_config_uses_empty(self, drive_loader, tmp_path):
        loader, _ = drive_loader({})
        result = loader.download_to_directory(str(tmp_path))
        assert "error" in result

    @pytest.mark.unit
    def test_every_call_retries(self, drive_loader, tmp_path):
        loader, drive = drive_loader({
            "root": {"name": "R", "mimeType": FOLDER},
            "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "root"},
        })
        loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert drive.retries
        assert set(drive.retries) == {5}


class TestDownloadFailureIsolation:

    @pytest.mark.unit
    def test_failed_file_does_not_stop_the_folder(self, drive_loader, tmp_path):
        loader, _ = drive_loader(
            {
                "root": {"name": "R", "mimeType": FOLDER},
                "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "root"},
                "big": {"name": "Huge", "mimeType": GDOC, "parent": "root"},
                "f2": {"name": "c.txt", "mimeType": "text/plain", "parent": "root"},
            },
            errors={"big": _http_error(403, "exportSizeLimitExceeded")},
        )
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 2
        assert _files(tmp_path) == ["R/a.txt", "R/c.txt"]

    @pytest.mark.unit
    def test_partial_file_removed(self, drive_loader, tmp_path):
        loader, _ = drive_loader(
            {"f1": {"name": "a.txt", "mimeType": "text/plain"}},
            errors={"f1": OSError("connection reset")},
        )
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["f1"]})
        assert result["files_downloaded"] == 0
        assert _files(tmp_path) == []

    @pytest.mark.unit
    def test_permanent_refusal_counts_as_skipped(self, drive_loader, tmp_path):
        loader, _ = drive_loader(
            {"big": {"name": "Huge", "mimeType": GDOC}, "f1": {"name": "a.txt", "mimeType": "text/plain"}},
            errors={"big": _http_error(403, "exportSizeLimitExceeded")},
        )
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["big", "f1"]})
        assert result["files_skipped"] == 1
        assert result["files_failed"] == 0
        assert result["sync_fingerprint"]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "status, reason",
        [(403, "cannotDownloadFile"), (403, "insufficientFilePermissions"), (404, "notFound")],
    )
    def test_access_refusal_is_a_transient_failure(self, drive_loader, tmp_path, status, reason):
        # Sharing settings can change without touching modifiedTime, so a file
        # refused for access is reported for a retry, not as the file's own fault.
        # The fingerprint still describes the whole selection: the sync keeps
        # it and retries only that file.
        loader, _ = drive_loader(
            {"f1": {"name": "a.pdf", "mimeType": "application/pdf"}, "f2": {"name": "b.txt", "mimeType": "text/plain"}},
            errors={"f1": _http_error(status, reason)},
        )
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["f1", "f2"]})
        assert result["files_downloaded"] == 1
        assert result["files_skipped"] == 1
        assert result["files_failed"] == 0
        assert result["sync_fingerprint"]
        assert result["failures"]["f1"]["kind"] == "transient"
        assert result["file_ids"] == {"b.txt": "f2"}

    @pytest.mark.unit
    def test_transient_failure_keeps_fingerprint(self, drive_loader, tmp_path):
        loader, _ = drive_loader(
            {"f1": {"name": "a.txt", "mimeType": "text/plain"}, "f2": {"name": "b.txt", "mimeType": "text/plain"}},
            errors={"f1": _http_error(403, "userRateLimitExceeded")},
        )
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["f1", "f2"]})
        assert result["files_downloaded"] == 1
        assert result["files_failed"] == 1
        assert result["sync_fingerprint"]
        assert result["failures"] == {"f1": {"kind": "transient", "error": result["failures"]["f1"]["error"]}}

    @pytest.mark.unit
    def test_content_refusal_is_a_permanent_failure(self, drive_loader, tmp_path):
        loader, _ = drive_loader(
            {"big": {"name": "Huge", "mimeType": GDOC}, "f1": {"name": "a.txt", "mimeType": "text/plain"}},
            errors={"big": _http_error(403, "exportSizeLimitExceeded")},
        )
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["big", "f1"]})
        assert result["failures"]["big"]["kind"] == "permanent"

    @pytest.mark.unit
    def test_unreadable_subfolder_does_not_stop_siblings(self, drive_loader, tmp_path):
        loader, drive = drive_loader({
            "root": {"name": "R", "mimeType": FOLDER},
            "bad": {"name": "Locked", "mimeType": FOLDER, "parent": "root"},
            "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "root"},
        })
        original_list = drive.list

        def list_or_fail(q, **kwargs):
            if "'bad'" in q:
                raise _http_error(500, "backendError")
            return original_list(q=q, **kwargs)

        drive.list = list_or_fail
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 1
        assert result["files_failed"] == 1
        assert result["sync_fingerprint"] is None

    @pytest.mark.unit
    def test_missing_selected_item_skipped(self, drive_loader, tmp_path):
        loader, _ = drive_loader({"f1": {"name": "a.txt", "mimeType": "text/plain"}})
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["gone", "f1"]})
        assert result["files_downloaded"] == 1
        assert result["files_skipped"] == 1


class TestFileNames:

    @pytest.mark.unit
    def test_duplicate_names_numbered(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "R", "mimeType": FOLDER},
            "f1": {"name": "report.pdf", "mimeType": "application/pdf", "parent": "root"},
            "f2": {"name": "report.pdf", "mimeType": "application/pdf", "parent": "root"},
            "f3": {"name": "Report.PDF", "mimeType": "application/pdf", "parent": "root"},
        }, contents={"f1": b"one", "f2": b"two", "f3": b"three"})
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 3
        assert _files(tmp_path) == ["R/Report_2.PDF", "R/report.pdf", "R/report_1.pdf"]
        contents = {(tmp_path / "R" / name).read_bytes() for name in ("report.pdf", "report_1.pdf", "Report_2.PDF")}
        assert contents == {b"one", b"two", b"three"}

    @pytest.mark.unit
    def test_export_name_collision_numbered(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "d1": {"name": "Plan", "mimeType": GDOC},
            "f1": {"name": "Plan.docx", "mimeType": DOCX},
        })
        loader.download_to_directory(str(tmp_path), {"file_ids": ["d1", "f1"]})
        assert _files(tmp_path) == ["Plan.docx", "Plan_1.docx"]

    @pytest.mark.unit
    def test_duplicate_folder_names_numbered(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "a": {"name": "Docs", "mimeType": FOLDER},
            "b": {"name": "Docs", "mimeType": FOLDER},
            "f1": {"name": "x.txt", "mimeType": "text/plain", "parent": "a"},
            "f2": {"name": "x.txt", "mimeType": "text/plain", "parent": "b"},
        })
        loader.download_to_directory(str(tmp_path), {"folder_ids": ["a", "b"]})
        assert _files(tmp_path) == ["Docs/x.txt", "Docs_1/x.txt"]

    @pytest.mark.unit
    def test_separators_and_dot_names_cannot_escape(self, drive_loader, tmp_path):
        target = tmp_path / "target"
        loader, _ = drive_loader({
            "root": {"name": "..", "mimeType": FOLDER},
            "f1": {"name": "../../escape.txt", "mimeType": "text/plain", "parent": "root"},
            "f2": {"name": "..\\win.txt", "mimeType": "text/plain", "parent": "root"},
            "f3": {"name": "a\x00b.txt", "mimeType": "text/plain", "parent": "root"},
        })
        result = loader.download_to_directory(str(target), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 3
        assert _files(tmp_path) == ["target/_/.._.._escape.txt", "target/_/.._win.txt", "target/_/ab.txt"]

    @pytest.mark.unit
    def test_long_name_truncated_keeping_extension(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "f1": {"name": "é" * 300 + ".pdf", "mimeType": "application/pdf"},
            "f2": {"name": "é" * 300 + ".pdf", "mimeType": "application/pdf"},
        })
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["f1", "f2"]})
        assert result["files_downloaded"] == 2
        names = _files(tmp_path)
        assert all(len(n.encode()) <= 255 and n.endswith(".pdf") for n in names)
        assert names[1].endswith("_1.pdf") or names[0].endswith("_1.pdf")

    @pytest.mark.unit
    def test_safe_join_refuses_escape(self, tmp_path):
        from docsgpt.parser.connectors.google_drive.loader import _safe_join

        with pytest.raises(ValueError):
            _safe_join(str(tmp_path), ("..", "x.txt"))
        with pytest.raises(ValueError):
            _safe_join(str(tmp_path), ())
        assert _safe_join(str(tmp_path), ("a", "b.txt")).endswith("a/b.txt")


class TestShortcuts:

    @pytest.mark.unit
    def test_file_shortcut_followed_under_its_own_name(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "R", "mimeType": FOLDER},
            "s1": {
                "name": "Linked spec", "mimeType": SHORTCUT, "parent": "root",
                "shortcutDetails": {"targetId": "real", "targetMimeType": GDOC},
            },
            "real": {"name": "Spec v3", "mimeType": GDOC, "parent": "elsewhere"},
        }, contents={"real": b"spec"})
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 1
        assert (tmp_path / "R" / "Linked spec.docx").read_bytes() == b"spec"

    @pytest.mark.unit
    def test_folder_shortcut_walked(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "R", "mimeType": FOLDER},
            "s1": {
                "name": "Team", "mimeType": SHORTCUT, "parent": "root",
                "shortcutDetails": {"targetId": "team", "targetMimeType": FOLDER},
            },
            "team": {"name": "Team folder", "mimeType": FOLDER, "parent": "elsewhere"},
            "f1": {"name": "notes.txt", "mimeType": "text/plain", "parent": "team"},
        })
        loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert _files(tmp_path) == ["R/Team/notes.txt"]

    @pytest.mark.unit
    def test_selected_shortcut_resolved(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "s1": {"name": "a.pdf", "mimeType": SHORTCUT, "shortcutDetails": {"targetId": "real"}},
            "real": {"name": "a.pdf", "mimeType": "application/pdf"},
        })
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["s1"]})
        assert result["files_downloaded"] == 1

    @pytest.mark.unit
    def test_shortcut_cycle_visited_once(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "R", "mimeType": FOLDER},
            "loop": {
                "name": "Back up", "mimeType": SHORTCUT, "parent": "root",
                "shortcutDetails": {"targetId": "root", "targetMimeType": FOLDER},
            },
            "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "root"},
        })
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 1
        assert _files(tmp_path) == ["R/a.txt"]

    @pytest.mark.unit
    def test_file_reached_twice_downloaded_once(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "R", "mimeType": FOLDER},
            "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "root"},
            "s1": {
                "name": "a link", "mimeType": SHORTCUT, "parent": "root",
                "shortcutDetails": {"targetId": "f1"},
            },
        })
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 1

    @pytest.mark.unit
    def test_broken_shortcut_skipped(self, drive_loader, tmp_path):
        loader, _ = drive_loader({
            "root": {"name": "R", "mimeType": FOLDER},
            "s1": {"name": "dead", "mimeType": SHORTCUT, "parent": "root", "shortcutDetails": {"targetId": "gone"}},
            "s2": {"name": "empty", "mimeType": SHORTCUT, "parent": "root", "shortcutDetails": {}},
            "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "root"},
        })
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 1
        assert result["files_skipped"] == 2
        assert result["files_failed"] == 0

    @pytest.mark.unit
    def test_shortcut_target_unreachable_for_now_counts_as_failure(self, drive_loader, tmp_path):
        loader, _ = drive_loader(
            {
                "s1": {"name": "x", "mimeType": SHORTCUT, "shortcutDetails": {"targetId": "real"}},
                "real": {"name": "a.pdf", "mimeType": "application/pdf"},
            },
            get_errors={"real": _http_error(503, "backendError")},
        )
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["s1"]})
        assert result["files_failed"] == 1


class TestSharedDrives:

    @pytest.mark.unit
    def test_shared_drive_folder_listed_within_its_drive(self, drive_loader, tmp_path):
        loader, drive = drive_loader({
            "sd": {"name": "Engineering", "mimeType": FOLDER, "driveId": "drive-1"},
            "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "sd", "driveId": "drive-1"},
        })
        loader.download_to_directory(str(tmp_path), {"folder_ids": ["sd"]})
        assert drive.list_calls == [{"parent": "sd", "corpora": "drive", "driveId": "drive-1"}]
        assert _files(tmp_path) == ["Engineering/a.txt"]

    @pytest.mark.unit
    def test_my_drive_folder_uses_default_corpus(self, drive_loader, tmp_path):
        loader, drive = drive_loader({"root": {"name": "R", "mimeType": FOLDER}})
        loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert drive.list_calls == [{"parent": "root"}]


class TestSyncFingerprint:

    TREE = {
        "root": {"name": "R", "mimeType": FOLDER},
        "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "root", "modifiedTime": "2026-10-01T00:00:00Z"},
        "f2": {"name": "b.txt", "mimeType": "text/plain", "parent": "root", "modifiedTime": "2026-10-01T00:00:00Z"},
    }
    CONFIG = {"folder_ids": ["root"], "recursive": True}

    def _fingerprint(self, drive_loader, items, **kwargs):
        loader, drive = drive_loader(items, **kwargs)
        return loader.sync_fingerprint(self.CONFIG), drive

    @pytest.mark.unit
    def test_matches_download_and_downloads_nothing(self, drive_loader, tmp_path):
        loader, drive = drive_loader(copy.deepcopy(self.TREE))
        fingerprint = loader.sync_fingerprint(self.CONFIG)
        assert drive.retries and all(r == 5 for r in drive.retries)
        assert _files(tmp_path) == []
        result = loader.download_to_directory(str(tmp_path), self.CONFIG)
        assert result["sync_fingerprint"] == fingerprint

    @pytest.mark.unit
    def test_stable_when_nothing_changed(self, drive_loader):
        first, _ = self._fingerprint(drive_loader, copy.deepcopy(self.TREE))
        second, _ = self._fingerprint(drive_loader, copy.deepcopy(self.TREE))
        assert first == second

    @pytest.mark.unit
    @pytest.mark.parametrize("change", ["modified", "added", "removed", "renamed"])
    def test_changes_with_the_selection(self, drive_loader, change):
        before, _ = self._fingerprint(drive_loader, copy.deepcopy(self.TREE))
        tree = copy.deepcopy(self.TREE)
        if change == "modified":
            tree["f1"]["modifiedTime"] = "2026-10-02T00:00:00Z"
        elif change == "added":
            tree["f3"] = {"name": "c.txt", "mimeType": "text/plain", "parent": "root"}
        elif change == "removed":
            del tree["f2"]
        else:
            tree["f2"]["name"] = "renamed.txt"
        after, _ = self._fingerprint(drive_loader, tree)
        assert before != after

    @pytest.mark.unit
    @pytest.mark.parametrize("target", ["sub", "s1"])
    def test_access_granted_later_changes_it(self, drive_loader, target):
        # A folder or shortcut target refused for access is left out of the
        # walk, not failed. The preflight walks again on every sync, so once
        # access is granted its files join the fingerprint and the sync runs.
        tree = copy.deepcopy(self.TREE)
        tree["sub"] = {"name": "Locked", "mimeType": FOLDER, "parent": "root"}
        tree["s1"] = {"name": "link", "mimeType": SHORTCUT, "parent": "root", "shortcutDetails": {"targetId": "t1"}}
        tree["t1"] = {"name": "t.txt", "mimeType": "text/plain", "parent": "elsewhere"}
        tree["f3"] = {"name": "c.txt", "mimeType": "text/plain", "parent": "sub"}
        loader, drive = drive_loader(copy.deepcopy(tree))
        if target == "sub":
            original_list = drive.list

            def list_or_refuse(q, **kwargs):
                if "'sub'" in q:
                    raise _http_error(403, "insufficientFilePermissions")
                return original_list(q=q, **kwargs)

            drive.list = list_or_refuse
        else:
            drive.get_errors = {"t1": _http_error(404, "notFound")}
        refused = loader.sync_fingerprint(self.CONFIG)

        granted, _ = self._fingerprint(drive_loader, copy.deepcopy(tree))

        assert refused is not None
        assert refused != granted

    @pytest.mark.unit
    def test_none_when_part_of_the_selection_unreadable(self, drive_loader):
        fingerprint, _ = self._fingerprint(
            drive_loader, copy.deepcopy(self.TREE), get_errors={"root": _http_error(500, "backendError")}
        )
        assert fingerprint is None

    @pytest.mark.unit
    def test_base_loader_has_no_fingerprint(self):
        from docsgpt.parser.connectors.base import BaseConnectorLoader

        assert BaseConnectorLoader.sync_fingerprint(MagicMock(), {}) is None


class TestPermanentErrors:

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "error, permanent",
        [
            (_http_error(403, "exportSizeLimitExceeded"), True),
            (_http_error(403, "fileNotDownloadable"), True),
            (_http_error(404, "notFound"), True),
            (_http_error(403, "userRateLimitExceeded"), False),
            (_http_error(403, "rateLimitExceeded"), False),
            (_http_error(429, "rateLimitExceeded"), False),
            (_http_error(401, "authError"), False),
            (_http_error(503, "backendError"), False),
            (OSError("reset"), False),
        ],
    )
    def test_classification(self, error, permanent):
        from docsgpt.parser.connectors.google_drive.loader import _is_permanent_error

        assert _is_permanent_error(error) is permanent


class TestEnsureService:

    @pytest.mark.unit
    def test_builds_service_when_none(self, loader):
        loader.service = None
        mock_svc = MagicMock()
        loader.auth.build_drive_service.return_value = mock_svc
        loader._ensure_service()
        assert loader.service == mock_svc

    @pytest.mark.unit
    def test_noop_when_service_exists(self, loader, mock_service):
        loader._ensure_service()
        assert loader.service == mock_service

    @pytest.mark.unit
    def test_build_failure_raises(self, loader):
        loader.service = None
        loader.auth.build_drive_service.side_effect = Exception("fail")
        with pytest.raises(ValueError, match="Cannot access Google Drive"):
            loader._ensure_service()


SHORTCUT = "application/vnd.google-apps.shortcut"


@pytest.fixture
def scoped_loader():
    """A loader whose sign-in sees ``user_items`` and whose service account sees ``sa_items``.

    ``whole_drive`` says whether the sign-in reads the whole Drive; ``sa_items``
    of None means no service account is configured.
    """
    def build(user_items, sa_items=None, whole_drive=False):
        user = FakeDrive(user_items)
        sa = FakeDrive(sa_items) if sa_items is not None else None
        FakeDownloader.drive = user
        loader = _make_loader(user.service)
        loader.auth.reads_whole_drive.return_value = whole_drive
        loader.auth.build_service_account_service.return_value = sa.service if sa else None
        loader.auth.service_account_email.return_value = "reader@project.iam.gserviceaccount.com" if sa else None
        return loader, user, sa

    with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload", FakeDownloader):
        yield build


REPORTS = {
    "root": {"name": "Reports", "mimeType": FOLDER},
    "sub": {"name": "2026", "mimeType": FOLDER, "parent": "root"},
    "f1": {"name": "q1.pdf", "mimeType": "application/pdf", "parent": "root"},
    "f2": {"name": "q2.pdf", "mimeType": "application/pdf", "parent": "sub"},
}


class TestFolderAccess:

    @pytest.mark.unit
    def test_per_file_sign_in_reads_a_picked_folder_through_the_service_account(self, scoped_loader, tmp_path):
        loader, user, sa = scoped_loader({"root": REPORTS["root"]}, REPORTS)
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 2
        assert _files(tmp_path) == ["Reports/2026/q2.pdf", "Reports/q1.pdf"]
        assert user.list_calls == []
        assert [c["parent"] for c in sa.list_calls] == ["root", "sub"]
        assert sorted(sa.media_calls) == ["f1", "f2"]

    @pytest.mark.unit
    def test_picked_files_are_read_with_the_users_own_sign_in(self, scoped_loader, tmp_path):
        loader, user, sa = scoped_loader(
            {"f1": {"name": "a.pdf", "mimeType": "application/pdf"}}, {},
        )
        result = loader.download_to_directory(str(tmp_path), {"file_ids": ["f1"]})
        assert result["files_downloaded"] == 1
        assert user.media_calls == ["f1"]
        assert sa.media_calls == []

    @pytest.mark.unit
    def test_whole_drive_sign_in_reads_folders_itself(self, scoped_loader, tmp_path):
        loader, user, sa = scoped_loader(REPORTS, REPORTS, whole_drive=True)
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 2
        assert sa.list_calls == [] and sa.media_calls == []
        loader.auth.build_service_account_service.assert_not_called()

    @pytest.mark.unit
    def test_folder_the_user_did_not_pick_is_never_read(self, scoped_loader, tmp_path):
        # The service account can see the folder, but the user's sign-in
        # cannot: it was not picked, so nothing in it is read.
        loader, _, sa = scoped_loader({}, REPORTS)
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert result["files_downloaded"] == 0
        assert sa.list_calls == []

    @pytest.mark.unit
    def test_folder_not_shared_with_the_service_account_is_skipped(self, scoped_loader, tmp_path):
        loader, _, sa = scoped_loader(
            {"root": REPORTS["root"], "f9": {"name": "solo.pdf", "mimeType": "application/pdf"}}, {},
        )
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"], "file_ids": ["f9"]})
        assert result["files_downloaded"] == 1
        assert result["files_skipped"] == 1
        assert sa.list_calls == []
        assert _files(tmp_path) == ["solo.pdf"]

    @pytest.mark.unit
    def test_without_a_service_account_folders_are_skipped_and_files_kept(self, scoped_loader, tmp_path):
        loader, _, _ = scoped_loader(
            {"root": REPORTS["root"], "f9": {"name": "solo.pdf", "mimeType": "application/pdf"}}, None,
        )
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"], "file_ids": ["f9"]})
        assert result["files_downloaded"] == 1
        assert result["files_skipped"] == 1
        assert result["sync_fingerprint"] is not None

    @pytest.mark.unit
    def test_limited_access_items_inside_a_shared_folder_are_skipped(self, scoped_loader, tmp_path):
        items = {
            **REPORTS,
            "locked": {"name": "Board", "mimeType": FOLDER, "parent": "root", "inheritedPermissionsDisabled": True},
            "f3": {"name": "minutes.pdf", "mimeType": "application/pdf", "parent": "locked"},
        }
        loader, _, sa = scoped_loader({"root": REPORTS["root"]}, items)
        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert _files(tmp_path) == ["Reports/2026/q2.pdf", "Reports/q1.pdf"]
        assert "locked" not in [c["parent"] for c in sa.list_calls]
        assert result["files_skipped"] == 1

    @pytest.mark.unit
    def test_shortcut_in_a_shared_folder_needs_the_users_own_access(self, scoped_loader, tmp_path):
        items = {
            **REPORTS,
            "link": {
                "name": "elsewhere", "mimeType": SHORTCUT, "parent": "root",
                "shortcutDetails": {"targetId": "secret", "targetMimeType": "application/pdf"},
            },
            "secret": {"name": "secret.pdf", "mimeType": "application/pdf"},
        }
        loader, _, sa = scoped_loader({"root": REPORTS["root"]}, items)
        loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})
        assert "secret" not in sa.media_calls
        assert _files(tmp_path) == ["Reports/2026/q2.pdf", "Reports/q1.pdf"]

    @pytest.mark.unit
    def test_sync_fingerprint_walks_folders_through_the_service_account(self, scoped_loader):
        loader, user, sa = scoped_loader({"root": REPORTS["root"]}, REPORTS)
        assert loader.sync_fingerprint({"folder_ids": ["root"]}) is not None
        assert [c["parent"] for c in sa.list_calls] == ["root", "sub"]
        assert user.list_calls == []

    @pytest.mark.unit
    def test_item_fields_ask_whether_access_is_inherited(self):
        from docsgpt.parser.connectors.google_drive.loader import _ITEM_FIELDS
        assert "inheritedPermissionsDisabled" in _ITEM_FIELDS.split(",")


class TestListSelection:

    TREE = {
        "root": {"name": "R", "mimeType": FOLDER},
        "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "root", "modifiedTime": "2026-10-01T00:00:00Z",
               "webViewLink": "https://drive/f1"},
        "f2": {"name": "b.txt", "mimeType": "text/plain", "parent": "root", "modifiedTime": "2026-10-02T00:00:00Z"},
    }
    CONFIG = {"folder_ids": ["root"], "recursive": True}

    @pytest.mark.unit
    def test_lists_paths_ids_and_versions_without_downloading(self, drive_loader, tmp_path):
        loader, drive = drive_loader(copy.deepcopy(self.TREE))
        listing = loader.list_selection(self.CONFIG)
        assert drive.media_calls == []
        assert listing.complete
        assert sorted((e.id, e.path, e.version, e.url) for e in listing.entries) == [
            ("f1", os.path.join("R", "a.txt"), "2026-10-01T00:00:00Z", "https://drive/f1"),
            ("f2", os.path.join("R", "b.txt"), "2026-10-02T00:00:00Z", None),
        ]
        assert _files(tmp_path) == []

    @pytest.mark.unit
    def test_paths_match_the_full_download(self, drive_loader, tmp_path):
        loader, _ = drive_loader(copy.deepcopy(self.TREE))
        listing = loader.list_selection(self.CONFIG)
        result = loader.download_to_directory(str(tmp_path), self.CONFIG)
        assert sorted(result["file_ids"]) == sorted(e.path for e in listing.entries)
        assert result["sync_fingerprint"] == loader.sync_fingerprint(self.CONFIG)

    @pytest.mark.unit
    def test_one_walk_serves_the_listing_fingerprint_and_download(self, drive_loader, tmp_path):
        loader, drive = drive_loader(copy.deepcopy(self.TREE))
        loader.list_selection(self.CONFIG)
        calls = len(drive.list_calls)
        loader.sync_fingerprint(self.CONFIG)
        loader.download_to_directory(str(tmp_path), self.CONFIG)
        assert len(drive.list_calls) == calls

    @pytest.mark.unit
    def test_incomplete_when_a_folder_cannot_be_read(self, drive_loader):
        loader, drive = drive_loader(copy.deepcopy(self.TREE), get_errors={"root": _http_error(500, "backendError")})
        listing = loader.list_selection(self.CONFIG)
        assert not listing.complete

    @pytest.mark.unit
    def test_download_files_fetches_only_the_given_ids(self, drive_loader, tmp_path):
        loader, drive = drive_loader(copy.deepcopy(self.TREE))
        loader.list_selection(self.CONFIG)
        assert drive.media_calls == []
        result = loader.download_files(str(tmp_path), ["f2"])
        assert drive.media_calls == ["f2"]
        assert _files(tmp_path) == ["R/b.txt"]
        assert result["files_downloaded"] == 1
        assert result["file_ids"] == {os.path.join("R", "b.txt"): "f2"}
        assert result["failures"] == {}

    @pytest.mark.unit
    def test_download_files_reports_failures_by_kind(self, drive_loader, tmp_path):
        tree = copy.deepcopy(self.TREE)
        tree["big"] = {"name": "Huge", "mimeType": GDOC, "parent": "root"}
        loader, _ = drive_loader(
            tree, errors={"f1": _http_error(429, "rateLimitExceeded"), "big": _http_error(403, "exportSizeLimitExceeded")},
        )
        loader.list_selection(self.CONFIG)
        result = loader.download_files(str(tmp_path), ["f1", "big", "unknown"])
        assert result["files_downloaded"] == 0
        assert {k: v["kind"] for k, v in result["failures"].items()} == {
            "f1": "transient", "big": "permanent", "unknown": "transient",
        }


# ---------------------------------------------------------------------------
# Acceptance: expired-token recovery, persistent 403, mixed selections and
# shared folders. These pin the unified refresh + single-retry behaviour the
# connector sync relies on: no file is silently lost and none is indexed twice.
# ---------------------------------------------------------------------------


class _AuthFlakeDrive(FakeDrive):
    """A :class:`FakeDrive` whose first matching user-client call raises 401 once.

    The 401 is raised while building the request (before ``execute``), so the
    loader's auth-retry wrapper refreshes and rebuilds the call; the replay
    then sees the healthy in-memory tree.
    """

    def __init__(self, items, *, flake=None, **kwargs):
        super().__init__(items, **kwargs)
        self._flake = flake  # ("get", file_id) or ("list", parent_id)
        self._flake_fired = False

    def _maybe_flake(self, kind, key):
        if self._flake is not None and not self._flake_fired and self._flake == (kind, key):
            self._flake_fired = True
            raise _http_error(401, "authError")

    def get(self, fileId, fields, supportsAllDrives):
        self._maybe_flake("get", fileId)
        return super().get(fileId, fields, supportsAllDrives)

    def list(self, q, fields, pageToken, pageSize, supportsAllDrives, includeItemsFromAllDrives, **kwargs):
        parent = q.split("'")[1]
        self._maybe_flake("list", parent)
        return super().list(q, fields, pageToken, pageSize, supportsAllDrives,
                            includeItemsFromAllDrives, **kwargs)


@pytest.fixture
def flake_drive_loader():
    """A ``drive_loader``-style builder with the connection refresh mocked."""
    def build(items, *, flake=None, refresh_return=None, **kwargs):
        drive = _AuthFlakeDrive(items, flake=flake, **kwargs)
        FakeDownloader.drive = drive
        loader = _make_loader(drive.service)
        loader._refresh_rejected_token = MagicMock(
            return_value=refresh_return or {"access_token": "new-at", "refresh_token": "rt"}
        )
        return loader, drive

    with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload", FakeDownloader):
        yield build


class TestTokenRefreshAcceptance:
    """The four simulations from the bug report, end to end through the loader."""

    @pytest.mark.unit
    def test_401_then_200_by_file_id_returns_the_document_once(self, loader, mock_service):
        """The exact reported path: file-id ingestion with a just-expired token.

        The metadata call answers 401, the loader refreshes once and retries the
        original call; the content download then succeeds. Exactly one Document
        comes back — the refresh must not double-ingest.
        """
        resp = MagicMock()
        resp.status = 401
        metadata = {"id": "f1", "name": "report.txt", "mimeType": "text/plain"}
        get_execute = mock_service.files.return_value.get.return_value.execute
        get_execute.side_effect = [HttpError(resp, b"Invalid Credentials"), metadata]
        mock_service.files.return_value.get_media.return_value = MagicMock()
        loader._refresh_rejected_token = MagicMock(
            return_value={"access_token": "new-at", "refresh_token": "rt"}
        )

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload") as MockDownload:
            mock_dl = MagicMock()
            mock_dl.next_chunk.return_value = (None, True)
            MockDownload.return_value = mock_dl
            with patch("io.BytesIO") as MockBytesIO:
                mock_bio = MagicMock()
                mock_bio.getvalue.return_value = b"report body"
                MockBytesIO.return_value = mock_bio
                documents = loader.load_data({"file_ids": ["f1"]})

        assert len(documents) == 1
        assert documents[0].doc_id == "f1"
        assert documents[0].text == "report body"
        loader._refresh_rejected_token.assert_called_once_with("at")
        assert get_execute.call_count == 2
        # The download ran once with the renewed sign-in (no 401 on it).
        assert mock_dl.next_chunk.call_count == 1

    @pytest.mark.unit
    def test_persistent_403_is_an_explicit_failure_and_never_refreshes(
        self, flake_drive_loader, tmp_path, caplog,
    ):
        """A file Google keeps refusing with 403 is reported per file; the others land."""
        import logging

        loader, drive = flake_drive_loader(
            {
                "ok": {"name": "ok.txt", "mimeType": "text/plain"},
                "locked": {"name": "locked.pdf", "mimeType": "application/pdf"},
            },
            contents={"ok": b"fine"},
            errors={"locked": _http_error(403, "insufficientFilePermissions")},
        )
        with caplog.at_level(logging.DEBUG):
            result = loader.download_to_directory(
                str(tmp_path), {"file_ids": ["ok", "locked"]}
            )

        assert result["files_downloaded"] == 1
        assert _files(tmp_path) == ["ok.txt"]
        assert set(result["failures"]) == {"locked"}
        assert result["failures"]["locked"]["kind"] == "transient"
        assert "403" in result["failures"]["locked"]["error"]
        # Permission refusals must not spend a token refresh.
        loader._refresh_rejected_token.assert_not_called()
        assert drive.media_calls == ["ok", "locked"]
        # The refusal is logged with its status code and reason, not the body/token.
        assert "403" in caplog.text
        assert "insufficientFilePermissions" in caplog.text

    @pytest.mark.unit
    def test_mixed_multi_file_recovers_one_refuses_one_and_loses_nothing(
        self, flake_drive_loader, tmp_path,
    ):
        """One 401-recovered file, two healthy files, a download-403 and a metadata-403."""
        items = {
            "f-rec": {"name": "recover.txt", "mimeType": "text/plain"},
            "f-ok1": {"name": "ok1.pdf", "mimeType": "application/pdf"},
            "f-ok2": {"name": "ok2.txt", "mimeType": "text/plain"},
            "f-locked-dl": {"name": "locked.pdf", "mimeType": "application/pdf"},
            "f-locked-meta": {"name": "meta-locked.txt", "mimeType": "text/plain"},
        }
        contents = {"f-rec": b"recovered", "f-ok1": b"one", "f-ok2": b"two"}
        loader, drive = flake_drive_loader(
            items,
            flake=("get", "f-rec"),
            contents=contents,
            errors={"f-locked-dl": _http_error(403, "insufficientFilePermissions")},
            get_errors={"f-locked-meta": _http_error(403, "forbidden")},
        )
        config = {"file_ids": ["f-rec", "f-ok1", "f-ok2", "f-locked-dl", "f-locked-meta"]}

        result = loader.download_to_directory(str(tmp_path), config)

        assert result["files_downloaded"] == 3
        assert _files(tmp_path) == ["ok1.pdf", "ok2.txt", "recover.txt"]
        assert {(tmp_path / name).read_bytes() for name in _files(tmp_path)} == {
            b"one", b"two", b"recovered",
        }
        # Only the download refusal gets a structured failure entry; the
        # metadata refusal is counted as a skipped (permanently unreadable) item.
        assert set(result["failures"]) == {"f-locked-dl"}
        assert result["failures"]["f-locked-dl"]["kind"] == "transient"
        assert result["files_skipped"] == 2
        assert result["files_failed"] == 0
        # Exactly one refresh, for the one 401; 403s do not refresh.
        loader._refresh_rejected_token.assert_called_once_with("at")
        # Every file's media was requested at most once; the refused one too.
        assert sorted(drive.media_calls) == ["f-locked-dl", "f-ok1", "f-ok2", "f-rec"]
        assert {fid: drive.media_calls.count(fid) for fid in drive.media_calls} == {
            "f-locked-dl": 1, "f-ok1": 1, "f-ok2": 1, "f-rec": 1,
        }
        # Three distinct paths -> three distinct ids: no duplicate indexing.
        assert sorted(result["file_ids"].values()) == ["f-ok1", "f-ok2", "f-rec"]
        assert len(set(result["file_ids"].values())) == 3

    @pytest.mark.unit
    def test_incremental_list_and_download_mixed_selection_has_no_duplicates(
        self, flake_drive_loader, tmp_path,
    ):
        """The sync path: list_selection (401 on the first listing) then download_files."""
        tree = {
            "root": {"name": "R", "mimeType": FOLDER},
            "f1": {"name": "a.txt", "mimeType": "text/plain", "parent": "root",
                   "modifiedTime": "2026-10-01T00:00:00Z"},
            "f2": {"name": "b.txt", "mimeType": "text/plain", "parent": "root",
                   "modifiedTime": "2026-10-02T00:00:00Z"},
            "f3": {"name": "c.txt", "mimeType": "text/plain", "parent": "root"},
        }
        loader, drive = flake_drive_loader(
            tree, flake=("list", "root"), contents={"f1": b"a", "f2": b"b", "f3": b"c"}
        )
        config = {"folder_ids": ["root"], "recursive": True}

        listing = loader.list_selection(config)
        assert listing.complete
        assert sorted(e.id for e in listing.entries) == ["f1", "f2", "f3"]
        assert len({e.path for e in listing.entries}) == 3

        result = loader.download_files(str(tmp_path), ["f1", "f2", "f3"])
        assert result["files_downloaded"] == 3
        assert _files(tmp_path) == [os.path.join("R", "a.txt"),
                                    os.path.join("R", "b.txt"),
                                    os.path.join("R", "c.txt")]
        assert sorted(drive.media_calls) == ["f1", "f2", "f3"]
        loader._refresh_rejected_token.assert_called_once_with("at")

    @pytest.mark.unit
    def test_shared_folder_401_recovers_and_every_file_lands_once(
        self, flake_drive_loader, tmp_path,
    ):
        """A shared/recursive folder whose first listing is 401: refresh, retry, walk all."""
        tree = {
            "root": {"name": "Reports", "mimeType": FOLDER},
            "sub": {"name": "2026", "mimeType": FOLDER, "parent": "root"},
            "f1": {"name": "q1.pdf", "mimeType": "application/pdf", "parent": "root"},
            "f2": {"name": "q2.txt", "mimeType": "text/plain", "parent": "sub"},
        }
        loader, drive = flake_drive_loader(
            tree, flake=("list", "root"), contents={"f1": b"pdf", "f2": b"txt"}
        )

        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})

        assert result["files_downloaded"] == 2
        assert _files(tmp_path) == ["Reports/2026/q2.txt", "Reports/q1.pdf"]
        assert sorted(drive.media_calls) == ["f1", "f2"]
        assert drive.media_calls.count("f1") == 1 and drive.media_calls.count("f2") == 1
        # The failed root listing is retried once; the subfolder listing follows.
        assert [c["parent"] for c in drive.list_calls] == ["root", "sub"]
        loader._refresh_rejected_token.assert_called_once_with("at")

    @pytest.mark.unit
    def test_shared_folder_read_through_service_account_keeps_working_when_user_token_401s(
        self, scoped_loader, tmp_path,
    ):
        """drive.file sign-in: the picked folder is read by the service account.

        The user's own sign-in still answers the picked folder metadata with 401
        and is refreshed once; the service-account listing/downloads are not
        routed through the user refresh and every shared file lands once.
        """
        loader, user, sa = scoped_loader({"root": REPORTS["root"]}, REPORTS)
        loader._refresh_rejected_token = MagicMock(
            return_value={"access_token": "new-at", "refresh_token": "rt"}
        )
        original_get = user.get
        state = {"fired": False}

        def flaky_get(fileId, fields, supportsAllDrives):
            if fileId == "root" and not state["fired"]:
                state["fired"] = True
                raise _http_error(401, "authError")
            return original_get(fileId=fileId, fields=fields, supportsAllDrives=supportsAllDrives)

        user.get = flaky_get

        result = loader.download_to_directory(str(tmp_path), {"folder_ids": ["root"]})

        assert result["files_downloaded"] == 2
        assert _files(tmp_path) == ["Reports/2026/q2.pdf", "Reports/q1.pdf"]
        assert [c["parent"] for c in sa.list_calls] == ["root", "sub"]
        assert sorted(sa.media_calls) == ["f1", "f2"]
        assert user.media_calls == []
        loader._refresh_rejected_token.assert_called_once_with("at")


class TestAuthFailureOutcomes:
    """The three terminal auth outcomes the report asks to be explicit."""

    @pytest.mark.unit
    def test_no_refresh_token_surfaces_connector_auth_error(self, loader, mock_service):
        from docsgpt.connectors.service import ConnectionUnavailable
        from docsgpt.parser.connectors.base import ConnectorAuthError

        resp = MagicMock()
        resp.status = 401
        mock_service.files.return_value.get.return_value.execute.side_effect = HttpError(resp, b"unauth")
        loader._refresh_rejected_token = MagicMock(
            side_effect=ConnectionUnavailable(
                "The sign-in expired and cannot be renewed. Reconnect to continue.",
                connection_id="conn-1",
            )
        )

        with pytest.raises(ConnectorAuthError, match="reconnect"):
            loader._run_drive_call(
                lambda: mock_service.files().get(fileId="f1").execute(), what="test call",
            )

    @pytest.mark.unit
    def test_refresh_again_failing_surfaces_connector_auth_error(self, loader, mock_service):
        from docsgpt.connectors.service import ConnectionUnavailable
        from docsgpt.parser.connectors.base import ConnectorAuthError

        resp = MagicMock()
        resp.status = 401
        mock_service.files.return_value.get.return_value.execute.side_effect = HttpError(resp, b"unauth")
        loader._refresh_rejected_token = MagicMock(
            side_effect=ConnectionUnavailable("The provider rejected the stored sign-in: RefreshError")
        )

        with pytest.raises(ConnectorAuthError):
            loader._run_drive_call(
                lambda: mock_service.files().get(fileId="f1").execute(), what="test call",
            )

    @pytest.mark.unit
    def test_retry_still_401_surfaces_connector_auth_error_with_one_retry(self, loader, mock_service):
        from docsgpt.parser.connectors.base import ConnectorAuthError

        resp = MagicMock()
        resp.status = 401
        execute = mock_service.files.return_value.get.return_value.execute
        execute.side_effect = HttpError(resp, b"still bad")
        loader._refresh_rejected_token = MagicMock(
            return_value={"access_token": "new-at", "refresh_token": "rt"}
        )

        with pytest.raises(ConnectorAuthError):
            loader._run_drive_call(
                lambda: execute(), what="test call",
            )
        assert execute.call_count == 2
        loader._refresh_rejected_token.assert_called_once()

    @pytest.mark.unit
    def test_403_passes_through_untouched(self, loader, mock_service):
        """Only 401 is a refreshable auth error; 403 reaches the caller as HttpError."""
        error = _http_error(403, "insufficientPermissions")
        mock_service.files.return_value.get.return_value.execute.side_effect = error
        loader._refresh_rejected_token = MagicMock()

        with pytest.raises(HttpError) as excinfo:
            loader._run_drive_call(lambda: mock_service.files().get(fileId="f1").execute(), what="x")
        assert excinfo.value.resp.status == 403
        loader._refresh_rejected_token.assert_not_called()


class TestNoCredentialLogging:
    """Tokens and secrets must never reach the logs while refreshing or failing."""

    SECRET_AT = "AT-SECRET-0123456789ABCDEF"
    SECRET_RT = "RT-SECRET-ABCDEF0123456789"
    SECRET_NEW_AT = "AT-NEW-SECRET-FEDCBA9876543210"

    def _build_secret_loader(self, drive):
        with patch("docsgpt.parser.connectors.google_drive.loader.GoogleDriveAuth") as MockAuth:
            mock_auth = MagicMock()
            token_info = {"access_token": self.SECRET_AT, "refresh_token": self.SECRET_RT}
            mock_creds = MagicMock()
            mock_creds.token = self.SECRET_AT
            mock_creds.expired = False
            mock_creds.refresh_token = self.SECRET_RT
            mock_auth.create_credentials_from_token_info.return_value = mock_creds
            mock_auth.build_drive_service.return_value = drive.service
            MockAuth.return_value = mock_auth

            from docsgpt.parser.connectors.google_drive.loader import GoogleDriveLoader
            with patch_tokens(token_info):
                loader = GoogleDriveLoader("session_tok")
        return loader

    @pytest.mark.unit
    def test_recovery_and_refusal_logs_contain_no_credentials(self, caplog, tmp_path):
        import logging

        drive = _AuthFlakeDrive(
            {
                "f-rec": {"name": "r.txt", "mimeType": "text/plain"},
                "f-locked": {"name": "l.pdf", "mimeType": "application/pdf"},
            },
            flake=("get", "f-rec"),
            contents={"f-rec": b"ok"},
            errors={"f-locked": _http_error(403, "forbidden")},
        )
        FakeDownloader.drive = drive
        loader = self._build_secret_loader(drive)
        loader._refresh_rejected_token = MagicMock(
            return_value={"access_token": self.SECRET_NEW_AT, "refresh_token": self.SECRET_RT}
        )

        with patch("docsgpt.parser.connectors.google_drive.loader.MediaIoBaseDownload", FakeDownloader):
            with caplog.at_level(logging.DEBUG):
                result = loader.download_to_directory(
                    str(tmp_path), {"file_ids": ["f-rec", "f-locked"]}
                )

        assert result["files_downloaded"] == 1
        blob = caplog.text
        for secret in (self.SECRET_AT, self.SECRET_RT, self.SECRET_NEW_AT):
            assert secret not in blob, f"credential {secret!r} leaked into logs"

    @pytest.mark.unit
    def test_terminal_auth_error_message_and_logs_have_no_credentials(self, loader, mock_service, caplog):
        import logging
        from docsgpt.connectors.service import ConnectionUnavailable
        from docsgpt.parser.connectors.base import ConnectorAuthError

        secret = "RT-SUPER-SECRET-TOKEN-VALUE"
        resp = MagicMock()
        resp.status = 401
        mock_service.files.return_value.get.return_value.execute.side_effect = HttpError(resp, b"unauth")
        loader.credentials.token = self.SECRET_AT
        loader._refresh_rejected_token = MagicMock(
            side_effect=ConnectionUnavailable(f"refresh rejected using {secret}")
        )

        with caplog.at_level(logging.DEBUG):
            with pytest.raises(ConnectorAuthError) as excinfo:
                loader._load_file_by_id("f1")

        assert secret not in str(excinfo.value)
        assert secret not in caplog.text
        assert "AT-SECRET" not in caplog.text
