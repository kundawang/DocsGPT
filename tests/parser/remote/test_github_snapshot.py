"""A repository ingest reads one commit, even when the default branch moves mid-ingest.

GitHub resolves a branch name at the moment each request arrives, so a push
that lands between the tree listing and the per-file reads used to mix two
commits in one index (and cite a branch that no longer matched the text).
``load_data`` now resolves the default branch to a full commit SHA once and
every request — tarball, tree, ``/contents/`` walk and per-file read — carries
that SHA.

The fake API below resolves branch names through a movable head, so it can
advance the default branch at the exact point a real push would.
"""

import base64
import io
import tarfile
from unittest.mock import MagicMock, patch

import pytest

from docsgpt.parser.remote.github_loader import GitHubLoader, GitHubRateLimited

OLD_SHA = "a" * 40
NEW_SHA = "b" * 40
REPO = "owner/repo"

OLD_FILES = {
    "README.md": "# old readme",
    "docs/guide.md": "old guide",
    "src/old.py": "print('old')",
}
NEW_FILES = {
    "README.md": "# new readme",
    "src/new.py": "print('new')",
}


def _response(payload, status=200, headers=None):
    response = MagicMock(status_code=status, headers=headers or {})
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def _archive_response(body, status=200):
    response = MagicMock(status_code=status, headers={})
    response.raw = io.BytesIO(body)
    response.json.return_value = {}
    return response


def _tarball(sha, files):
    """A gzipped tarball shaped like GitHub's: paths under one ``owner-repo-sha/`` folder."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path, text in files.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(f"owner-repo-{sha}/{path}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class FakeGitHub:
    """A GitHub API double whose default branch head moves under the ingest.

    ``move_after`` picks the request after which a push lands:

    - ``"ref"``: right after the commit SHA is resolved (the tarball then
      resolves ``main`` to the new commit, if it asks by branch name);
    - ``"tree"``: right after the tree is listed (the per-file reads then
      resolve ``main`` to the new commit, if they ask by branch name).
    """

    def __init__(self, move_after="tree", archive_available=True, truncated=False):
        self.head = OLD_SHA
        self.snapshots = {OLD_SHA: OLD_FILES, NEW_SHA: NEW_FILES}
        self.move_after = move_after
        self.archive_available = archive_available
        self.truncated = truncated
        self.ref_urls = []
        self.tree_refs = []
        self.content_requests = []
        self.directory_listings = []
        self.archive_refs = []

    def _advance(self):
        self.head = NEW_SHA

    def _resolve(self, ref):
        if ref in self.snapshots:
            return ref
        if ref in (None, "main"):
            return self.head
        raise AssertionError(f"Unexpected ref in a request: {ref!r}")

    def get(self, url, headers=None, timeout=None, stream=False, params=None):
        if url == f"https://api.github.com/repos/{REPO}":
            return _response({"default_branch": "main", "private": False, "visibility": "public"})

        if "/git/ref/heads/" in url:
            self.ref_urls.append(url)
            ref = self.head
            if self.move_after == "ref":
                self._advance()
            return _response({"ref": "refs/heads/main", "object": {"sha": ref, "type": "commit"}})

        if "/git/trees/" in url:
            ref = url.split("/git/trees/", 1)[1].split("?", 1)[0]
            resolved = self._resolve(ref)
            self.tree_refs.append(ref)
            tree = [
                {"path": path, "type": "blob", "size": len(text.encode("utf-8")), "sha": resolved}
                for path, text in self.snapshots[resolved].items()
            ]
            if self.truncated:
                tree = []
            if self.move_after == "tree":
                self._advance()
            return _response({"tree": tree, "truncated": self.truncated})

        if "/contents/" in url:
            path = url.split("/contents/", 1)[1]
            ref = (params or {}).get("ref")
            resolved = self._resolve(ref)
            if path == "":
                # The directory walk's root listing.
                self.directory_listings.append(params)
                return _response([
                    {"type": "file", "path": name, "size": len(text.encode("utf-8"))}
                    for name, text in self.snapshots[resolved].items()
                ])
            self.content_requests.append((path, params))
            text = self.snapshots[resolved].get(path)
            if text is None:
                missing = _response({"message": "Not Found"}, status=404)
                missing.raise_for_status.side_effect = AssertionError(
                    f"{path} is not in commit {resolved}"
                )
                return missing
            encoded = base64.b64encode(text.encode("utf-8")).decode("utf-8")
            return _response({"encoding": "base64", "content": encoded})

        if "/tarball/" in url:
            ref = url.split("/tarball/", 1)[1]
            self.archive_refs.append(ref)
            if not self.archive_available:
                return _archive_response(b"", status=404)
            resolved = self._resolve(ref)
            return _archive_response(_tarball(resolved, self.snapshots[resolved]))

        raise AssertionError(f"Unexpected URL: {url}")


@pytest.fixture(autouse=True)
def _no_instance_token(monkeypatch):
    from docsgpt.core.settings import settings

    monkeypatch.setattr(settings, "GITHUB_ACCESS_TOKEN", None)


def _load(api):
    with patch("docsgpt.parser.remote.github_loader.requests.get", side_effect=api.get) as get:
        documents = GitHubLoader().load_data(f"https://github.com/{REPO}")
    return documents, get


@pytest.mark.unit
class TestBranchMovesDuringIngest:
    def test_per_file_ingest_reads_the_tree_commit(self):
        """A push after the tree listing must not add files or swap contents."""
        api = FakeGitHub(move_after="tree", archive_available=False)

        documents, _ = _load(api)

        assert {d.doc_id: d.text for d in documents} == OLD_FILES
        assert api.tree_refs == [OLD_SHA]
        # Every file read names the same commit, and no file outside it is fetched.
        assert {path for path, _ in api.content_requests} == set(OLD_FILES)
        assert [params for _, params in api.content_requests] == [{"ref": OLD_SHA}] * len(OLD_FILES)

    def test_per_file_ingest_cites_the_tree_commit(self):
        api = FakeGitHub(move_after="tree", archive_available=False)

        documents, _ = _load(api)

        assert [d.extra_info["source"] for d in documents] == [
            f"https://github.com/{REPO}/blob/{OLD_SHA}/{path}" for path in OLD_FILES
        ]

    def test_archive_ingest_reads_the_pinned_commit(self):
        """A push between resolving the SHA and the download must not swap the tarball."""
        api = FakeGitHub(move_after="ref")

        documents, _ = _load(api)

        assert api.archive_refs == [OLD_SHA]
        assert {d.doc_id: d.text for d in documents} == OLD_FILES
        assert [d.extra_info["source"] for d in documents] == [
            f"https://github.com/{REPO}/blob/{OLD_SHA}/{path}" for path in sorted(OLD_FILES)
        ]

    def test_the_branch_head_is_resolved_exactly_once(self):
        api = FakeGitHub(move_after="tree", archive_available=False)

        _load(api)

        assert api.ref_urls == [f"https://api.github.com/repos/{REPO}/git/ref/heads/main"]

    def test_a_truncated_tree_walks_the_pinned_commit(self):
        """The ``/contents/`` fallback lists and reads the same commit, not the branch."""
        api = FakeGitHub(move_after="tree", archive_available=False, truncated=True)

        documents, _ = _load(api)

        assert api.tree_refs == [OLD_SHA]
        assert api.directory_listings == [{"ref": OLD_SHA}]
        assert {d.doc_id: d.text for d in documents} == OLD_FILES
        assert [params for _, params in api.content_requests] == [{"ref": OLD_SHA}] * len(OLD_FILES)


@pytest.mark.unit
class TestResolveCommitSha:
    @patch("docsgpt.parser.remote.github_loader.requests.get")
    def test_returns_the_full_sha_from_the_ref(self, mock_get):
        mock_get.return_value = _response({"object": {"sha": OLD_SHA, "type": "commit"}})

        assert GitHubLoader().resolve_commit_sha(REPO, "main") == OLD_SHA
        assert mock_get.call_args.args[0] == (
            f"https://api.github.com/repos/{REPO}/git/ref/heads/main"
        )

    @patch("docsgpt.parser.remote.github_loader.requests.get")
    def test_a_branch_with_a_slash_keeps_its_ref_path(self, mock_get):
        mock_get.return_value = _response({"object": {"sha": OLD_SHA}})

        GitHubLoader().resolve_commit_sha(REPO, "release/2.x")

        assert mock_get.call_args.args[0].endswith("/git/ref/heads/release/2.x")

    @patch("docsgpt.parser.remote.github_loader.requests.get")
    def test_falls_back_to_the_branch_when_the_ref_cannot_be_read(self, mock_get):
        import requests

        mock_get.side_effect = requests.ConnectionError("boom")

        assert GitHubLoader().resolve_commit_sha(REPO, "main") == "main"

    @patch("docsgpt.parser.remote.github_loader.requests.get")
    def test_falls_back_to_the_branch_when_the_payload_has_no_sha(self, mock_get):
        mock_get.return_value = _response({"message": "Not Found"})

        assert GitHubLoader().resolve_commit_sha(REPO, "main") == "main"

    @patch("docsgpt.parser.remote.github_loader.requests.get")
    def test_a_long_rate_limit_still_stops_the_ingest(self, mock_get):
        import time as _time

        headers = {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(_time.time()) + 2800)}
        mock_get.return_value = _response({"message": "API rate limit exceeded"}, status=403, headers=headers)

        with pytest.raises(GitHubRateLimited):
            GitHubLoader().resolve_commit_sha(REPO, "main")


@pytest.mark.unit
class TestSnapshotIsThreadedThroughEveryRequest:
    @patch("docsgpt.parser.remote.github_loader.requests.get")
    def test_tree_request_names_the_commit(self, mock_get):
        mock_get.return_value = _response({"tree": [], "truncated": False})

        GitHubLoader().fetch_repo_tree(REPO, OLD_SHA)

        assert mock_get.call_args.args[0] == (
            f"https://api.github.com/repos/{REPO}/git/trees/{OLD_SHA}?recursive=1"
        )

    @patch("docsgpt.parser.remote.github_loader.requests.get")
    def test_contents_request_pins_the_ref(self, mock_get):
        mock_get.return_value = _response({"encoding": "", "content": "code"})

        GitHubLoader().fetch_file_content(REPO, "a.py", ref=OLD_SHA)

        assert mock_get.call_args.kwargs["params"] == {"ref": OLD_SHA}

    @patch("docsgpt.parser.remote.github_loader.requests.get")
    def test_directory_walk_pins_the_ref_at_every_level(self, mock_get):
        def side_effect(url, headers=None, timeout=None, params=None):
            if url.endswith("/contents/"):
                return _response([{"type": "dir", "path": "docs"}])
            return _response([{"type": "file", "path": "docs/guide.md", "size": 4}])

        mock_get.side_effect = side_effect

        entries = GitHubLoader().fetch_repo_entries(REPO, ref=OLD_SHA)

        assert entries == [("docs/guide.md", 4)]
        assert [call.kwargs["params"] for call in mock_get.call_args_list] == [
            {"ref": OLD_SHA}, {"ref": OLD_SHA},
        ]
