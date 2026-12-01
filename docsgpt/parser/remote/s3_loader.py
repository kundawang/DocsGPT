import json
import logging
import os
import tempfile
import mimetypes
from typing import Iterator, List, Optional, Tuple
from docsgpt.core.settings import settings
from docsgpt.core.url_validation import SSRFError, validate_url
from docsgpt.parser.file.constants import SUPPORTED_SOURCE_DOCUMENT_EXTENSIONS
from docsgpt.parser.ingest_limits import (
    OBJECT_TOO_LARGE,
    TOO_MANY_BYTES,
    IngestTooLarge,
    check_file_count,
)
from docsgpt.parser.remote.base import BaseRemote
from docsgpt.parser.schema.base import Document

try:
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError
except ImportError:
    boto3 = None

logger = logging.getLogger(__name__)

# Bytes pulled from a GetObject body per read. Reading in chunks is what lets an
# oversized or lying body be stopped partway instead of materialised whole.
_READ_CHUNK_BYTES = 64 * 1024

# Objects left out over a size cap that ``S3Loader.skipped_objects`` keeps for the
# operator; enough to diagnose one bucket without the report growing with it.
_MAX_REPORTED_SKIPS = 50


def _byte_setting(value: object, default: int) -> int:
    """Read a byte-cap setting, treating garbage as the default and ``0`` as "off"."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return default
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


class _DownloadBudget:
    """The per-object and cumulative byte budgets one S3 load spends as it streams.

    Both caps are enforced while bytes arrive, not against a listing's reported
    sizes alone: ``ContentLength`` is a hint the endpoint can understate, so a
    forged small length must not let an unbounded body into memory.
    """

    def __init__(self, max_object: Optional[int] = None, max_download: Optional[int] = None) -> None:
        """Keep the configured caps; ``None`` reads them from settings, ``0`` disables one."""
        self.max_object = (
            _byte_setting(settings.S3_INGEST_MAX_OBJECT_BYTES, 100 * 1024 * 1024)
            if max_object is None else max_object
        )
        self.max_download = (
            _byte_setting(settings.S3_INGEST_MAX_DOWNLOAD_BYTES, 256 * 1024 * 1024)
            if max_download is None else max_download
        )
        self.downloaded = 0

    def check_object_size(self, bucket: str, key: str, size: int) -> None:
        """Raise when a known object size is over the per-object cap, before any read.

        Args:
            bucket: Bucket the object lives in.
            key: Object key (filename).
            size: The size the listing or GetObject reported.

        Raises:
            IngestTooLarge: The cap is on and ``size`` is over it.
        """
        if self.max_object and size > self.max_object:
            raise IngestTooLarge(
                OBJECT_TOO_LARGE, size, self.max_object,
                f"Object 's3://{bucket}/{key}' is {size:,} bytes; one object can be at most "
                f"{self.max_object:,}. Remove or split the object, or raise S3_INGEST_MAX_OBJECT_BYTES.",
            )

    def check_remaining(self, bucket: str, key: str, size: int) -> None:
        """Raise when ``size`` more bytes would put the load over its download budget.

        Args:
            bucket: Bucket the objects are read from.
            key: Object about to be read, for the message.
            size: Bytes that reading it would add.

        Raises:
            IngestTooLarge: The cap is on and the budget cannot cover ``size``.
        """
        if self.max_download and self.downloaded + size > self.max_download:
            raise self._over_budget(bucket, key, self.downloaded + size)

    def spend(self, bucket: str, key: str, size: int) -> None:
        """Add streamed ``size`` bytes to the total, raising once it passes the cap.

        Args:
            bucket: Bucket the objects are read from.
            key: Object the bytes came from, for the message.
            size: Chunk length just read.

        Raises:
            IngestTooLarge: The cap is on and the running total is over it.
        """
        self.downloaded += size
        if self.max_download and self.downloaded > self.max_download:
            raise self._over_budget(bucket, key, self.downloaded)

    def _over_budget(self, bucket: str, key: str, attempted: int) -> IngestTooLarge:
        return IngestTooLarge(
            TOO_MANY_BYTES, attempted, self.max_download,
            f"Reading 's3://{bucket}/{key}' takes this S3 source past {self.max_download:,} bytes, "
            "the most one source may download. Narrow the prefix, split the source, or raise "
            "S3_INGEST_MAX_DOWNLOAD_BYTES.",
        )


# Plain-text suffixes the loader reads directly (no document parser).
_TEXT_EXTENSIONS = {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".json",
        ".xml",
        ".yaml",
        ".yml",
        ".py",
        ".js",
        ".ts",
        ".jsx",
        ".tsx",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".swift",
        ".kt",
        ".scala",
        ".html",
        ".css",
        ".scss",
        ".sass",
        ".less",
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".sql",
        ".r",
        ".m",
        ".mat",
        ".ini",
        ".cfg",
        ".conf",
        ".config",
        ".env",
        ".gitignore",
        ".dockerignore",
        ".editorconfig",
        ".log",
        ".csv",
        ".tsv",
    }


class S3Loader(BaseRemote):
    """Load documents from an AWS S3 bucket."""

    def __init__(self):
        if boto3 is None:
            raise ImportError(
                "boto3 is required for S3Loader. Install it with: pip install boto3"
            )
        self.s3_client = None
        # Objects the last load left out over a size cap (``{"key", "reason",
        # "limit", "size"} each); the worker reads it to report the ingest.
        self.skipped_objects: List[dict] = []

    def _normalize_endpoint_url(self, endpoint_url: str, bucket: str) -> tuple[str, str]:
        """
        Normalize endpoint URL for S3-compatible services.

        Detects common mistakes like using bucket-prefixed URLs and extracts
        the correct endpoint and bucket name.

        Args:
            endpoint_url: The provided endpoint URL
            bucket: The provided bucket name

        Returns:
            Tuple of (normalized_endpoint_url, bucket_name)
        """
        import re
        from urllib.parse import urlparse

        if not endpoint_url:
            return endpoint_url, bucket

        parsed = urlparse(endpoint_url)
        host = parsed.netloc or parsed.path

        # Check for DigitalOcean Spaces bucket-prefixed URL pattern
        # e.g., https://mybucket.nyc3.digitaloceanspaces.com
        do_match = re.match(r"^([^.]+)\.([a-z0-9]+)\.digitaloceanspaces\.com$", host)
        if do_match:
            extracted_bucket = do_match.group(1)
            region = do_match.group(2)
            correct_endpoint = f"https://{region}.digitaloceanspaces.com"
            logger.warning(
                f"Detected bucket-prefixed DigitalOcean Spaces URL. "
                f"Extracted bucket '{extracted_bucket}' from endpoint. "
                f"Using endpoint: {correct_endpoint}"
            )
            # If bucket wasn't provided or differs, use extracted one
            if not bucket or bucket != extracted_bucket:
                logger.info(f"Using extracted bucket name: '{extracted_bucket}' (was: '{bucket}')")
                bucket = extracted_bucket
            return correct_endpoint, bucket

        # Check for just "digitaloceanspaces.com" without region
        if host == "digitaloceanspaces.com":
            logger.error(
                "Invalid DigitalOcean Spaces endpoint: missing region. "
                "Use format: https://<region>.digitaloceanspaces.com (e.g., https://lon1.digitaloceanspaces.com)"
            )

        return endpoint_url, bucket

    def _init_client(
        self,
        aws_access_key_id: str,
        aws_secret_access_key: str,
        region_name: str = "us-east-1",
        endpoint_url: Optional[str] = None,
        bucket: Optional[str] = None,
    ) -> Optional[str]:
        """
        Initialize the S3 client with credentials.

        Returns:
            The potentially corrected bucket name if endpoint URL was normalized
        """
        from botocore.config import Config

        client_kwargs = {
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "region_name": region_name,
        }

        logger.info(f"Initializing S3 client with region: {region_name}")

        corrected_bucket = bucket
        if endpoint_url:
            # Normalize the endpoint URL and potentially extract bucket name
            normalized_endpoint, corrected_bucket = self._normalize_endpoint_url(endpoint_url, bucket)
            logger.info(f"Original endpoint URL: {endpoint_url}")
            logger.info(f"Normalized endpoint URL: {normalized_endpoint}")
            logger.info(f"Bucket name: '{corrected_bucket}'")

            try:
                normalized_endpoint = validate_url(normalized_endpoint)
            except SSRFError as e:
                raise ValueError(f"Invalid S3 endpoint_url: {e}") from e

            client_kwargs["endpoint_url"] = normalized_endpoint
            # Use path-style addressing for S3-compatible services
            # (DigitalOcean Spaces, MinIO, etc.)
            client_kwargs["config"] = Config(s3={"addressing_style": "path"})
        else:
            logger.info("Using default AWS S3 endpoint")

        self.s3_client = boto3.client("s3", **client_kwargs)
        logger.info("S3 client initialized successfully")

        return corrected_bucket

    def is_text_file(self, file_path: str) -> bool:
        """Determine if a file is a text file based on extension."""
        text_extensions = _TEXT_EXTENSIONS

        file_lower = file_path.lower()
        for ext in text_extensions:
            if file_lower.endswith(ext):
                return True

        mime_type, _ = mimetypes.guess_type(file_path)
        if mime_type and (
            mime_type.startswith("text")
            or mime_type in ["application/json", "application/xml"]
        ):
            return True

        return False

    def is_supported_document(self, file_path: str) -> bool:
        """Check if file is a supported document type for parsing."""
        # The upload whitelist plus the historical S3 list, so an object the
        # upload API accepts is never silently skipped here.
        document_extensions = (set(SUPPORTED_SOURCE_DOCUMENT_EXTENSIONS) - _TEXT_EXTENSIONS) | {
            ".pdf",
            ".docx",
            ".doc",
            ".xlsx",
            ".xls",
            ".pptx",
            ".ppt",
            ".epub",
            ".odt",
            ".rtf",
        }

        file_lower = file_path.lower()
        for ext in document_extensions:
            if file_lower.endswith(ext):
                return True

        return False

    def _iter_listed_objects(
        self, bucket: str, prefix: str = "",
    ) -> Iterator[Tuple[str, Optional[int]]]:
        """Yield ``(key, size)`` for each listed object, page by page, up to the file cap.

        Nothing but the current page is held: the count of ingestable objects is
        checked against ``INGEST_MAX_FILES`` as the pages arrive, so a huge bucket
        is refused without first listing all of it into a list.

        Args:
            bucket: S3 bucket name.
            prefix: Optional path prefix to filter objects.

        Yields:
            Each non-directory object's key and its listed size (``None`` when
            the listing omits it).

        Raises:
            IngestTooLarge: More ingestable objects than ``INGEST_MAX_FILES``.
            Exception: On a listing error, as :meth:`list_objects`.
        """
        paginator = self.s3_client.get_paginator("list_objects_v2")

        logger.info(f"Listing objects in bucket: '{bucket}' with prefix: '{prefix}'")
        logger.debug(f"S3 client endpoint: {self.s3_client.meta.endpoint_url}")

        ingestable = 0
        page_count = 0
        try:
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                page_count += 1
                logger.debug(f"Processing page {page_count}, keys in response: {list(page.keys())}")
                contents = page.get("Contents")
                if not contents:
                    logger.info(f"Page {page_count} has no 'Contents' key - bucket may be empty or prefix not found")
                    continue
                # Count a whole page before reading any of its objects, so a page
                # that pushes the source over INGEST_MAX_FILES is refused without
                # one of its objects being fetched.
                page_objects = [
                    (obj["Key"], obj.get("Size"))
                    for obj in contents
                    if not obj["Key"].endswith("/")
                ]
                page_ingestable = sum(
                    1 for key, _ in page_objects
                    if self.is_text_file(key) or self.is_supported_document(key)
                )
                check_file_count(ingestable + page_ingestable)
                ingestable += page_ingestable
                for key, size in page_objects:
                    logger.debug(f"Found object: {key}")
                    yield key, size

        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            error_message = e.response.get("Error", {}).get("Message", "")
            logger.error(f"ClientError listing objects - Code: {error_code}, Message: {error_message}")
            logger.error(f"Full error response: {e.response}")
            logger.error(f"Bucket: '{bucket}', Prefix: '{prefix}', Endpoint: {self.s3_client.meta.endpoint_url}")

            if error_code == "NoSuchBucket":
                raise Exception(f"S3 bucket '{bucket}' does not exist")
            elif error_code == "AccessDenied":
                raise Exception(
                    f"Access denied to S3 bucket '{bucket}'. Check your credentials and permissions."
                )
            elif error_code == "NoSuchKey":
                # This is unusual for ListObjectsV2 - may indicate endpoint/bucket configuration issue
                logger.error(
                    "NoSuchKey error on ListObjectsV2 - this may indicate the bucket name "
                    "is incorrect or the endpoint URL format is wrong. "
                    "For DigitalOcean Spaces, the endpoint should be like: "
                    "https://<region>.digitaloceanspaces.com and bucket should be just the space name."
                )
                raise Exception(
                    f"S3 error: {e}. For S3-compatible services, verify: "
                    f"1) Endpoint URL format (e.g., https://nyc3.digitaloceanspaces.com), "
                    f"2) Bucket name is just the space/bucket name without region prefix"
                )
            else:
                raise Exception(f"S3 error: {e}")
        except NoCredentialsError:
            raise Exception(
                "AWS credentials not found. Please provide valid credentials."
            )

    def list_objects(self, bucket: str, prefix: str = "") -> List[str]:
        """
        List all objects in the bucket with the given prefix.

        Args:
            bucket: S3 bucket name
            prefix: Optional path prefix to filter objects

        Returns:
            List of object keys
        """
        objects = [key for key, _ in self._iter_listed_objects(bucket, prefix)]
        logger.info(f"Found {len(objects)} objects in bucket '{bucket}'")
        return objects

    @staticmethod
    def _close_body(response: object) -> None:
        """Close a GetObject response's streaming body, whatever its shape.

        Args:
            response: A GetObject response, or anything else; a missing or mock
                body is ignored.
        """
        body = response.get("Body") if isinstance(response, dict) else None
        close = getattr(body, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - a body that fails to close is already unusable
                logger.debug("Ignoring an error closing an S3 object body", exc_info=True)

    def _read_body(
        self, body: object, bucket: str, key: str, budget: "_DownloadBudget", reported: object,
    ) -> Optional[bytes]:
        """Read a GetObject body in chunks, enforcing the object and download caps.

        The body is streamed, so a stream that runs longer than its reported
        ``ContentLength`` is cut off once it passes ``S3_INGEST_MAX_OBJECT_BYTES``
        (or the load's remaining budget) instead of being read whole; the object
        is then skipped, not indexed. When a sane ``ContentLength`` is known it is
        checked up front, so a huge object is refused before its first byte.

        Args:
            body: The GetObject response body (a streaming ``read``).
            bucket: Bucket the object lives in, for messages.
            key: Object key, for messages.
            budget: The load's shared byte budget.
            reported: The ``ContentLength`` the response carried, if any.

        Returns:
            The object's bytes, or ``None`` when it is empty.

        Raises:
            IngestTooLarge: The declared size, or the streamed length, is over a cap.
        """
        expected = reported if isinstance(reported, int) and not isinstance(reported, bool) else None
        if expected is not None and expected > 0:
            budget.check_object_size(bucket, key, expected)
            budget.check_remaining(bucket, key, expected)

        object_cap = budget.max_object or 0
        collected = bytearray()
        read = getattr(body, "read", None)
        while True:
            # Never ask for more than the object cap allows past what we already
            # have, so a body with no end is stopped at the cap, not later.
            want = _READ_CHUNK_BYTES
            if object_cap:
                want = min(want, max(0, object_cap - len(collected)) + 1)
            chunk = read(want) if callable(read) else b""
            # A real body yields bytes and b"" at the end; anything else (a
            # misbehaving stub, say) is treated as end-of-stream, never looped.
            if not chunk or not isinstance(chunk, (bytes, bytearray)):
                break
            collected += chunk
            # Count the bytes against the source's budget even when the object is
            # about to be refused: a bucket of many just-over-cap objects must
            # still stop on the download budget, not be walked for free.
            budget.spend(bucket, key, len(chunk))
            if object_cap and len(collected) > object_cap:
                raise IngestTooLarge(
                    OBJECT_TOO_LARGE, len(collected), object_cap,
                    f"Object 's3://{bucket}/{key}' streams past {object_cap:,} bytes, over the "
                    "per-object cap S3_INGEST_MAX_OBJECT_BYTES, so it was not read. Remove or "
                    "split the object, or raise the cap.",
                )
        if not collected:
            return None
        if isinstance(expected, int) and len(collected) != expected:
            logger.info(
                "Object 's3://%s/%s' reported %d bytes but streamed %d", bucket, key, expected, len(collected),
            )
        return bytes(collected)

    def get_object_content(self, bucket: str, key: str, budget: Optional["_DownloadBudget"] = None) -> Optional[str]:
        """
        Get the content of an S3 object as text.

        Args:
            bucket: S3 bucket name
            key: Object key
            budget: The load's byte budget; a fresh one when ``None``.

        Returns:
            File content as string, or None if file should be skipped.

        Raises:
            IngestTooLarge: The object is over the per-object cap or the load's
                download budget.
        """
        if not self.is_text_file(key) and not self.is_supported_document(key):
            return None

        budget = budget or _DownloadBudget()
        response = None
        try:
            response = self.s3_client.get_object(Bucket=bucket, Key=key)
            size = response.get("ContentLength")
            content = self._read_body(response["Body"], bucket, key, budget, size)
            if content is None:
                return None

            if self.is_text_file(key):
                try:
                    decoded_content = content.decode("utf-8").strip()
                    if not decoded_content:
                        return None
                    return decoded_content
                except UnicodeDecodeError:
                    logger.info("Skipping 's3://%s/%s': not valid UTF-8 text", bucket, key)
                    return None
            elif self.is_supported_document(key):
                return self._process_document(content, key)

        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            if error_code == "NoSuchKey":
                return None
            elif error_code == "AccessDenied":
                logger.warning("Access denied to object 's3://%s/%s'", bucket, key)
                return None
            else:
                logger.warning("Error fetching object 's3://%s/%s': %s", bucket, key, e)
                return None
        finally:
            self._close_body(response)

        return None

    def _process_document(self, content: bytes, key: str) -> Optional[str]:
        """
        Process a document file (PDF, DOCX, etc.) and extract text.

        Args:
            content: File content as bytes
            key: Object key (filename)

        Returns:
            Extracted text content
        """
        ext = os.path.splitext(key)[1].lower()

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name

        try:
            from docsgpt.parser.file.bulk import SimpleDirectoryReader

            reader = SimpleDirectoryReader(input_files=[tmp_path])
            documents = reader.load_data()
            if documents:
                return "\n\n".join(doc.text for doc in documents if doc.text)
            return None
        except Exception as e:
            print(f"Error processing document {key}: {e}")
            return None
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def load_data(self, inputs) -> List[Document]:
        """
        Load documents from an S3 bucket.

        Args:
            inputs: JSON string or dict containing:
                - aws_access_key_id: AWS access key ID
                - aws_secret_access_key: AWS secret access key
                - bucket: S3 bucket name
                - prefix: Optional path prefix to filter objects
                - region: AWS region (default: us-east-1)
                - endpoint_url: Custom S3 endpoint URL (for MinIO, R2, etc.)

        Returns:
            List of Document objects
        """
        if isinstance(inputs, str):
            try:
                data = json.loads(inputs)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON input: {e}")
        else:
            data = inputs

        required_fields = ["aws_access_key_id", "aws_secret_access_key", "bucket"]
        missing_fields = [field for field in required_fields if not data.get(field)]
        if missing_fields:
            raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

        aws_access_key_id = data["aws_access_key_id"]
        aws_secret_access_key = data["aws_secret_access_key"]
        bucket = data["bucket"]
        prefix = data.get("prefix", "")
        region = data.get("region", "us-east-1")
        endpoint_url = data.get("endpoint_url", "")

        logger.info(f"Loading data from S3 - Bucket: '{bucket}', Prefix: '{prefix}', Region: '{region}'")
        if endpoint_url:
            logger.info(f"Custom endpoint URL provided: '{endpoint_url}'")

        corrected_bucket = self._init_client(
            aws_access_key_id, aws_secret_access_key, region, endpoint_url or None, bucket
        )

        # Use the corrected bucket name if endpoint URL normalization extracted one
        if corrected_bucket and corrected_bucket != bucket:
            logger.info(f"Using corrected bucket name: '{corrected_bucket}' (original: '{bucket}')")
            bucket = corrected_bucket

        # Objects are listed, read and released one page at a time: neither the
        # listing nor the bytes of more than one object are held at once, and the
        # file and byte caps stop the walk as it goes.
        budget = _DownloadBudget()
        self.skipped_objects = []
        documents = []

        for key, listed_size in self._iter_listed_objects(bucket, prefix):
            if listed_size is not None:
                try:
                    budget.check_object_size(bucket, key, listed_size)
                    budget.check_remaining(bucket, key, listed_size)
                except IngestTooLarge as over:
                    # A per-object skip keeps the rest of the bucket; a download
                    # budget over its total means the source can't fit at all.
                    if over.reason == OBJECT_TOO_LARGE:
                        self._record_skip(key, over)
                        continue
                    raise
            try:
                content = self.get_object_content(bucket, key, budget)
            except IngestTooLarge as over:
                # Only a single oversized object is skippable; over the source's
                # download budget it cannot fit at all, so the load fails.
                if over.reason != OBJECT_TOO_LARGE:
                    raise
                self._record_skip(key, over)
                continue
            if content is None:
                continue

            documents.append(
                Document(
                    text=content,
                    doc_id=key,
                    extra_info={
                        "title": os.path.basename(key),
                        "source": f"s3://{bucket}/{key}",
                        "bucket": bucket,
                        "key": key,
                    },
                )
            )

        if self.skipped_objects:
            logger.warning(
                "Skipped %d object(s) from S3 bucket '%s' over a size cap: %s",
                len(self.skipped_objects), bucket,
                ", ".join(skip["key"] for skip in self.skipped_objects),
            )
        logger.info(f"Loaded {len(documents)} documents from S3 bucket '{bucket}'")
        return documents

    def _record_skip(self, key: str, over: IngestTooLarge) -> None:
        """Track an object left out of an index because of a size cap.

        Args:
            key: The object's key.
            over: The cap it broke.
        """
        if len(self.skipped_objects) >= _MAX_REPORTED_SKIPS:
            return
        self.skipped_objects.append(
            {"key": key, "reason": over.reason, "limit": over.limit, "size": over.count},
        )
