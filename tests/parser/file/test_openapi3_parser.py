"""Tests for the OpenAPI 3 document parser.

The parser turns a specification into endpoint text for retrieval. Each
operation must keep the method-level contract (parameters, request body,
every response status, authentication) and the URL its servers compose with
the path, while staying deterministic, chunkable and bounded for huge
schemas. Parsing must not touch shared files, so concurrent parses of two
different specifications cannot interfere.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from unittest.mock import MagicMock, patch

from docsgpt.parser.file.openapi3_parser import OpenAPI3Parser

_HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

WIDGET_SPEC = """\
openapi: 3.0.3
info:
  title: Widget API
  version: 2.1.0
  description: Manage widgets.
servers:
  - url: https://api.example.com/v1
  - url: https://eu.example.com/v1
security:
  - bearerAuth: []
  - apiKey: []
paths:
  /widgets/{widgetId}:
    parameters:
      - name: widgetId
        in: path
        required: true
        description: The widget id.
        schema:
          type: string
          format: uuid
    get:
      summary: Get a widget
      operationId: getWidget
      tags: [widgets]
      security:
        - bearerAuth: []
      parameters:
        - name: verbose
          in: query
          required: false
          description: Include details.
          schema:
            type: boolean
            default: false
      responses:
        '200':
          description: The widget
          headers:
            X-Rate-Limit:
              description: Calls left
              schema: {type: integer}
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/Widget'
        '400':
          description: Bad request
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/Error'
    post:
      summary: Replace a widget
      operationId: replaceWidget
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/Widget'
      responses:
        '200':
          description: The updated widget
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/Widget'
        '400':
          description: Bad request
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/Error'
components:
  securitySchemes:
    bearerAuth:
      type: http
      scheme: bearer
      bearerFormat: JWT
    apiKey:
      type: apiKey
      in: header
      name: X-API-Key
  schemas:
    Widget:
      type: object
      required: [id, name]
      properties:
        id: {type: string, format: uuid}
        name: {type: string}
        size: {type: integer, format: int32, minimum: 1}
        tags:
          type: array
          items: {type: string}
    Error:
      type: object
      required: [code]
      properties:
        code: {type: integer}
        message: {type: string}
"""


def _path_item(description=None, parameters=None, **operations):
    """A stand-in for openapi-parser 2.x's PathItem: one field per HTTP method,
    ``None`` where the spec defines no operation."""
    item = MagicMock()
    item.description = description
    item.parameters = parameters
    for method in _HTTP_METHODS:
        setattr(item, method, operations.get(method))
    return item


@pytest.fixture
def widget_spec(tmp_path):
    path = tmp_path / "widgets.yaml"
    path.write_text(WIDGET_SPEC, encoding="utf-8")
    return path


@pytest.mark.unit
class TestOpenAPI3ParserImportFallback:
    def test_import_fallback_to_base_parser(self):
        """Cover the try/except ModuleNotFoundError import fallback."""
        with patch("docsgpt.parser.file.openapi3_parser.parse"):
            from docsgpt.parser.file.openapi3_parser import OpenAPI3Parser

            parser = OpenAPI3Parser()
            assert parser is not None

    def test_get_base_urls(self):
        """Cover basic URL extraction."""
        with patch("docsgpt.parser.file.openapi3_parser.parse"):
            from docsgpt.parser.file.openapi3_parser import OpenAPI3Parser

            parser = OpenAPI3Parser()
            urls = parser.get_base_urls([
                "https://api.example.com/v1/users",
                "https://api.example.com/v1/items",
                "https://other.example.com/v2/test",
            ])
            assert "https://api.example.com" in urls
            assert "https://other.example.com" in urls
            assert len(urls) == 2

    def test_get_info_from_paths_empty(self):
        """Cover a path item that defines no methods."""
        assert OpenAPI3Parser().get_info_from_paths(_path_item()) == ""


@pytest.mark.unit
class TestEndpointText:
    def test_keeps_every_method_contract(self, widget_spec):
        text = OpenAPI3Parser().parse_file(widget_spec)

        # Both servers are composed with the path, so either address is retrievable.
        assert "https://api.example.com/v1/widgets/{widgetId}" in text
        assert "https://eu.example.com/v1/widgets/{widgetId}" in text

        # Path-level and operation-level parameters survive.
        assert "widgetId (path, required)" in text
        assert "string format=uuid" in text
        assert "verbose (query, optional)" in text
        assert "default=false" in text

        # Request body contract, not just its presence.
        assert "Request body (required)" in text
        assert "application/json" in text
        assert "Widget{" in text

        # Every response status is present, with its description and schema.
        assert "- 200: The widget" in text
        assert "- 200: The updated widget" in text
        assert "- 400: Bad request" in text
        assert "X-Rate-Limit" in text
        assert "Error{" in text

        # Method-level authentication resolves to the scheme detail.
        assert "bearerAuth (http bearer; bearer format JWT)" in text
        # Global alternatives are listed in the overview.
        assert "X-API-Key" in text

    def test_marks_deprecated_and_tags(self, widget_spec):
        text = OpenAPI3Parser().parse_file(widget_spec)
        assert "Operation ID: getWidget" in text
        assert "Tags: widgets" in text

    def test_render_is_deterministic(self, widget_spec):
        first = OpenAPI3Parser().parse_file(widget_spec)
        second = OpenAPI3Parser().parse_file(widget_spec)
        assert first == second

    def test_operations_are_self_contained_blocks(self, widget_spec):
        """Each operation is one blank-line-separated block carrying its own URL,
        so a chunk cut on blocks never loses the address of its operation."""
        blocks = [block for block in OpenAPI3Parser().parse_file(widget_spec).split("\n\n") if block]
        operation_blocks = [block for block in blocks if block.startswith("Endpoint: ")]
        assert len(operation_blocks) == 2
        for block in operation_blocks:
            assert "\nURL: https://api.example.com/v1/widgets/{widgetId}" in block
            assert "Responses:" in block

    def test_server_variables_and_deprecation(self, tmp_path):
        spec = {
            "openapi": "3.0.0",
            "info": {"title": "Regional", "version": "1.0.0"},
            "servers": [
                {
                    "url": "https://{region}.example.com/{base}",
                    "variables": {"region": {"default": "eu"}, "base": {"default": "v2"}},
                }
            ],
            "paths": {
                "/status": {
                    "get": {
                        "deprecated": True,
                        "responses": {"200": {"description": "ok"}},
                    }
                }
            },
        }
        path = tmp_path / "regional.json"
        path.write_text(json.dumps(spec), encoding="utf-8")

        text = OpenAPI3Parser().parse_file(path)

        assert "URL: https://{region}.example.com/{base}/status" in text
        assert "URL: https://eu.example.com/v2/status" in text
        assert "GET /status [deprecated]" in text

    def test_huge_schema_is_bounded(self, tmp_path):
        schema = {
            "type": "object",
            "properties": {f"field_{i}": {"type": "string"} for i in range(2000)},
        }
        spec = {
            "openapi": "3.0.0",
            "info": {"title": "Huge", "version": "1.0.0"},
            "paths": {
                "/huge": {
                    "get": {
                        "responses": {
                            "200": {
                                "description": "ok",
                                "content": {
                                    "application/json": {
                                        "schema": {"$ref": "#/components/schemas/Huge"},
                                    }
                                },
                            }
                        }
                    }
                }
            },
            "components": {"schemas": {"Huge": schema}},
        }
        path = tmp_path / "huge.json"
        path.write_text(json.dumps(spec), encoding="utf-8")

        text = OpenAPI3Parser().parse_file(path)

        assert "field_0" in text
        assert "field_1999" not in text
        assert "..." in text
        assert len(text) < 6000

    def test_parse_writes_no_shared_file(self, widget_spec, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        OpenAPI3Parser().parse_file(widget_spec)
        assert not (tmp_path / "results.txt").exists()
        # Nothing besides the input specification was created in the directory.
        assert sorted(p.name for p in tmp_path.iterdir()) == ["widgets.yaml"]

    def test_parse_file_honours_the_base_parser_signature(self, widget_spec):
        """``delegate_parse`` and the reader call ``parse_file(path, errors=...)``."""
        text = OpenAPI3Parser().parse_file(widget_spec, errors="strict")
        assert "Endpoint: GET /widgets/{widgetId}" in text

    def test_operation_parameter_overrides_the_path_level_one(self, tmp_path):
        spec = {
            "openapi": "3.0.0",
            "info": {"title": "Override", "version": "1.0.0"},
            "paths": {
                "/a/{id}": {
                    "parameters": [
                        {
                            "name": "id",
                            "in": "path",
                            "required": True,
                            "description": "path level",
                            "schema": {"type": "string"},
                        },
                        {"name": "q", "in": "query", "schema": {"type": "string"}},
                    ],
                    "get": {
                        "parameters": [
                            {
                                "name": "id",
                                "in": "path",
                                "required": True,
                                "description": "operation level",
                                "schema": {"type": "string"},
                            }
                        ],
                        "responses": {"200": {"description": "ok"}},
                    },
                }
            },
        }
        path = tmp_path / "override.json"
        path.write_text(json.dumps(spec), encoding="utf-8")

        text = OpenAPI3Parser().parse_file(path)

        assert text.count("- id (path, required)") == 1
        assert "operation level" in text
        assert "path level" not in text
        assert "- q (query, optional)" in text

    def test_invalid_spec_is_a_parse_error(self, tmp_path):
        """A malformed spec fails the ingest instead of escaping the parser."""
        from docsgpt.parser.file.base_parser import DocumentParseError

        path = tmp_path / "broken.yaml"
        path.write_text("openapi: '3.0.0'\npaths: [not, a, mapping]\n", encoding="utf-8")

        with pytest.raises(DocumentParseError, match="broken.yaml"):
            OpenAPI3Parser().parse_file(path)

    def test_parser_configuration_is_empty(self):
        parser = OpenAPI3Parser()
        assert not parser.parser_config_set
        parser.init_parser()
        assert parser.parser_config_set
        assert parser.parser_config == {}


@pytest.mark.unit
class TestConcurrentParsing:
    def _spec(self, title, path, server):
        return {
            "openapi": "3.0.0",
            "info": {"title": title, "version": "1.0.0"},
            "servers": [{"url": server}],
            "paths": {
                path: {
                    "get": {
                        "responses": {
                            "200": {
                                "description": f"{title} response",
                                "content": {
                                    "application/json": {
                                        "schema": {
                                            "type": "object",
                                            "properties": {"name": {"type": "string"}},
                                        }
                                    }
                                },
                            }
                        }
                    }
                }
            },
        }

    def test_two_concurrent_parses_do_not_interfere(self, tmp_path):
        first = tmp_path / "first.json"
        second = tmp_path / "second.json"
        first.write_text(
            json.dumps(self._spec("First API", "/first", "https://first.example.com")),
            encoding="utf-8",
        )
        second.write_text(
            json.dumps(self._spec("Second API", "/second", "https://second.example.com")),
            encoding="utf-8",
        )

        barrier = threading.Barrier(2)

        def parse(path):
            barrier.wait()
            return OpenAPI3Parser().parse_file(path)

        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in range(10):
                barrier.reset()
                results = list(pool.map(parse, [first, second]))
                assert "First API" in results[0]
                assert "https://first.example.com/first" in results[0]
                assert "Second API" not in results[0]
                assert "/second" not in results[0]

                assert "Second API" in results[1]
                assert "https://second.example.com/second" in results[1]
                assert "First API" not in results[1]
                assert "/first" not in results[1]

    def test_concurrent_parses_share_no_temp_file(self, widget_spec, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        second = tmp_path / "other.yaml"
        second.write_text(WIDGET_SPEC.replace("Widget API", "Other API"), encoding="utf-8")

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(OpenAPI3Parser().parse_file, [widget_spec, second]))

        assert sorted(p.name for p in tmp_path.iterdir()) == ["other.yaml", "widgets.yaml"]
