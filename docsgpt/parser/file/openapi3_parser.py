"""Parser for OpenAPI 3 documents.

The rendered text is what retrieval indexes, so each operation carries enough
of its contract for a model to answer without the original specification: the
full URL its servers compose with the path, every parameter, the request body,
every response status with its description, schema and headers, and the
authentication the operation requires.

Rendering is deterministic and each operation is one self-contained block
separated by a blank line, so the chunker can cut at operation boundaries.
Schemas are bounded in depth, properties and enum values: a specification
with a thousand-field schema still produces a readable document. Parsing
never writes to disk, so concurrent parses of different specifications cannot
interfere through a shared temporary file.
"""

import json
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

from openapi_parser import parse

try:
    from docsgpt.parser.file.base_parser import BaseParser, DocumentParseError
except ModuleNotFoundError:
    from base_parser import BaseParser, DocumentParseError

# openapi-parser 2.x models a path item as one field per HTTP method rather
# than an ``operations`` list, so the methods are read in the order the
# OpenAPI spec declares them.
_HTTP_METHODS: Tuple[str, ...] = (
    "get",
    "put",
    "post",
    "delete",
    "options",
    "head",
    "patch",
    "trace",
)

# Bounds on rendered schemas. A schema can be arbitrarily wide (a generated
# response with thousands of properties) or recursive; the contract that
# matters -- names, types and required fields -- survives these cuts while the
# output stays a handful of lines per operation.
_MAX_SCHEMA_DEPTH = 4
_MAX_SCHEMA_PROPERTIES = 12
_MAX_ENUM_VALUES = 8
# Longest single schema line; a wide object or a large ``default`` is cut here
# with a marker rather than flooding the chunk.
_MAX_SCHEMA_LINE = 500
# Longest prose field (summary, description, default) kept from the spec.
_MAX_TEXT = 500


def _value(enum_value: Any) -> Any:
    """Return an enum's value, or the object itself when it is not an enum."""
    return getattr(enum_value, "value", enum_value)


def _scalar_text(value: Any) -> str:
    """Render a scalar for a constraint token, deterministically and in one piece."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        text = str(value)
    else:
        try:
            text = json.dumps(value, sort_keys=True, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) > _MAX_TEXT:
        text = text[: _MAX_TEXT - 3] + "..."
    return text


def _text(value: Any) -> Optional[str]:
    """Normalise a model field to a bounded single-line string, or ``None`` when empty."""
    if value is None:
        return None
    text = " ".join(str(_value(value)).split())
    if not text:
        return None
    if len(text) > _MAX_TEXT:
        text = text[: _MAX_TEXT - 3].rstrip() + "..."
    return text


def _schema_ref(schema: Any) -> Optional[str]:
    """Return a component schema's reference, which identifies it across cycles."""
    ref = getattr(schema, "ref_name", None)
    return ref if isinstance(ref, str) and ref else None


def _schema_name(schema: Any) -> Optional[str]:
    """Return the component name of a referenced schema, or its title."""
    ref = _schema_ref(schema)
    if ref is not None and ref.startswith("#/components/schemas/"):
        name = ref.rsplit("/", 1)[-1]
        if name:
            return name
    return _text(getattr(schema, "title", None))


def _schema_type(schema: Any) -> Optional[str]:
    """Render a schema's ``type``, which OpenAPI 3.1 may give as a list."""
    schema_type = getattr(schema, "type", None)
    if isinstance(schema_type, (list, tuple)):
        values = [_value(item) for item in schema_type]
        return "|".join(str(value) for value in values if value) or None
    return _text(schema_type)


def _schema_constraints(schema: Any) -> List[str]:
    """Collect the compact constraint tokens of a schema, in a fixed order."""
    tokens: List[str] = []
    schema_type = _schema_type(schema)
    if schema_type:
        tokens.append(schema_type)
    for attr in (
        "format",
        "pattern",
        "minimum",
        "maximum",
        "exclusive_minimum",
        "exclusive_maximum",
        "min_length",
        "max_length",
        "min_items",
        "max_items",
    ):
        value = getattr(schema, attr, None)
        if value is not None:
            tokens.append(f"{attr}={_scalar_text(value)}")
    default = getattr(schema, "default", None)
    if default is not None:
        tokens.append(f"default={_scalar_text(default)}")
    enum_values = getattr(schema, "enum", None)
    if enum_values:
        shown = [_scalar_text(value) for value in enum_values[:_MAX_ENUM_VALUES]]
        if len(enum_values) > _MAX_ENUM_VALUES:
            shown.append(f"... (+{len(enum_values) - _MAX_ENUM_VALUES} more)")
        tokens.append(f"enum={{{', '.join(shown)}}}")
    if getattr(schema, "nullable", None):
        tokens.append("nullable")
    if getattr(schema, "read_only", None):
        tokens.append("readOnly")
    if getattr(schema, "write_only", None):
        tokens.append("writeOnly")
    if getattr(schema, "unique_items", None):
        tokens.append("uniqueItems")
    return tokens


def _render_schema(
    schema: Any,
    depth: int = 0,
    seen: FrozenSet[str] = frozenset(),
) -> str:
    """Render a schema as a bounded, single-line expression."""
    rendered = _render_schema_inner(schema, depth, seen)
    if len(rendered) > _MAX_SCHEMA_LINE:
        rendered = rendered[: _MAX_SCHEMA_LINE - 3].rstrip() + "..."
    return rendered


def _render_schema_inner(
    schema: Any,
    depth: int,
    seen: FrozenSet[str],
) -> str:
    """Render a schema, recursing through arrays, compositions and objects.

    Args:
        schema: The ``openapi_parser`` schema model, or ``None``.
        depth: Current nesting depth; at ``_MAX_SCHEMA_DEPTH`` the renderer
            emits the schema's name instead of expanding it.
        seen: Component names already expanded on this path, so a recursive
            schema renders its name rather than looping.

    Returns:
        A compact expression such as ``Widget{ id: string; tags: array<string> }``.
    """
    if schema is None:
        return ""
    name = _schema_name(schema)
    identity = _schema_ref(schema) or name
    if depth >= _MAX_SCHEMA_DEPTH or (identity is not None and identity in seen):
        return name or _schema_type(schema) or "schema"

    nested_seen = seen | {identity} if identity else seen
    next_depth = depth + 1

    items = getattr(schema, "items", None)
    if items is not None:
        inner = _render_schema(items, next_depth, nested_seen)
        return f"{name}: array<{inner}>" if name else f"array<{inner}>"

    alternatives: List[str] = []
    for attr, label in (("all_of", "allOf"), ("one_of", "oneOf"), ("any_of", "anyOf")):
        members = getattr(schema, attr, None)
        if members:
            rendered = ", ".join(_render_schema(member, next_depth, nested_seen) for member in members)
            alternatives.append(f"{label}[{rendered}]")
    if alternatives:
        prefix = f"{name} " if name else ""
        return prefix + " ".join(alternatives)

    properties = getattr(schema, "properties", None)
    if properties:
        shown: List[str] = []
        for prop_name, prop_schema in list(properties.items())[:_MAX_SCHEMA_PROPERTIES]:
            shown.append(f"{prop_name}: {_render_schema(prop_schema, next_depth, nested_seen)}")
        hidden = len(properties) - len(shown)
        if hidden > 0:
            shown.append(f"... (+{hidden} more properties)")
        body = "; ".join(shown)
        required = list(getattr(schema, "required", None) or [])
        if required:
            shown_required = required[:_MAX_SCHEMA_PROPERTIES]
            suffix = " ..." if len(required) > len(shown_required) else ""
            body += f"; required: {', '.join(shown_required)}{suffix}"
        additional = getattr(schema, "additional_properties", None)
        if additional is not None and additional is not True:
            if additional is False:
                body += "; additionalProperties: false"
            else:
                body += f"; additionalProperties: {_render_schema(additional, next_depth, nested_seen)}"
        return f"{name or 'object'}{{{body}}}"

    tokens = _schema_constraints(schema)
    if not tokens:
        return name or "any"
    return " ".join(([name] if name else []) + tokens)


def _render_parameter(parameter: Any) -> Optional[str]:
    """Render one parameter as ``name (location, required): description schema``."""
    name = _text(getattr(parameter, "name", None))
    if not name:
        return None
    location = _text(getattr(parameter, "location", None)) or "query"
    required = "required" if getattr(parameter, "required", False) else "optional"
    line = f"- {name} ({location}, {required})"
    description = _text(getattr(parameter, "description", None))
    if description:
        line += f": {description}"
    schema = getattr(parameter, "schema_object", None)
    if schema is None:
        content = getattr(parameter, "content", None) or {}
        schema = next((media.schema_object for media in content.values() if media.schema_object), None)
    rendered = _render_schema(schema)
    if rendered:
        line += f" {rendered}"
    return line


def _merge_parameters(path_item: Any, operation: Any) -> List[Any]:
    """Path-level parameters followed by the operation's, without duplicates.

    A parameter is identified by its name and location; an operation-level
    entry overrides the path-level one of the same pair, as the specification
    says, and keeps the path-level position so the order stays deterministic.
    """
    merged: Dict[Tuple[str, str], Any] = {}
    for parameter in getattr(path_item, "parameters", None) or []:
        key = (_text(getattr(parameter, "name", None)) or "", _text(getattr(parameter, "location", None)) or "")
        merged[key] = parameter
    for parameter in getattr(operation, "parameters", None) or []:
        key = (_text(getattr(parameter, "name", None)) or "", _text(getattr(parameter, "location", None)) or "")
        merged[key] = parameter
    return list(merged.values())


def _render_media_types(content: Any) -> List[str]:
    """Render each media type and its schema."""
    lines: List[str] = []
    for media_type, media in (content or {}).items():
        rendered = _render_schema(getattr(media, "schema_object", None))
        line = f"{media_type}: {rendered}" if rendered else f"{media_type}"
        if len(line) > _MAX_SCHEMA_LINE:
            line = line[: _MAX_SCHEMA_LINE - 3].rstrip() + "..."
        lines.append(line)
        examples = getattr(media, "examples", None) or {}
        if examples:
            lines.append(f"  Examples: {', '.join(examples)}")
    return lines


def _render_request_body(request_body: Any) -> List[str]:
    """Render an operation's request body as header and per-media-type lines."""
    if request_body is None:
        return []
    required = "required" if getattr(request_body, "required", False) else "optional"
    lines = [f"Request body ({required}):"]
    description = _text(getattr(request_body, "description", None))
    if description:
        lines.append(f"  {description}")
    for media_line in _render_media_types(getattr(request_body, "content", None)):
        lines.append(f"  {media_line}")
    return lines


def _render_response(status: str, response: Any) -> List[str]:
    """Render one response: status, description, headers and body schemas."""
    description = _text(getattr(response, "description", None)) or ""
    lines = [f"- {status}: {description}".rstrip()]
    headers = getattr(response, "headers", None) or {}
    for header_name, header in headers.items():
        schema = _render_schema(getattr(header, "schema_object", None))
        header_description = _text(getattr(header, "description", None))
        detail = header_description or ""
        if schema:
            detail = f"{detail} ({schema})".strip()
        lines.append(f"  Header {header_name}: {detail}".rstrip())
    for media_line in _render_media_types(getattr(response, "content", None)):
        lines.append(f"  Response body {media_line}")
    return lines


def _describe_security_scheme(name: str, scheme: Any) -> str:
    """Render a security scheme with the detail a caller needs to authenticate."""
    scheme_type = _text(getattr(scheme, "type", None)) or "unknown"
    details: List[str] = []
    if scheme_type == "apiKey":
        location = _text(getattr(scheme, "location", None))
        key_name = _text(getattr(scheme, "name", None))
        if location or key_name:
            details.append(f"{location or 'header'} {key_name or ''}".strip())
    elif scheme_type == "http":
        http_scheme = _text(getattr(scheme, "scheme", None))
        if http_scheme:
            details.append(http_scheme)
        bearer_format = _text(getattr(scheme, "bearer_format", None))
        if bearer_format:
            details.append(f"bearer format {bearer_format}")
    elif scheme_type == "oauth2":
        flows = getattr(scheme, "flows", None) or {}
        flow_names = ", ".join(str(_value(flow)) for flow in flows)
        if flow_names:
            details.append(f"flows {flow_names}")
        scopes: List[str] = []
        for flow in flows.values():
            scopes.extend(getattr(flow, "scopes", None) or {})
        if scopes:
            details.append(f"scopes {', '.join(scopes)}")
    elif scheme_type == "openIdConnect":
        connect_url = _text(getattr(scheme, "open_id_connect_url", None))
        if connect_url:
            details.append(connect_url)
    description = _text(getattr(scheme, "description", None))
    if description:
        details.append(description)
    rendered = f"{name} ({scheme_type}"
    if details:
        rendered += f" {'; '.join(details)}"
    return rendered + ")"


def _resolve_security(
    requirements: Any,
    schemes: Dict[str, Any],
) -> Optional[str]:
    """Render security alternatives as ``scheme (detail); scheme (detail)``."""
    if not requirements:
        return None
    alternatives: List[str] = []
    for requirement in requirements:
        if not isinstance(requirement, dict):
            continue
        names = []
        for scheme_name, scopes in requirement.items():
            scheme = schemes.get(scheme_name)
            description = _describe_security_scheme(scheme_name, scheme) if scheme is not None else scheme_name
            if scopes:
                description += f" scopes: {', '.join(scopes)}"
            names.append(description)
        alternatives.append(" + ".join(names) if names else "anonymous")
    return "; ".join(alternatives) or None


def _server_bases(servers: Iterable[Any]) -> List[str]:
    """Return each server's base URL and its variable-substituted form, deduplicated."""
    bases: List[str] = []
    for server in servers or []:
        url = _text(getattr(server, "url", None))
        if not url:
            continue
        base = url.rstrip("/")
        for candidate in (base, _substitute_variables(base, server)):
            if candidate and candidate not in bases:
                bases.append(candidate)
    return bases


def _substitute_variables(url: str, server: Any) -> str:
    """Replace each ``{variable}`` in ``url`` with its declared default."""
    substituted = url
    for variable_name, variable in (getattr(server, "variables", None) or {}).items():
        default = getattr(variable, "default", None)
        if default is not None:
            substituted = substituted.replace(f"{{{variable_name}}}", str(default))
    return substituted


def _server_urls(servers: Iterable[Any], path: str) -> List[str]:
    """Compose each server URL with ``path``, substituting variable defaults.

    Each server contributes its base URL as declared and, when it declares
    variables, the URL with their defaults substituted, so either form is
    retrievable from the indexed text.
    """
    suffix = path if path.startswith("/") else f"/{path}"
    urls: List[str] = []
    for base in _server_bases(servers):
        composed = f"{base}{suffix}"
        if composed not in urls:
            urls.append(composed)
    return urls


class OpenAPI3Parser(BaseParser):
    """Parser that turns an OpenAPI 3.x document into endpoint text."""

    def _init_parser(self) -> Dict:
        """Initialise the parser; it takes no configuration."""
        return {}

    def init_parser(self) -> None:
        return super().init_parser()

    def get_base_urls(self, urls):
        """Return the unique ``scheme://host`` part of each URL, in input order."""
        base_urls = []
        for i in urls:
            parsed_url = urlparse(i)
            base_url = parsed_url.scheme + "://" + parsed_url.netloc
            if base_url not in base_urls:
                base_urls.append(base_url)
        return base_urls

    def get_operations(self, path_item) -> Iterable[Tuple[str, object]]:
        """Yield ``(method, operation)`` for every method the path item defines."""
        for method in _HTTP_METHODS:
            operation = getattr(path_item, method, None)
            if operation is not None:
                yield method, operation

    def get_info_from_paths(self, path_item) -> str:
        """Render one line per method as ``\\n<method>=<first response description>``.

        Kept for callers that only need the old per-method summary; the full
        contract is rendered by :meth:`render_endpoint`.
        """
        info = ""
        for method, operation in self.get_operations(path_item):
            responses = getattr(operation, "responses", None) or {}
            first = next(iter(responses.values()), None)
            description = getattr(first, "description", None)
            info += f"\n{method}={description}"
        return info

    def render_endpoint(
        self,
        method: str,
        path: str,
        operation: Any,
        path_item: Any,
        *,
        servers: Iterable[Any],
        schemes: Dict[str, Any],
        global_security: Any,
    ) -> str:
        """Render one operation as a self-contained block of endpoint text.

        Args:
            method: Lower-case HTTP method.
            path: The path template from the specification.
            operation: The operation model.
            path_item: The enclosing path item, for path-level parameters
                and servers.
            servers: The servers to compose with ``path``.
            schemes: The component security schemes, keyed by name.
            global_security: The document-level security requirements,
                used when the operation does not declare its own.

        Returns:
            The endpoint block, without a trailing newline.
        """
        deprecated = " [deprecated]" if getattr(operation, "deprecated", False) else ""
        lines = [f"Endpoint: {method.upper()} {path}{deprecated}"]
        for url in _server_urls(servers, path):
            lines.append(f"URL: {url}")
        operation_id = _text(getattr(operation, "operation_id", None))
        if operation_id:
            lines.append(f"Operation ID: {operation_id}")
        tags = [tag for tag in (getattr(operation, "tags", None) or []) if _text(tag)]
        if tags:
            lines.append(f"Tags: {', '.join(_text(tag) for tag in tags)}")
        summary = _text(getattr(operation, "summary", None))
        if summary:
            lines.append(f"Summary: {summary}")
        description = _text(getattr(operation, "description", None))
        if description and description != summary:
            lines.append(f"Description: {description}")

        parameters = _merge_parameters(path_item, operation)
        rendered_parameters = [line for line in map(_render_parameter, parameters) if line]
        if rendered_parameters:
            lines.append("Parameters:")
            lines.extend(f"  {line}" for line in rendered_parameters)

        lines.extend(_render_request_body(getattr(operation, "request_body", None)))

        responses = getattr(operation, "responses", None) or {}
        if responses:
            lines.append("Responses:")
            for status, response in responses.items():
                lines.extend(f"  {line}" for line in _render_response(str(status), response))

        security = getattr(operation, "security", None)
        if security is None:
            security = global_security
        rendered_security = _resolve_security(security, schemes)
        if rendered_security:
            lines.append(f"Security: {rendered_security}")
        return "\n".join(lines)

    def render_document(self, data: Any) -> str:
        """Render the document overview and every endpoint block.

        Args:
            data: The parsed ``openapi_parser`` specification.

        Returns:
            The deterministic document text.
        """
        info = getattr(data, "info", None)
        title = _text(getattr(info, "title", None)) or "Untitled API"
        version = _text(getattr(info, "version", None))
        spec_version = _text(getattr(data, "openapi", None)) or "3"
        lines = [f"OpenAPI {spec_version}: {title}{f' {version}' if version else ''}"]
        description = _text(getattr(info, "description", None))
        if description:
            lines.append(f"Description: {description}")

        scheme_list = getattr(getattr(data, "components", None), "security_schemes", None) or {}
        server_urls = _server_bases(getattr(data, "servers", []) or [])
        if server_urls:
            base_urls = self.get_base_urls(server_urls)
            if base_urls:
                lines.append(f"Base URL: {', '.join(base_urls)}")
            lines.append(f"Servers: {', '.join(server_urls)}")
        if scheme_list:
            lines.append(
                "Authentication: "
                + ", ".join(_describe_security_scheme(name, scheme) for name, scheme in scheme_list.items())
            )
        global_security = _resolve_security(getattr(data, "security", None), scheme_list)
        if global_security:
            lines.append(f"Security: {global_security}")

        blocks = [line for line in lines if line]
        paths: Optional[Dict] = getattr(data, "paths", None) or {}
        for path, path_item in paths.items():
            item_servers = getattr(path_item, "servers", None)
            for method, operation in self.get_operations(path_item):
                servers = getattr(operation, "servers", None) or item_servers or getattr(data, "servers", []) or []
                blocks.append(
                    self.render_endpoint(
                        method,
                        path,
                        operation,
                        path_item,
                        servers=servers,
                        schemes=scheme_list,
                        global_security=getattr(data, "security", None),
                    )
                )
        return "\n\n".join(blocks) + "\n"

    def parse_file(self, file_path, errors: str = "ignore"):
        """Parse an OpenAPI 3 specification into endpoint text.

        Args:
            file_path: Path to the JSON or YAML specification.
            errors: Accepted for the ``BaseParser`` contract and unused; the
                specification's own encoding is detected by the parser.

        Returns:
            The rendered document. Nothing is written to disk.

        Raises:
            DocumentParseError: If the specification cannot be parsed or
                validated. The parser API runs in-process on a file this
                process already accepted, so a malformed spec is a failed
                ingest, not an unhandled exception in the worker.
        """
        del errors
        try:
            data = parse(file_path)
        except Exception as exc:
            name = getattr(file_path, "name", None) or str(file_path)
            raise DocumentParseError(
                f"Failed to parse {name}: not a valid OpenAPI 3 specification ({exc})."
            ) from exc
        return self.render_document(data)
