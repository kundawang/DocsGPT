import pytest
from docsgpt.parser.file.openapi3_parser import OpenAPI3Parser
from openapi_parser import parse


@pytest.mark.parametrize(
    "urls, expected_base_urls",
    [
        (
            [
                "http://petstore.swagger.io/v1",
                "https://api.example.com/v1/resource",
                "https://api.example.com/v1/another/resource",
                "https://api.example.com/v1/some/endpoint",
            ],
            ["http://petstore.swagger.io", "https://api.example.com"],
        ),
    ],
)
@pytest.mark.unit
def test_get_base_urls(urls, expected_base_urls):
    assert OpenAPI3Parser().get_base_urls(urls) == expected_base_urls


@pytest.mark.unit
def test_get_info_from_paths():
    file_path = "tests/test_openapi3.yaml"
    data = parse(file_path)
    path_item = data.paths["/pets/{petId}"]
    assert (
        OpenAPI3Parser().get_info_from_paths(path_item)
        == "\nget=Expected response to a valid request"
    )


@pytest.mark.unit
def test_get_operations_follows_spec_method_order():
    """openapi-parser 2.x exposes one field per method instead of an
    ``operations`` list; the rendered order stays the spec's."""
    data = parse("tests/test_openapi3.yaml")
    path_item = data.paths["/pets"]
    assert [method for method, _ in OpenAPI3Parser().get_operations(path_item)] == [
        "get",
        "post",
    ]


@pytest.mark.unit
def test_parse_file_keeps_contracts_and_composed_urls():
    """Every operation keeps its parameters, request body, all responses and
    the URL each server composes with the path."""
    results = OpenAPI3Parser().parse_file("tests/test_openapi3.yaml")

    assert "OpenAPI 3.0.0: Swagger Petstore 1.0.0" in results
    assert "URL: http://petstore.swagger.io/v1/pets" in results
    assert "URL: https://api.example.com/v1/resource/pets/{petId}" in results
    assert "Endpoint: GET /pets" in results
    assert "Endpoint: POST /pets" in results
    assert "- limit (query, optional)" in results
    assert "integer format=int32 maximum=100" in results
    assert "- petId (path, required): The id of the pet to retrieve string" in results
    assert "- 200: A paged array of pets" in results
    assert "- 201: Null response" in results
    assert "- 200: Expected response to a valid request" in results
    assert "Pets: array<Pet{" in results
    assert "Header x-next:" in results


if __name__ == "__main__":
    pytest.main()
