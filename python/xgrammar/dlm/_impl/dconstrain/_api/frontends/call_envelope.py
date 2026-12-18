"""Shared schema envelope for JSON and native tool-call frontends."""

from copy import deepcopy


def tool_branches(schema):
    if not isinstance(schema, dict) or schema.get("type") != "array":
        raise ValueError("Expected a call-array schema with name/parameters branches")
    items = schema.get("items", {})
    if not isinstance(items, dict):
        raise ValueError("Expected object schemas for tool-call items")
    branches = items.get("anyOf", [items])
    if not branches or any(
        not isinstance(b, dict) or not {"name", "parameters"} <= set(b.get("properties", {}))
        for b in branches
    ):
        raise ValueError("Expected a call-array schema with name/parameters branches")
    return branches


def branch_names(branch):
    selector = branch["properties"]["name"]
    return selector["enum"] if "enum" in selector else (selector["const"],)


def call_schema(functions):
    return {
        "type": "array",
        "minItems": 1,
        "items": {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": [f["name"]]},
                        "parameters": deepcopy(f["parameters"]),
                    },
                    "required": ["name", "parameters"],
                    "additionalProperties": False,
                }
                for f in functions
            ]
        },
    }
