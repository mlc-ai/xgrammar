"""Shared schema options and tools with independent parameter reference roots."""

import json
from dataclasses import dataclass

from .. import xgrammar_ext
from .._impl.rtn import _RTNBuilder


@dataclass(frozen=True)
class SyntaxProfile:
    property_order: str = "schema"
    max_nesting_depth: int = 4

    def __post_init__(self):
        if type(self.max_nesting_depth) is not int or self.max_nesting_depth < 0:
            raise ValueError("depth must be a non-negative integer")
        if self.property_order not in ("schema", "any"):
            raise ValueError("property_order must be schema or any")


def native_schema_rules(tools, profile, *, builder, wire="json", argument_count=0):
    documents = [
        (key, json.dumps(schema, ensure_ascii=True, separators=(",", ":"), allow_nan=False))
        for key, schema in tools
    ]
    return xgrammar_ext.compile_rules(
        documents, profile, builder, wire=wire, argument_count=argument_count
    )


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


def call_schema(tools):
    functions = [t["function"] if t.get("type") == "function" else t for t in tools]
    names = [f["name"] for f in functions]
    if (
        not names
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("tools must have distinct nonempty names")
    return {
        "type": "array",
        "minItems": 1,
        "items": {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": [f["name"]]},
                        "parameters": f["parameters"],
                    },
                    "required": ["name", "parameters"],
                    "additionalProperties": False,
                }
                for f in functions
            ]
        },
    }


def build_calls_rtn(schema, profile, markers, start, budget, thinking):
    parameters, bound = [], []
    for index, branch in enumerate(tool_branches(schema)):
        fields = branch["properties"]
        parameters.append(fields["parameters"])
        port = {"$ref": f"urn:dlm:tool-parameter:{index}"}
        bound.append(dict(branch, properties=dict(fields, parameters=port)))
    items = schema["items"]
    envelope = dict(schema, items=dict(items, anyOf=bound) if "anyOf" in items else bound[0])
    builder = _RTNBuilder.for_protocol()
    count = len(parameters)
    rules = native_schema_rules(
        enumerate((*parameters, envelope)), profile, builder=builder, argument_count=count
    )
    return builder, rules[count]
