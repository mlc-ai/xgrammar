import copy
import json
import re
import sys
import threading
import time
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union

import pytest
from pydantic import BaseModel, Field, TypeAdapter, create_model

import xgrammar as xgr
from xgrammar.structural_tag import JSONSchemaFormat, StructuralTag
from xgrammar.testing import (
    GrammarFunctor,
    _generate_float_regex,
    _generate_range_regex,
    _is_grammar_accept_string,
    _json_schema_to_ebnf,
)


def check_schema_grammar_builds(
    schema: Dict[str, Any],
    any_whitespace: bool = True,
    indent: Optional[int] = None,
    separators: Optional[Tuple[str, str]] = None,
    strict_mode: bool = True,
):
    json_schema_ebnf = _json_schema_to_ebnf(
        schema,
        any_whitespace=any_whitespace,
        indent=indent,
        separators=separators,
        strict_mode=strict_mode,
    )
    # Keep the EBNF serialization path covered even though JSON Schema conversion now builds the
    # grammar AST directly. Language behavior is covered by the acceptance/rejection tests.
    xgr.Grammar.from_ebnf(json_schema_ebnf)


def check_schema_with_instance(
    schema: Dict[str, Any],
    instance: Union[str, BaseModel, Any],
    is_accepted: bool = True,
    any_whitespace: bool = True,
    indent: Optional[int] = None,
    separators: Optional[Tuple[str, str]] = None,
    strict_mode: bool = True,
    debug_print: bool = False,
):
    json_schema_grammar = xgr.Grammar.from_json_schema(
        json.dumps(schema),
        any_whitespace=any_whitespace,
        indent=indent,
        separators=separators,
        strict_mode=strict_mode,
    )

    # instance: pydantic model, json string, or any other object (dumped to json string)
    if isinstance(instance, BaseModel):
        instance = json.dumps(
            instance.model_dump(mode="json", round_trip=True), indent=indent, separators=separators
        )
    elif not isinstance(instance, str):
        instance = json.dumps(instance, indent=indent, separators=separators)

    accepted = _is_grammar_accept_string(json_schema_grammar, instance, debug_print=debug_print)
    assert accepted == is_accepted


def test_basic():
    class MainModel(BaseModel):
        integer_field: int
        number_field: float
        boolean_field: bool
        any_array_field: List
        array_field: List[str]
        tuple_field: Tuple[str, int, List[str]]
        object_field: Dict[str, int]
        nested_object_field: Dict[str, Dict[str, int]]

    schema = MainModel.model_json_schema()
    check_schema_grammar_builds(schema, any_whitespace=False)

    instance = MainModel(
        integer_field=42,
        number_field=3.14e5,
        boolean_field=True,
        any_array_field=[3.14, "foo", None, True],
        array_field=["foo", "bar"],
        tuple_field=("foo", 42, ["bar", "baz"]),
        object_field={"foo": 42, "bar": 43},
        nested_object_field={"foo": {"bar": 42}},
    )
    check_schema_with_instance(schema, instance, any_whitespace=False)


def test_indent():
    class MainModel(BaseModel):
        array_field: List[str]
        tuple_field: Tuple[str, int, List[str]]
        object_field: Dict[str, int]

    instance = MainModel(
        array_field=["foo", "bar"],
        tuple_field=("foo", 42, ["bar", "baz"]),
        object_field={"foo": 42, "bar": 43},
    )

    schema = MainModel.model_json_schema()
    check_schema_grammar_builds(schema, any_whitespace=False, indent=2)
    check_schema_with_instance(schema, instance, any_whitespace=False, indent=2)
    check_schema_with_instance(
        schema, instance, any_whitespace=False, indent=None, separators=(",", ":")
    )


@pytest.mark.parametrize(
    "schema, instance, separators",
    [
        ({"type": "object"}, {"a": 1, "b": 2}, (",", ":")),
        ({"type": "array"}, [1, 2], (",", ":")),
        ({}, {"a": [1, 2], "b": {"c": 3, "d": 4}}, (",", ":")),
        (
            {
                "type": "object",
                "properties": {"value": {"type": "object"}},
                "required": ["value"],
                "additionalProperties": False,
            },
            {"value": {"a": [1, 2], "b": 3}},
            (",", ":"),
        ),
        (
            {
                "type": "object",
                "properties": {"value": {"type": "array"}},
                "required": ["value"],
                "additionalProperties": False,
            },
            {"value": [{"a": 1, "b": 2}, 3]},
            (",", ":"),
        ),
        ({"type": "object"}, {"a": 1, "b": 2}, None),
        ({"type": "array"}, [1, 2], None),
        ({"type": "object"}, {"a": 1, "b": 2}, (",  ", ": ")),
        ({"type": "object"}, {"a": 1, "b": 2}, (", ", ":  ")),
    ],
)
def test_basic_rules_separators(schema, instance, separators):
    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False, separators=separators)
    text = json.dumps(instance, separators=separators)
    assert _is_grammar_accept_string(grammar, text)

    comma, colon = separators or (", ", ": ")
    other_comma = ", " if comma != ", " else ","
    for index, char in enumerate(text):
        if char == ",":
            mutated = text[:index] + other_comma + text[index + len(comma) :]
            assert not _is_grammar_accept_string(grammar, mutated)
    if ":" in text:
        other_colon = ": " if colon != ": " else ":"
        assert not _is_grammar_accept_string(
            grammar, json.dumps(instance, separators=(comma, other_colon))
        )


@pytest.mark.parametrize("separators", [None, (",", ":"), (", ", ": ")])
def test_basic_rules_separators_with_indent(separators):
    schema = {
        "type": "object",
        "properties": {"value": {}},
        "required": ["value"],
        "additionalProperties": False,
    }
    grammar = xgr.Grammar.from_json_schema(
        schema, any_whitespace=False, indent=2, separators=separators
    )
    comma, colon = separators or (", ", ": ")
    instance = {"a": [1, 2], "b": 3}
    prefix = '{\n  "value"' + colon
    suffix = "\n}"
    value_text = json.dumps(instance, separators=(comma, colon))
    text = prefix + value_text + suffix
    assert _is_grammar_accept_string(grammar, text)
    other_comma = ", " if comma != ", " else ","
    for index, char in enumerate(value_text):
        if char == ",":
            mutated = value_text[:index] + other_comma + value_text[index + len(comma) :]
            assert not _is_grammar_accept_string(grammar, prefix + mutated + suffix)
    assert not _is_grammar_accept_string(
        grammar, prefix + json.dumps(instance, indent=2, separators=(comma, colon)) + suffix
    )


@pytest.mark.parametrize(
    "separators, accepted, rejected",
    [
        ((",", ":"), '{"a":1,"b":[2,3]}', None),
        ((",", ":"), '{\n"a" : 1 ,\t"b" : [2,\r\n3]\n}', None),
        ((", ", ":"), '{"a":1, "b":[2, 3]}', '{"a":1,"b":[2,3]}'),
        ((", ", ":"), '{"a" : 1 , "b":[2, \n3]}', '{"a":1 ,"b":[2, 3]}'),
    ],
)
def test_basic_rules_separators_with_any_whitespace(separators, accepted, rejected):
    grammar = xgr.Grammar.from_json_schema({}, any_whitespace=True, separators=separators)
    assert _is_grammar_accept_string(grammar, accepted)
    if rejected is not None:
        assert not _is_grammar_accept_string(grammar, rejected)


@pytest.mark.parametrize(
    "value_schema, instance",
    [({"type": "object"}, {"a": 1, "b": 2}), ({"type": "object"}, {"a": [1, 2]})],
)
def test_basic_rules_separators_in_qwen_xml(value_schema, instance):
    schema = {
        "type": "object",
        "properties": {"value": value_schema},
        "required": ["value"],
        "additionalProperties": False,
    }
    grammar = xgr.Grammar.from_ebnf(
        _json_schema_to_ebnf(
            schema, any_whitespace=False, separators=(",", ":"), json_format="qwen_xml"
        )
    )
    text = "<parameter=value>" + json.dumps(instance, separators=(",", ":")) + "</parameter>"
    assert _is_grammar_accept_string(grammar, text)
    spaced = "<parameter=value>" + json.dumps(instance, separators=(", ", ":")) + "</parameter>"
    assert not _is_grammar_accept_string(grammar, spaced)


schema__accepted_instances__rejected_instances__test_non_strict = [
    (
        {"type": "array", "prefixItems": [{"type": "integer"}, {"type": "integer"}]},
        # Shorter prefixes are valid per Draft 2020-12 (issue #824): [1] and [] are
        # accepted, so the rejected list is empty.
        [[1, 2], [1, 2, 3], [1, 2, 3, "123"], [1], []],
        [],
    ),
    (
        {
            "type": "object",
            "properties": {"foo": {"type": "integer"}, "bar": {"type": "integer"}},
            "required": ["foo", "bar"],
        },
        [{"foo": 1, "bar": 2}, {"foo": 1, "bar": 2, "baz": 3}],
        [{"foo": 1}],
    ),
]


@pytest.mark.parametrize(
    "schema, accepted_instances, rejected_instances",
    schema__accepted_instances__rejected_instances__test_non_strict,
)
def test_non_strict(
    schema: Dict[str, Any], accepted_instances: List[Any], rejected_instances: List[Any]
):
    check_schema_grammar_builds(schema, strict_mode=False)
    for instance in accepted_instances:
        check_schema_with_instance(schema, instance, is_accepted=True, strict_mode=False)
    for instance in rejected_instances:
        check_schema_with_instance(schema, instance, is_accepted=False, strict_mode=False)


def test_enum_const():
    class Field(Enum):
        FOO = "foo"
        BAR = "bar"

    class MainModel(BaseModel):
        bars: Literal["a"]
        str_values: Literal['a\n\r"']
        foo: Literal["a", "b", "c"]
        values: Literal[1, "a", True]
        field: Field

    schema = MainModel.model_json_schema()
    instance = MainModel(foo="a", values=1, bars="a", str_values='a\n\r"', field=Field.FOO)
    check_schema_grammar_builds(schema, any_whitespace=False)
    check_schema_with_instance(schema, instance, any_whitespace=False)


@pytest.mark.parametrize("strict_mode", [False, True])
@pytest.mark.parametrize(
    "schema,accepted,rejected",
    [
        ({"type": "object", "enum": [{}, "MODIFIABLE"]}, ["{}"], ['"MODIFIABLE"']),
        ({"type": "array", "enum": [[], {}, None]}, ["[]"], ["{}", "null"]),
        ({"type": "string", "enum": ["x", 1, True, None]}, ['"x"'], ["1", "true", "null"]),
        ({"type": "boolean", "enum": [True, False, 1]}, ["true", "false"], ["1"]),
        ({"type": "null", "enum": [None, 0]}, ["null"], ["0"]),
        ({"type": "integer", "enum": [True, 1, 1.5, 2.0]}, ["1", "2"], ["true", "1.5"]),
        ({"type": "number", "enum": [False, 1, 1.5]}, ["1", "1.5"], ["false"]),
        (
            {"type": ["integer", "string"], "enum": [1, "x", 1.5, True, None]},
            ["1", '"x"'],
            ["1.5", "true", "null"],
        ),
        ({"enum": [True, 1.5, None, "x", {}]}, ["true", "1.5", "null", '"x"', "{}"], ["0"]),
    ],
)
def test_enum_sibling_type(schema, accepted, rejected, strict_mode):
    grammar = xgr.Grammar.from_json_schema(schema, strict_mode=strict_mode)
    for text in accepted:
        assert _is_grammar_accept_string(grammar, text)
    for text in rejected:
        assert not _is_grammar_accept_string(grammar, text)


@pytest.mark.parametrize("strict_mode", [False, True])
@pytest.mark.parametrize(
    "schema,text",
    [
        ({"type": "object", "const": {}}, "{}"),
        ({"type": "integer", "const": 2.0}, "2"),
        ({"type": "number", "const": 1}, "1"),
        ({"type": "boolean", "const": True}, "true"),
        ({"type": ["string", "null"], "const": None}, "null"),
        ({"const": "x"}, '"x"'),
    ],
)
def test_const_sibling_type(schema, text, strict_mode):
    check_schema_with_instance(schema, text, strict_mode=strict_mode)


@pytest.mark.parametrize("strict_mode", [False, True])
@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string", "const": 7},
        {"type": "integer", "const": True},
        {"type": "number", "const": False},
        {"type": "array", "const": {}},
        {"type": "null", "const": 0},
        {"type": ["string", "null"], "const": 3},
        {"type": "object", "enum": ["x", 1]},
        {"type": "integer", "enum": [True, 1.5]},
        {"type": ["integer", "string"], "enum": [False, None, 1.5]},
    ],
)
def test_literal_sibling_type_unsatisfiable(schema, strict_mode):
    with pytest.raises(RuntimeError, match="satisf.*type"):
        xgr.Grammar.from_json_schema(schema, strict_mode=strict_mode)


@pytest.mark.parametrize("keyword", ["const", "enum"])
@pytest.mark.parametrize("invalid_type", [42, None, [], ["integer", 42], "unknown"])
def test_literal_sibling_type_invalid(keyword, invalid_type):
    schema = {"type": invalid_type, keyword: 1 if keyword == "const" else [1]}
    with pytest.raises(RuntimeError, match="type"):
        xgr.Grammar.from_json_schema(schema)


@pytest.mark.parametrize(
    "keyword, literal_key, use_ref",
    [
        ("const", "default", False),
        ("enum", "title", False),
        ("const", "title", True),
        ("enum", "default", True),
    ],
)
def test_schema_cache_key_preserves_literal_data(keyword: str, literal_key: str, use_ref: bool):
    # Even schema-looking objects inside a literal are data, not schemas.
    left_value = [{literal_key: "left", "properties": {"default": {"description": "left"}}}]
    right_value = [{literal_key: "right", "properties": {"default": {"description": "right"}}}]
    definitions = {
        name: {keyword: value if keyword == "const" else [value]}
        for name, value in [("left", left_value), ("right", right_value)]
    }
    schema = {
        "type": "object",
        "properties": (
            {name: {"$ref": f"#/$defs/{name}"} for name in definitions} if use_ref else definitions
        ),
        "required": ["left", "right"],
        "additionalProperties": False,
    }
    if use_ref:
        schema["$defs"] = definitions

    check_schema_with_instance(
        schema,
        {"left": left_value, "right": right_value},
        any_whitespace=False,
        separators=(",", ":"),
    )
    check_schema_with_instance(
        schema,
        {"left": left_value, "right": left_value},
        is_accepted=False,
        any_whitespace=False,
        separators=(",", ":"),
    )


@pytest.mark.parametrize("property_name", ["default", "title"])
@pytest.mark.parametrize("difference", ["type", "presence"])
def test_schema_cache_key_preserves_property_names(property_name: str, difference: str):
    left_schema = {
        "type": "object",
        "properties": {property_name: {"type": "integer"}},
        "additionalProperties": False,
    }
    right_schema = {
        "type": "object",
        "properties": {property_name: {"type": "string"}} if difference == "type" else {},
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {"left": left_schema, "right": right_schema},
        "required": ["left", "right"],
        "additionalProperties": False,
    }
    right_value = {property_name: "text"} if difference == "type" else {}
    check_schema_with_instance(schema, {"left": {property_name: 1}, "right": right_value})
    check_schema_with_instance(
        schema, {"left": {property_name: 1}, "right": {property_name: 1}}, is_accepted=False
    )


def test_schema_cache_key_preserves_literal_member_order():
    left_value = [{"first": 1, "second": 2}]
    right_value = [{"second": 2, "first": 1}]
    schema = {
        "type": "object",
        "properties": {"left": {"const": left_value}, "right": {"const": right_value}},
        "required": ["left", "right"],
        "additionalProperties": False,
    }
    # Literal grammars emit object members in their declared order.
    check_schema_with_instance(
        schema,
        {"left": left_value, "right": right_value},
        any_whitespace=False,
        separators=(",", ":"),
    )
    check_schema_with_instance(
        schema,
        {"left": left_value, "right": left_value},
        is_accepted=False,
        any_whitespace=False,
        separators=(",", ":"),
    )


def test_schema_cache_key_preserves_property_order():
    left = {
        "type": "object",
        "properties": {"first": {"type": "integer"}, "second": {"type": "string"}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    right = {**left, "properties": dict(reversed(list(left["properties"].items())))}
    schema = {
        "type": "object",
        "properties": {"left": left, "right": right},
        "required": ["left", "right"],
        "additionalProperties": False,
    }
    check_schema_with_instance(
        schema,
        {"left": {"first": 1, "second": "text"}, "right": {"second": "text", "first": 1}},
        any_whitespace=False,
    )
    check_schema_with_instance(
        schema,
        {"left": {"first": 1, "second": "text"}, "right": {"first": 1, "second": "text"}},
        is_accepted=False,
        any_whitespace=False,
    )


@pytest.mark.parametrize("items_key", ["items", "prefixItems"])
def test_schema_cache_key_reuses_parent_with_nested_annotations(items_key: str):
    item = {"type": "string", "description": "original"}
    parent = {
        "type": "object",
        "properties": {
            "values": {"type": "array", items_key: [item] if items_key == "prefixItems" else item}
        },
        "required": ["values"],
        "additionalProperties": False,
    }
    candidate = copy.deepcopy(parent)
    schema = {
        "$defs": {"Parent": parent},
        "type": "object",
        "properties": {"seed": {"$ref": "#/$defs/Parent"}, "candidate": candidate},
        "required": ["seed", "candidate"],
        "additionalProperties": False,
    }
    # The ref seeds the parent rule cache. An equivalent inline schema must reuse
    # that rule even when annotations differ several schema levels below it.
    original_grammar = _json_schema_to_ebnf(schema, any_whitespace=False)
    candidate_items = candidate["properties"]["values"][items_key]
    candidate_item = candidate_items[0] if items_key == "prefixItems" else candidate_items
    candidate_item["description"] = "changed"
    assert _json_schema_to_ebnf(schema, any_whitespace=False) == original_grammar
    check_schema_with_instance(schema, {"seed": {"values": ["a"]}, "candidate": {"values": ["b"]}})


def test_schema_cache_key_reuses_parent_with_ignored_metadata():
    parent = {"type": "integer", "x-meta": {"default": {"const": "a"}}}
    candidate = copy.deepcopy(parent)
    schema = {
        "$defs": {"Parent": parent},
        "type": "object",
        "properties": {"seed": {"$ref": "#/$defs/Parent"}, "candidate": candidate},
        "required": ["seed", "candidate"],
        "additionalProperties": False,
    }
    original_grammar = _json_schema_to_ebnf(schema, any_whitespace=False)
    candidate["x-meta"]["default"]["const"] = "b"
    assert _json_schema_to_ebnf(schema, any_whitespace=False) == original_grammar
    check_schema_with_instance(schema, {"seed": 1, "candidate": 2})
    check_schema_with_instance(schema, {"seed": 1, "candidate": "b"}, is_accepted=False)

    # Parent cache reuse must not replace the original reference target with "a".
    schema["properties"]["target"] = {"$ref": "#/properties/candidate/x-meta/default"}
    schema["required"].append("target")
    check_schema_with_instance(schema, {"seed": 1, "candidate": 2, "target": "b"})
    check_schema_with_instance(
        schema, {"seed": 1, "candidate": 2, "target": "a"}, is_accepted=False
    )


@pytest.mark.parametrize("target_key", ["default", "x-custom"])
def test_schema_cache_key_ref_target_outside_schema_keywords(target_key: str):
    left_value = {"default": "left"}
    right_value = {"default": "right"}
    # Even targets omitted from cache keys must remain available in the original root.
    schema = {
        target_key: {"default": {"const": left_value}, "examples": {"const": right_value}},
        "type": "object",
        "properties": {
            "left": {"$ref": f"#/{target_key}/default"},
            "right": {"$ref": f"#/{target_key}/examples"},
        },
        "required": ["left", "right"],
        "additionalProperties": False,
    }
    check_schema_with_instance(
        schema,
        {"left": left_value, "right": right_value},
        any_whitespace=False,
        separators=(",", ":"),
    )
    check_schema_with_instance(
        schema,
        {"left": left_value, "right": left_value},
        is_accepted=False,
        any_whitespace=False,
        separators=(",", ":"),
    )


@pytest.mark.parametrize("invalid_key", ["1", "true", "[]"])
def test_schema_cache_key_property_names_does_not_reuse_basic_any(invalid_key: str):
    schema = {"type": "object", "propertyNames": {}, "additionalProperties": True}
    check_schema_with_instance(schema, '{"name":2}', any_whitespace=False, separators=(",", ":"))
    check_schema_with_instance(
        schema,
        "{" + invalid_key + ":2}",
        is_accepted=False,
        any_whitespace=False,
        separators=(",", ":"),
    )


@pytest.mark.parametrize("value_first", [True, False])
def test_schema_cache_key_distinguishes_implicit_property_name_type(value_first: bool):
    constraint = {"pattern": "^a$"}
    schema = {"type": "object", "propertyNames": constraint}
    if value_first:
        # Properties are parsed before propertyNames, without an implicit type.
        schema.update(properties={"a": constraint}, additionalProperties={"type": "integer"})
    else:
        # additionalProperties is parsed after propertyNames, without an implicit type.
        schema["additionalProperties"] = constraint
    check_schema_with_instance(schema, {"a": 1})
    check_schema_with_instance(schema, {"b": 1}, is_accepted=False)


@pytest.mark.parametrize(
    "constraint",
    [
        {"const": "a"},
        {"enum": ["a", "b"]},
        {"$ref": "#/$defs/Base"},
        {"anyOf": [{"const": "a"}, {"const": "b"}]},
        {"oneOf": [{"const": "a"}, {"const": "b"}]},
        {"allOf": [{"const": "a"}]},
    ],
)
def test_schema_cache_key_reuses_rules_when_default_type_is_ignored(constraint: Dict[str, Any]):
    schema = {
        "type": "object",
        "$defs": {"Base": {"const": "a"}, "Target": constraint},
        "properties": {
            "seed": {"$ref": "#/$defs/Target"},
            "candidate": {
                "type": "object",
                "propertyNames": constraint,
                "additionalProperties": True,
            },
        },
        "required": ["seed", "candidate"],
        "additionalProperties": False,
    }
    # The ref seeds a value rule that propertyNames can reuse: these branches
    # take precedence over type parsing and do not use the implicit string type.
    ebnf = _json_schema_to_ebnf(schema, any_whitespace=False)
    rules = dict(line.split(" ::= ", 1) for line in ebnf.splitlines() if " ::= " in line)
    assert "root_prop_1_name" not in rules
    assert "defs_Target" in rules["root_prop_1_prop"]
    check_schema_with_instance(schema, {"seed": "a", "candidate": {"a": 1}})
    check_schema_with_instance(schema, {"seed": "a", "candidate": {"wrong": 1}}, is_accepted=False)


def test_schema_cache_key_escapes_keys():
    schema = {
        "type": "object",
        "properties": {
            "left": {"type": "integer", 'a":0,"const': 1},
            "right": {"type": "integer", "a": 0, "const": 1},
        },
        "required": ["left", "right"],
        "additionalProperties": False,
    }
    check_schema_with_instance(schema, {"left": 0, "right": 1})
    check_schema_with_instance(schema, {"left": 0, "right": 0}, is_accepted=False)


@pytest.mark.parametrize(
    "schema, accepted, rejected",
    [
        ({"const": 19.99}, "19.99", "19.989999999999998"),
        ({"enum": [19.99, 0.1]}, "0.1", "0.10000000000000001"),
        ({"const": {"price": 19.99}}, '{"price":19.99}', '{"price":19.989999999999998}'),
        ({"const": 100000.0}, "100000", "1e+05"),
        ({"const": 0.0001}, "0.0001", "1e-04"),
    ],
)
def test_numeric_const_enum_literals(schema: Dict[str, Any], accepted: str, rejected: str):
    check_schema_with_instance(schema, accepted, any_whitespace=False)
    check_schema_with_instance(schema, rejected, is_accepted=False, any_whitespace=False)


@pytest.mark.parametrize("style", ["qwen_xml", "minimax_m3_xml"])
def test_numeric_const_literals_in_xml_styles(style: str):
    schema = {"type": "object", "const": {"price": 19.99}}
    tag = StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style))
    grammar = str(xgr.Grammar.from_structural_tag(tag))
    assert "19.99" in grammar and "19.989999999999998" not in grammar


def test_empty_enum_rejected():
    """Empty enum [] should raise error, not produce invalid grammar."""
    schema_obj = '{"type":"object","properties":{"x":{"type":"string","enum":[]}},"required":["x"]}'
    with pytest.raises(RuntimeError):
        xgr.Grammar.from_json_schema(schema_obj)

    schema_str = '{"type":"string","enum":[]}'
    with pytest.raises(RuntimeError):
        xgr.Grammar.from_json_schema(schema_str)

    schema_int = '{"type":"integer","enum":[]}'
    with pytest.raises(RuntimeError):
        xgr.Grammar.from_json_schema(schema_int)


@pytest.mark.parametrize(
    "schema, accepted_instances, rejected_instances",
    [
        ({"type": "integer", "multipleOf": 2}, [2, 0, -4], [3, -3]),
        ({"type": "integer", "multipleOf": 1}, [0, 1, -1, 123456, -123456], []),
        ({"type": "integer", "multipleOf": 7}, [0, 7, 14, 49, -14, -21], [8, -20]),
        ({"type": "integer", "multipleOf": 1024}, [0, 1024, 2048], [1000]),
        ({"type": "integer", "minimum": 5, "maximum": 10, "multipleOf": 3}, [6, 9], [5, 7]),
        (
            {
                "type": "integer",
                "minimum": 10,
                "exclusiveMinimum": 3,
                "maximum": 20,
                "multipleOf": 5,
            },
            [10, 15, 20],
            [5, 6],
        ),
    ],
)
def test_integer_multiple_of(
    schema: Dict[str, Any], accepted_instances: List[int], rejected_instances: List[int]
):
    for instance in accepted_instances:
        check_schema_with_instance(schema, instance, is_accepted=True)
    for instance in rejected_instances:
        check_schema_with_instance(schema, instance, is_accepted=False)


@pytest.mark.parametrize(
    "schema, warning_message, accepted_instances, rejected_instances",
    [
        (
            {"type": "number", "multipleOf": 2},
            "multipleOf is not supported for type:number; ignoring multipleOf",
            [3, 5.5],
            [],
        ),
        (
            {"type": "integer", "multipleOf": 2.5},
            "multipleOf for type:integer must be an integer; ignoring multipleOf",
            [2, 3],
            [1.5],
        ),
        (
            {"type": "integer", "multipleOf": 1025},
            "multipleOf for type:integer must be > 0 and <= 1024; ignoring multipleOf",
            [1025, 1026],
            [],
        ),
        (
            {"type": "integer", "multipleOf": 1e30},
            "multipleOf for type:integer must be > 0 and <= 1024; ignoring multipleOf",
            [1, 2],
            [],
        ),
        (
            {"type": "integer", "minimum": 0, "multipleOf": 2},
            "range + multipleOf combination not yet supported; ignoring multipleOf",
            [1, 3],
            [-1],
        ),
    ],
)
def test_multiple_of_unsupported_warns_and_ignores(
    capfd,
    schema: Dict[str, Any],
    warning_message: str,
    accepted_instances: List[Union[int, float]],
    rejected_instances: List[Union[int, float]],
):
    for instance in accepted_instances:
        check_schema_with_instance(schema, instance)
    captured = capfd.readouterr()
    assert warning_message in captured.err
    for instance in rejected_instances:
        check_schema_with_instance(schema, instance, is_accepted=False)


@pytest.mark.parametrize(
    "schema, err_message",
    [
        ({"type": "integer", "multipleOf": "x"}, "Value must be a number"),
        ({"type": "integer", "multipleOf": 0}, "multipleOf must be greater than 0"),
        ({"type": "integer", "multipleOf": -2}, "multipleOf must be greater than 0"),
        ({"type": "number", "multipleOf": "x"}, "Value must be a number"),
        ({"type": "number", "multipleOf": 0}, "multipleOf must be greater than 0"),
        (
            {"type": "integer", "minimum": 5, "maximum": 6, "multipleOf": 7},
            "range contains no multipleOf value",
        ),
    ],
)
def test_integer_multiple_of_compile_errors(schema: Dict[str, Any], err_message: str):
    with pytest.raises(Exception) as e:
        _json_schema_to_ebnf(schema)
    assert err_message in str(e.value)


@pytest.mark.parametrize(
    "schema, multiple_of, lower, upper",
    [
        ({"type": "integer", "multipleOf": 2}, 2, -30, 30),
        ({"type": "integer", "multipleOf": 3}, 3, -30, 30),
        ({"type": "integer", "multipleOf": 7}, 7, -30, 30),
        ({"type": "integer", "minimum": -12, "maximum": 12, "multipleOf": 3}, 3, -30, 30),
        ({"type": "integer", "minimum": 10, "maximum": 20, "multipleOf": 5}, 5, -30, 30),
    ],
)
def test_integer_multiple_of_sweep(
    schema: Dict[str, Any], multiple_of: int, lower: int, upper: int
):
    json_schema_grammar = xgr.Grammar.from_json_schema(
        json.dumps(schema), any_whitespace=True, indent=None, separators=None, strict_mode=True
    )
    minimum = schema.get("minimum", lower)
    maximum = schema.get("maximum", upper)
    for value in range(lower, upper + 1):
        expected = minimum <= value <= maximum and value % multiple_of == 0
        accepted = _is_grammar_accept_string(json_schema_grammar, json.dumps(value))
        assert accepted == expected, (schema, value, expected, accepted)


def test_optional():
    class MainModel(BaseModel):
        num: int = 0
        opt_bool: Optional[bool] = None
        size: Optional[float]
        name: str = ""

    schema = MainModel.model_json_schema()
    check_schema_grammar_builds(schema, any_whitespace=False)

    instance = MainModel(num=42, opt_bool=True, size=3.14, name="foo")
    check_schema_with_instance(schema, instance, any_whitespace=False)

    instance = MainModel(size=None)
    check_schema_with_instance(schema, instance, any_whitespace=False)

    check_schema_with_instance(schema, '{"size": null}', any_whitespace=False)
    check_schema_with_instance(schema, '{"size": null, "name": "foo"}', any_whitespace=False)
    check_schema_with_instance(
        schema, '{"num": 1, "size": null, "name": "foo"}', any_whitespace=False
    )


def test_all_optional():
    class MainModel(BaseModel):
        size: int = 0
        state: bool = False
        num: float = 0

    schema = MainModel.model_json_schema()
    check_schema_grammar_builds(schema, any_whitespace=False)

    instance = MainModel(size=42, state=True, num=3.14)
    check_schema_with_instance(schema, instance, any_whitespace=False)

    check_schema_with_instance(schema, '{"state": false}', any_whitespace=False)
    check_schema_with_instance(schema, '{"size": 1, "num": 1.5}', any_whitespace=False)


def test_all_optional_non_strict():
    class MainModel(BaseModel):
        size: int = 0
        state: bool = False
        num: float = 0

    schema = MainModel.model_json_schema()
    check_schema_grammar_builds(schema, any_whitespace=False, strict_mode=False)

    check_schema_with_instance(
        schema, '{"size": 1, "num": 1.5, "other": false}', any_whitespace=False, strict_mode=False
    )
    check_schema_with_instance(schema, '{"other": false}', any_whitespace=False, strict_mode=False)


def test_empty():
    class MainModel(BaseModel):
        pass

    schema = MainModel.model_json_schema()
    check_schema_grammar_builds(schema, any_whitespace=False)

    instance = MainModel()
    check_schema_with_instance(schema, instance, any_whitespace=False)

    check_schema_with_instance(schema, '{"tmp": 123}', any_whitespace=False, strict_mode=False)


def test_reference():
    class Foo(BaseModel):
        count: int
        size: Optional[float] = None

    class Bar(BaseModel):
        apple: str = "x"
        banana: str = "y"

    class MainModel(BaseModel):
        foo: Foo
        bars: List[Bar]

    instance = MainModel(
        foo=Foo(count=42, size=3.14), bars=[Bar(apple="a", banana="b"), Bar(apple="c", banana="d")]
    )

    schema = MainModel.model_json_schema()
    check_schema_grammar_builds(schema, any_whitespace=False)
    check_schema_with_instance(schema, instance, any_whitespace=False)


def test_reference_schema():
    # Test simple reference with $defs
    schema = {
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/nested"}},
        "required": ["value"],
        "$defs": {
            "nested": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            }
        },
    }

    instance = {"value": {"name": "John", "age": 30}}
    instance_rejected = {"value": {"name": "John"}}

    check_schema_with_instance(schema, instance, any_whitespace=False)
    check_schema_with_instance(schema, instance_rejected, is_accepted=False, any_whitespace=False)

    # Test simple reference with definitions
    schema_def = {
        "type": "object",
        "properties": {"value": {"$ref": "#/definitions/nested"}},
        "required": ["value"],
        "definitions": {
            "nested": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            }
        },
    }

    check_schema_with_instance(schema_def, instance, any_whitespace=False)
    check_schema_with_instance(
        schema_def, instance_rejected, is_accepted=False, any_whitespace=False
    )

    # Test multi-level reference path
    schema_multi = {
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/level1/level2/nested"}},
        "required": ["value"],
        "$defs": {
            "level1": {
                "level2": {
                    "nested": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                        "required": ["name", "age"],
                    }
                }
            }
        },
    }

    check_schema_with_instance(schema_multi, instance, any_whitespace=False)
    check_schema_with_instance(
        schema_multi, instance_rejected, is_accepted=False, any_whitespace=False
    )

    # Test nested reference
    schema_nested = {
        "type": "object",
        "properties": {"value": {"$ref": "#/definitions/node_a"}},
        "required": ["value"],
        "definitions": {
            "node_a": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "child": {"$ref": "#/definitions/node_b"},
                },
                "required": ["name"],
            },
            "node_b": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
            },
        },
    }

    instance_nested = {"value": {"name": "first", "child": {"id": 1}}}
    instance_nested_rejected = {"value": {"name": "first", "child": {}}}

    check_schema_with_instance(schema_nested, instance_nested, any_whitespace=False)
    check_schema_with_instance(
        schema_nested, instance_nested_rejected, is_accepted=False, any_whitespace=False
    )

    # Test schema with self-recursion through $defs
    schema_self_recursive = {
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/node"}},
        "required": ["value"],
        "$defs": {
            "node": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "next": {"$ref": "#/$defs/node"}},
                "required": ["id"],
            }
        },
    }

    instance_self_recursive = {"value": {"id": 1, "next": {"id": 2, "next": {"id": 3}}}}
    instance_self_recursive_1 = {"value": {"id": 1}}
    instance_self_recursive_rejected = {"value": {"id": 1, "next": {"next": {"id": 3}}}}

    check_schema_with_instance(schema_self_recursive, instance_self_recursive, any_whitespace=False)
    check_schema_with_instance(
        schema_self_recursive, instance_self_recursive_1, any_whitespace=False
    )
    check_schema_with_instance(
        schema_self_recursive,
        instance_self_recursive_rejected,
        is_accepted=False,
        any_whitespace=False,
    )

    # Test schema with circular references between multiple schemas
    schema_circular = {
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/schema_a"}},
        "required": ["value"],
        "$defs": {
            "schema_a": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "next": {"$ref": "#/$defs/schema_b"}},
                "required": ["name", "next"],
            },
            "schema_b": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "child": {"$ref": "#/$defs/schema_a"}},
                "required": ["id"],
            },
        },
    }

    instance_circular = {
        "value": {
            "name": "first",
            "next": {"id": 1, "child": {"name": "second", "next": {"id": 2}}},
        }
    }
    instance_circular_complex = {
        # fmt: off
        "value": {
            "name": "root",
            "next": {
                "id": 1,
                "child": {
                    "name": "level1",
                    "next": {
                        "id": 2,
                        "child": {
                            "name": "level2",
                            "next": {
                                "id": 3,
                                "child": {
                                    "name": "level3",
                                    "next": {
                                        "id": 4,
                                        "child": {"name": "level4", "next": {"id": 5}},
                                    },
                                },
                            },
                        },
                    },
                },
            },
        }
        # fmt: on
    }
    instance_circular_rejected = {
        "value": {"name": "first", "next": {"child": {"name": "second", "next": {"id": 2}}}}
    }

    check_schema_with_instance(schema_circular, instance_circular, any_whitespace=False)
    check_schema_with_instance(schema_circular, instance_circular_complex, any_whitespace=False)
    check_schema_with_instance(
        schema_circular, instance_circular_rejected, is_accepted=False, any_whitespace=False
    )

    # Test self-referential schema
    schema_recursive = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "children": {"type": "array", "items": {"$ref": "#"}},
        },
        "required": ["name"],
    }

    instance_recursive = {
        "name": "root",
        "children": [{"name": "child1", "children": [{"name": "grandchild1"}]}, {"name": "child2"}],
    }
    instance_recursive_rejected = {"children": [{"name": "child1"}]}

    check_schema_with_instance(schema_recursive, instance_recursive, any_whitespace=False)
    check_schema_with_instance(
        schema_recursive, instance_recursive_rejected, is_accepted=False, any_whitespace=False
    )


@pytest.mark.parametrize("any_order", [False, True])
@pytest.mark.parametrize(
    ("branch", "field", "marker"), [(0, "title", "first"), (1, "kind", "selected")]
)
def test_reference_through_array_index(any_order, branch, field, marker):
    schema = {
        "type": "object",
        "properties": {
            "operations": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"title": {"type": "string", "enum": ["first"]}},
                        },
                        {
                            "type": "object",
                            "properties": {"kind": {"type": "string", "enum": ["selected"]}},
                        },
                    ]
                },
            },
            "marker": {"$ref": f"#/properties/operations/items/anyOf/{branch}/properties/{field}"},
        },
        "required": ["operations", "marker"],
    }

    grammar = xgr.Grammar.from_json_schema(
        json.dumps(schema), any_order=any_order, any_whitespace=False
    )
    assert _is_grammar_accept_string(
        grammar, json.dumps({"operations": [{"title": "first"}], "marker": marker})
    )
    assert not _is_grammar_accept_string(
        grammar, json.dumps({"operations": [{"title": "first"}], "marker": "other"})
    )


@pytest.mark.parametrize("index", ["2", "-1", "+1", "01", "1x", "999999999999999999999", ""])
def test_reference_through_array_rejects_invalid_index(index):
    schema = {
        "type": "object",
        "properties": {
            "choice": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            "marker": {"$ref": f"#/properties/choice/anyOf/{index}"},
        },
    }

    with pytest.raises(RuntimeError, match="Cannot find array index"):
        xgr.Grammar.from_json_schema(json.dumps(schema))


def test_reference_empty_pointer_token_is_object_key():
    # RFC 6901: "#/$defs/" has an empty final token and refers to the key "" under $defs.
    schema = {
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/"}},
        "required": ["value"],
        "$defs": {"": {"type": "string", "enum": ["selected"]}},
    }

    check_schema_with_instance(schema, {"value": "selected"}, any_whitespace=False)
    check_schema_with_instance(schema, {"value": "other"}, is_accepted=False, any_whitespace=False)


@pytest.mark.parametrize("ref", ["#/$defs/", "#/$defs//a", "#/$defs/a/"])
def test_reference_empty_pointer_token_is_not_skipped(ref):
    # An empty token must be looked up as the key "", not dropped so that the pointer
    # silently resolves to the parent node.
    schema = {
        "type": "object",
        "properties": {"value": {"$ref": ref}},
        "$defs": {"a": {"type": "string", "enum": ["selected"]}},
    }

    with pytest.raises(RuntimeError, match="Cannot find field"):
        xgr.Grammar.from_json_schema(json.dumps(schema))


def test_reference_numeric_object_key_is_not_array_index():
    schema = {
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/01"}},
        "required": ["value"],
        "$defs": {"01": {"type": "string", "enum": ["selected"]}},
    }

    check_schema_with_instance(schema, {"value": "selected"}, any_whitespace=False)
    check_schema_with_instance(schema, {"value": "other"}, is_accepted=False, any_whitespace=False)


@pytest.mark.parametrize(
    ("key", "ref"),
    [
        ("a/b", "#/$defs/a~1b"),
        ("a~b", "#/$defs/a~0b"),
        ("~1", "#/$defs/~01"),
        ("a b", "#/$defs/a%20b"),
        ("a/b", "#/$defs/a%7E1b"),
    ],
)
def test_reference_decodes_json_pointer_escapes(key, ref):
    schema = {
        "type": "object",
        "properties": {"value": {"$ref": ref}},
        "required": ["value"],
        "$defs": {key: {"type": "string", "enum": ["selected"]}},
    }

    check_schema_with_instance(schema, {"value": "selected"}, any_whitespace=False)
    check_schema_with_instance(schema, {"value": "other"}, is_accepted=False, any_whitespace=False)


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#"},
        {"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"},
        {"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"},
        {"anyOf": [{"$ref": "#/anyOf/0"}]},
        {"type": "object", "properties": {"v": {"$ref": "#/properties/v"}}},
    ],
)
def test_reference_circular_chain_raises(schema):
    with pytest.raises(RuntimeError, match=r"Circular \$ref chain"):
        xgr.Grammar.from_json_schema(json.dumps(schema))


def test_reference_long_alias_chain_converts_quickly():
    """A long chain of pure $ref aliases converts in linear time.

    The cycle check used to walk the rest of the chain again at every hop, so
    this chain took minutes. The converter recurses once per hop, so it runs on
    a thread with a stack the chain fits in.
    """
    hops = 5000
    defs = {f"d{i}": {"$ref": f"#/$defs/d{i + 1}"} for i in range(hops)}
    defs[f"d{hops}"] = {"type": "string"}
    schema = {
        "type": "object",
        "properties": {"s": {"$ref": "#/$defs/d0"}},
        "required": ["s"],
        "$defs": defs,
    }
    result = {}

    def convert():
        start = time.monotonic()
        result["grammar"] = xgr.Grammar.from_json_schema(json.dumps(schema))
        result["seconds"] = time.monotonic() - start

    previous_stack_size = threading.stack_size(64 * 1024 * 1024)
    try:
        thread = threading.Thread(target=convert)
        thread.start()
    finally:
        threading.stack_size(previous_stack_size)
    thread.join()
    assert "grammar" in result
    assert result["seconds"] < 10


def test_union():
    class Cat(BaseModel):
        name: str
        color: str

    class Dog(BaseModel):
        name: str
        breed: str

    ta = TypeAdapter(Union[Cat, Dog])

    model_schema = ta.json_schema()

    check_schema_grammar_builds(model_schema, any_whitespace=False)

    check_schema_with_instance(model_schema, Cat(name="kitty", color="black"), any_whitespace=False)
    check_schema_with_instance(
        model_schema, Dog(name="doggy", breed="bulldog"), any_whitespace=False
    )
    check_schema_with_instance(
        model_schema, '{"name": "kitty", "test": "black"}', False, any_whitespace=False
    )


def test_anyof_oneof():
    schema = {
        "type": "object",
        "properties": {"name": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
    }
    schema_accepted_1 = '{"name": "John"}'
    schema_accepted_2 = '{"name": 123}'
    schema_rejected = '{"name": {"a": 1}}'
    check_schema_with_instance(schema, schema_accepted_1, any_whitespace=False)
    check_schema_with_instance(schema, schema_accepted_2, any_whitespace=False)
    check_schema_with_instance(schema, schema_rejected, is_accepted=False, any_whitespace=False)

    schema = {
        "type": "object",
        "properties": {"name": {"oneOf": [{"type": "string"}, {"type": "integer"}]}},
    }

    schema_accepted_1 = '{"name": "John"}'
    schema_accepted_2 = '{"name": 123}'
    schema_rejected = '{"name": {"a": 1}}'
    check_schema_with_instance(schema, schema_accepted_1, any_whitespace=False)
    check_schema_with_instance(schema, schema_accepted_2, any_whitespace=False)
    check_schema_with_instance(schema, schema_rejected, is_accepted=False, any_whitespace=False)


def test_oneof_unsupported_overlap_warns_and_falls_back(capfd):
    def assert_oneof_falls_back(
        schema: Union[Dict[str, Any], str],
        accepted_instances: Optional[List[str]] = None,
        rejected_instances: Optional[List[str]] = None,
    ):
        schema_input = schema if isinstance(schema, str) else json.dumps(schema)
        grammar = xgr.Grammar.from_json_schema(schema_input, any_whitespace=False)
        captured = capfd.readouterr()
        assert "falling back to anyOf semantics" in captured.err
        for instance in accepted_instances or []:
            assert _is_grammar_accept_string(grammar, instance)
        for instance in rejected_instances or []:
            assert not _is_grammar_accept_string(grammar, instance)

    assert_oneof_falls_back(
        {"oneOf": [{"type": "integer"}, {"type": "number"}]}, ["1", "1.5"], ['"x"']
    )
    assert_oneof_falls_back(
        {"oneOf": [{"type": ["integer", "string"]}, {"type": "number"}]}, ["1", '"x"', "1.5"]
    )
    assert_oneof_falls_back({"oneOf": [{"type": "integer"}, {}]}, ["1", "true"])
    assert_oneof_falls_back({"oneOf": [{"const": 1}, {"const": 1.0}]}, ["1"])
    assert_oneof_falls_back('{"oneOf":[{"const":9007199254740993},{"const":9007199254740993.0}]}')
    assert_oneof_falls_back('{"oneOf":[{"const":1.5},{"const":2.5}]}', ["1.5", "2.5"], ["3.5"])
    assert_oneof_falls_back('{"oneOf":[{"enum":[9007199254740993]},{"enum":[9007199254740993.0]}]}')
    assert_oneof_falls_back({"oneOf": [{"enum": [1, "hello", 2]}, {"type": "integer"}]}, ["1", "3"])
    # A non-integer numeric const is conservatively treated as possibly overlapping an
    # integer-typed arm, so this disjoint schema still falls back to anyOf semantics.
    assert_oneof_falls_back(
        {"oneOf": [{"type": "integer"}, {"const": 1.5}]}, ["1", "1.5"], ["2.5", '"x"']
    )
    assert_oneof_falls_back(
        {
            "oneOf": [
                {"type": "object"},
                {
                    "type": "object",
                    "required": ["kind"],
                    "properties": {"kind": {"const": "special"}},
                },
            ]
        },
        ['{"kind": "special"}', "{}"],
    )
    assert_oneof_falls_back(
        {"oneOf": [{"type": "integer"}, {"anyOf": [{"type": "number"}, {"type": "string"}]}]},
        ["1", "1.5", '"x"'],
    )
    assert_oneof_falls_back(
        {
            "oneOf": [{"type": "integer"}, {"$ref": "#/$defs/x"}],
            "$defs": {"x": {"type": "integer"}},
        },
        ["1"],
    )


def test_oneof_disjoint_cases(capfd):
    # A oneOf proven pairwise-disjoint must NOT emit the anyOf fallback warning. The generated
    # grammar is identical to the fallback, so asserting the warning is absent is the only way to
    # verify the disjointness prover actually fired.
    def assert_no_fallback():
        captured = capfd.readouterr()
        assert "falling back to anyOf semantics" not in captured.err

    schema = {"oneOf": [{"type": "string"}, {"type": "integer"}]}
    check_schema_with_instance(schema, '"x"', any_whitespace=False)
    check_schema_with_instance(schema, 1, any_whitespace=False)
    check_schema_with_instance(schema, 1.5, is_accepted=False, any_whitespace=False)
    assert_no_fallback()

    schema = {"oneOf": [{"const": "cat"}, {"const": "dog"}]}
    check_schema_with_instance(schema, '"cat"', any_whitespace=False)
    check_schema_with_instance(schema, '"dog"', any_whitespace=False)
    check_schema_with_instance(schema, '"fish"', is_accepted=False, any_whitespace=False)
    assert_no_fallback()

    schema = {"oneOf": [{"enum": ["a", "b"]}, {"enum": ["c", "d"]}]}
    check_schema_with_instance(schema, '"a"', any_whitespace=False)
    check_schema_with_instance(schema, '"d"', any_whitespace=False)
    check_schema_with_instance(schema, '"e"', is_accepted=False, any_whitespace=False)
    assert_no_fallback()

    schema = '{"oneOf":[{"const":9007199254740992},{"const":9007199254740993}]}'
    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)
    assert _is_grammar_accept_string(grammar, "9007199254740992")
    assert _is_grammar_accept_string(grammar, "9007199254740993")
    assert not _is_grammar_accept_string(grammar, "9007199254740994")
    assert_no_fallback()

    schema = {
        "oneOf": [
            {"type": "object", "required": ["kind"], "properties": {"kind": {"const": "cat"}}},
            {"type": "object", "required": ["kind"], "properties": {"kind": {"const": "dog"}}},
        ]
    }
    check_schema_with_instance(schema, '{"kind": "cat"}', any_whitespace=False)
    check_schema_with_instance(schema, '{"kind": "dog"}', any_whitespace=False)
    check_schema_with_instance(schema, '{"kind": "fish"}', is_accepted=False, any_whitespace=False)
    assert_no_fallback()

    # Numeric discriminator: exercises the discriminator prover with non-string const values.
    schema = {
        "oneOf": [
            {"type": "object", "required": ["v"], "properties": {"v": {"const": 1}}},
            {"type": "object", "required": ["v"], "properties": {"v": {"const": 2}}},
        ]
    }
    check_schema_with_instance(schema, '{"v": 1}', any_whitespace=False)
    check_schema_with_instance(schema, '{"v": 2}', any_whitespace=False)
    check_schema_with_instance(schema, '{"v": 3}', is_accepted=False, any_whitespace=False)
    assert_no_fallback()


def test_anyof_integer_number_unchanged():
    schema = {"anyOf": [{"type": "integer"}, {"type": "number"}]}
    check_schema_with_instance(schema, 1, any_whitespace=False)
    check_schema_with_instance(schema, 1.5, any_whitespace=False)


def test_alias():
    class MainModel(BaseModel):
        test: str = Field(..., alias="name")

    check_schema_grammar_builds(MainModel.model_json_schema(), any_whitespace=False)

    instance = MainModel(name="kitty")
    instance_str = json.dumps(instance.model_dump(mode="json", round_trip=True, by_alias=False))
    check_schema_with_instance(
        MainModel.model_json_schema(by_alias=False), instance_str, any_whitespace=False
    )

    instance_str = json.dumps(instance.model_dump(mode="json", round_trip=True, by_alias=True))
    check_schema_with_instance(
        MainModel.model_json_schema(by_alias=True), instance_str, any_whitespace=False
    )

    # property name contains space
    class MainModelSpace(BaseModel):
        test: Literal["abc"] = Field(..., alias="name 1")

    check_schema_grammar_builds(MainModelSpace.model_json_schema(), any_whitespace=False)

    instance_space = MainModelSpace(**{"name 1": "abc"})
    instance_space_str = json.dumps(
        instance_space.model_dump(mode="json", round_trip=True, by_alias=True)
    )
    check_schema_with_instance(
        MainModelSpace.model_json_schema(by_alias=True), instance_space_str, any_whitespace=False
    )


def test_restricted_string():
    class MainModel(BaseModel):
        restricted_string: str = Field(..., pattern=r"[a-f]")

    instance = MainModel(restricted_string="a")
    instance_str = json.dumps(instance.model_dump(mode="json"))
    check_schema_with_instance(MainModel.model_json_schema(), instance_str, any_whitespace=False)

    check_schema_with_instance(
        MainModel.model_json_schema(),
        '{"restricted_string": "j"}',
        is_accepted=False,
        any_whitespace=False,
    )


# \s in a JSON Schema pattern follows the ECMAScript dialect, so it matches every WhiteSpace and
# LineTerminator code point, not only ASCII whitespace.
@pytest.mark.parametrize(
    "char, is_accepted",
    [
        (" ", True),
        ("\u00a0", True),  # no-break space
        ("\u2003", True),  # em space
        ("\u2028", True),  # line separator
        ("\u3000", True),  # ideographic space
        ("\ufeff", True),  # zero width no-break space
        ("\u200b", False),  # zero width space is not WhiteSpace
        ("x", False),
    ],
)
def test_pattern_whitespace_class(char: str, is_accepted: bool):
    schema = {
        "type": "object",
        "properties": {"v": {"type": "string", "pattern": r"^a\sb$"}},
        "required": ["v"],
    }
    instance = json.dumps({"v": f"a{char}b"}, ensure_ascii=False)
    check_schema_with_instance(schema, instance, is_accepted=is_accepted, any_whitespace=False)


def test_complex_restrictions():
    class RestrictedModel(BaseModel):
        restricted_string: str = Field(..., pattern=r"[^\"]*")
        restricted_value: int = Field(..., strict=True, ge=0, lt=44)

    # working instance
    instance = RestrictedModel(restricted_string="abd", restricted_value=42)
    instance_str = json.dumps(instance.model_dump(mode="json"))
    check_schema_with_instance(
        RestrictedModel.model_json_schema(), instance_str, any_whitespace=False
    )

    instance_err = RestrictedModel(restricted_string='"', restricted_value=42)
    instance_str = json.dumps(instance_err.model_dump(mode="json"))
    check_schema_with_instance(
        RestrictedModel.model_json_schema(), instance_str, is_accepted=False, any_whitespace=False
    )

    check_schema_with_instance(
        RestrictedModel.model_json_schema(),
        '{"restricted_string": "j", "restricted_value": 45}',
        is_accepted=False,
        any_whitespace=False,
    )


def test_dynamic_model():
    class MainModel(BaseModel):
        restricted_string: str = Field(..., pattern=r"[a-f]")

    additional_fields = {"restricted_string_dynamic": (str, Field(..., pattern=r"[a-x]"))}

    CompleteModel: Type[BaseModel] = create_model(
        "CompleteModel", __base__=MainModel, **additional_fields
    )
    instance = CompleteModel(restricted_string="a", restricted_string_dynamic="j")
    instance_str = json.dumps(instance.model_dump(mode="json"))
    check_schema_with_instance(
        CompleteModel.model_json_schema(), instance_str, any_whitespace=False
    )


def test_any_whitespace():
    class SimpleModel(BaseModel):
        value: str
        arr: List[int]
        obj: Dict[str, int]

    schema = SimpleModel.model_json_schema()

    check_schema_grammar_builds(schema, any_whitespace=True, strict_mode=True)

    check_schema_grammar_builds(schema, any_whitespace=True, strict_mode=False)

    # Test that different whitespace variations are accepted when any_whitespace=True
    instances = [
        '{"value": "test", "arr": [1, 2], "obj": {"a": 1}}',
        '{ "value" : "test", "arr": [1, 2], "obj": {"a": 1} }',
        '{\n  "value"  :  "test",\n  "arr"  :  [1, 2],\n  "obj"  :  {"a": 1}\n}',
        '{\t"value"\t:\t"test",\t"arr":\t[1,\t2],\t"obj":\t{"a":\t1}\t}',
        '{\r"value"\r:\r"test",\r"arr"\r:\r[1,\r2],\r"obj"\r:\r{"a"\r:\r1}\r}',
        '{\r\n"value"\r\n:\r\n"test",\r\n"arr"\r\n:\r\n[1,\r\n2],'
        '\r\n"obj"\r\n:\r\n{"a"\r\n:\r\n1}\r\n}',
        (
            '{ \t\r\n"value"\t\r\n: \t\r\n"test",\n\r\t "arr" : [1, 2],'
            '\r\n\t "obj" : {"a" : 1}\r}'
        ),
    ]
    for instance in instances:
        check_schema_with_instance(schema, instance, any_whitespace=True)

    # Fixed formatting remains exact and does not silently become flexible.
    check_schema_with_instance(schema, instances[0], any_whitespace=False)
    for instance in instances[1:]:
        check_schema_with_instance(schema, instance, is_accepted=False, any_whitespace=False)


def test_json_whitespace_cr_exact_grammar_and_token_mask():
    schema = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=True)
    grammar_text = str(grammar)
    assert "[ \\n\\r\\t]" in grammar_text
    assert "[ \\n\\t]" not in grammar_text

    valid_instances = [
        '{\r"value"\r:\r3\r}',
        '{\r\n"value"\r\n:\r\n3\r\n}',
        '{ \t\r\n"value"\n\r\t :\r 3\t\n}',
    ]
    for instance in valid_instances:
        assert json.loads(instance) == {"value": 3}
        assert _is_grammar_accept_string(grammar, instance)

    fixed_grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)
    assert _is_grammar_accept_string(fixed_grammar, '{"value": 3}')
    for instance in valid_instances:
        assert not _is_grammar_accept_string(fixed_grammar, instance)

    vocab = ["{\r", "{\r\n", "{ \t\r\n", "{", '"value"', ":", " ", "3", "}"]
    tokenizer_info = xgr.TokenizerInfo(vocab)
    compiler = xgr.GrammarCompiler(tokenizer_info, cache_enabled=False)
    bitmask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)

    compiled = compiler.compile_json_schema(schema, any_whitespace=True)
    matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    matcher.fill_next_token_bitmask(bitmask)
    for token_id in range(4):
        assert int(bitmask[0, token_id // 32]) & (1 << (token_id % 32))

    for token_id in (1, 4, 5, 6, 7, 8):
        matcher.fill_next_token_bitmask(bitmask)
        assert int(bitmask[0, token_id // 32]) & (1 << (token_id % 32))
        assert matcher.accept_token(token_id)
    assert matcher.is_terminated()

    fixed_compiled = compiler.compile_json_schema(schema, any_whitespace=False)
    fixed_matcher = xgr.GrammarMatcher(fixed_compiled, terminate_without_stop_token=True)
    fixed_matcher.fill_next_token_bitmask(bitmask)
    for token_id in range(3):
        assert not int(bitmask[0, token_id // 32]) & (1 << (token_id % 32))
    assert int(bitmask[0, 3 // 32]) & (1 << (3 % 32))


schema__err_message__test_array_schema_error_cases = [
    ({"type": "array", "prefixItems": {"type": "string"}}, "prefixItems must be an array"),
    (
        {"type": "array", "prefixItems": ["not an object"]},
        "prefixItems must be an array of objects or booleans",
    ),
    ({"type": "array", "prefixItems": [False]}, "prefixItems contains false"),
    ({"type": "array", "items": "not an object"}, "items must be a boolean or an object"),
    (
        {"type": "array", "unevaluatedItems": "not an object"},
        "unevaluatedItems must be a boolean or an object",
    ),
    ({"type": "array", "minItems": "not an integer"}, "minItems must be an integer"),
    ({"type": "array", "maxItems": -1}, "maxItems must be a non-negative integer"),
    ({"type": "array", "minItems": 5, "maxItems": 3}, "minItems is greater than maxItems: 5 > 3"),
    (
        {"type": "array", "prefixItems": [{}, {}, {}], "maxItems": 2},
        "maxItems is less than the number of prefixItems: 2 < 3",
    ),
    (
        {"type": "array", "prefixItems": [{}, {}], "minItems": 3, "items": False},
        "minItems is greater than the number of prefixItems, but additional items are not "
        "allowed: 3 > 2",
    ),
]


@pytest.mark.parametrize("schema, err_message", schema__err_message__test_array_schema_error_cases)
def test_array_schema_error_cases(schema: Dict[str, Any], err_message: str):
    with pytest.raises(Exception) as e:
        _json_schema_to_ebnf(schema)
    assert err_message in str(e.value)


schema__instances__test_array_schema = [
    (
        {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            },
        },
        [
            ([{"name": "John", "age": 30}, {"name": "Jane", "age": 25}], True),
            ([{"name": "John"}], False),
        ],
    ),
    (
        {
            "type": "array",
            "prefixItems": [
                {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                    "required": ["name", "age"],
                },
                {"type": "integer"},
                {"type": "string"},
            ],
            "additionalItems": False,
        },
        [
            ([{"name": "John", "age": 30}, 42, "test"], True),
            # Shorter prefixes are valid per Draft 2020-12 (issue #824).
            ([{"name": "John", "age": 30}, 42], True),
            ([{"name": "John", "age": 30}], True),
            ([], True),
            ([{"name": "John", "age": 30}, "test", 42], False),
            ([{"name": "John"}, 42, "test"], False),
        ],
    ),
    (
        {
            "type": "array",
            "prefixItems": [
                {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                    "required": ["name", "age"],
                },
                {"type": "integer"},
            ],
            "unevaluatedItems": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
        [
            ([{"name": "John", "age": 30}, 42, {"name": "Jane"}], True),
            ([{"name": "John", "age": 30}, 42], True),
            ([{"name": "John", "age": 30}, 42, 123], False),
            ([{"name": "John", "age": 30}, {"name": "Jane"}], False),
        ],
    ),
]


@pytest.mark.parametrize("schema, instances", schema__instances__test_array_schema)
def test_array_schema(schema: Dict[str, Any], instances: List[Tuple[Any, bool]]):
    check_schema_grammar_builds(schema)

    for instance, is_accepted in instances:
        check_schema_with_instance(schema, instance, is_accepted=is_accepted)


schema__instances__test_array_schema_min_max = [
    # prefix empty, additional items not allowed
    (
        {"type": "array", "items": False, "prefixItems": []},
        [([], True), ([1], False), ([1, 2], False)],
    ),
    # prefix empty, additional items allowed, min=0 max=0
    (
        {"type": "array", "items": {"type": "integer"}, "minItems": 0, "maxItems": 0},
        [([], True), ([1], False), ([1, 2], False)],
    ),
    # prefix empty, additional items allowed, min=0 max>0
    (
        {"type": "array", "items": {"type": "integer"}, "minItems": 0, "maxItems": 2},
        [([], True), ([1], True), ([1, 2], True), ([1, 2, 3], False)],
    ),
    # prefix empty, additional items allowed, min>0
    (
        {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3},
        [([], False), ([1], False), ([1, 2], True), ([1, 2, 3], True), ([1, 2, 3, 4], False)],
    ),
    # prefix non-empty, additional items not allowed
    (
        {"type": "array", "items": False, "prefixItems": [{"type": "string"}, {"type": "integer"}]},
        [
            (["foo", 42], True),
            # Shorter prefixes are valid per Draft 2020-12 (issue #824).
            (["foo"], True),
            ([], True),
            (["foo", 42, "bar"], False),
            ([42, "foo"], False),
        ],
    ),
    # prefix non-empty, additional items allowed
    (
        {
            "type": "array",
            "prefixItems": [{"type": "string"}, {"type": "integer"}],
            "items": {"type": "boolean"},
            "minItems": 3,
            "maxItems": 4,
        },
        [
            (["foo", 42, True], True),
            (["foo", 42, True, False], True),
            (["foo", 42], False),
            (["foo", 42, True, False, True], False),
            (["foo", 42, "bar"], False),
        ],
    ),
    # prefix non-empty, additional items allowed, maxItems not set
    (
        {
            "type": "array",
            "prefixItems": [{"type": "string"}, {"type": "integer"}],
            "items": {"type": "boolean"},
            "minItems": 3,
        },
        [
            (["foo", 42, True], True),
            (["foo", 42, True, False], True),
            (["foo", 42, True, False, True], True),
            (["foo", 42], False),
            (["foo", 42, "bar"], False),
        ],
    ),
]


@pytest.mark.parametrize("schema, instances", schema__instances__test_array_schema_min_max)
def test_array_schema_min_max(schema: Dict[str, Any], instances: List[Tuple[Any, bool]]):
    check_schema_grammar_builds(schema)
    for instance, is_accepted in instances:
        check_schema_with_instance(schema, instance, is_accepted=is_accepted)


def test_array_with_only_items_keyword():
    schema = {
        "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
        }
    }
    instance_accepted = [{"name": "John", "age": 30}, {"name": "Jane", "age": 25}]
    instance_rejected = [{"name": "John"}]
    check_schema_with_instance(schema, instance_accepted, any_whitespace=False)
    check_schema_with_instance(schema, instance_rejected, is_accepted=False, any_whitespace=False)

    schema_prefix_items = {
        "prefixItems": [
            {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            },
            {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            },
        ]
    }

    check_schema_with_instance(schema_prefix_items, instance_accepted, any_whitespace=False)
    check_schema_with_instance(
        schema_prefix_items, instance_rejected, is_accepted=False, any_whitespace=False
    )

    schema_unevaluated_items = {
        "unevaluatedItems": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
        }
    }

    check_schema_with_instance(schema_unevaluated_items, instance_accepted, any_whitespace=False)
    check_schema_with_instance(
        schema_unevaluated_items, instance_rejected, is_accepted=False, any_whitespace=False
    )


def test_object_with_only_properties_keyword():
    schema = {
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    instance_accepted = {"name": "John", "age": 30}
    instance_rejected = {"name": "John"}
    check_schema_with_instance(schema, instance_accepted, any_whitespace=False)
    check_schema_with_instance(schema, instance_rejected, is_accepted=False, any_whitespace=False)

    schema_additional_properties = {"additionalProperties": {"type": "string"}}
    instance_accepted = {"name": "John"}
    instance_rejected = {"name": "John", "age": 30}

    check_schema_with_instance(
        schema_additional_properties, instance_accepted, any_whitespace=False
    )
    check_schema_with_instance(
        schema_additional_properties, instance_rejected, is_accepted=False, any_whitespace=False
    )

    schema_unevaluated_properties = {"unevaluatedProperties": {"type": "string"}}

    check_schema_with_instance(
        schema_unevaluated_properties, instance_accepted, any_whitespace=False
    )
    check_schema_with_instance(
        schema_unevaluated_properties, instance_rejected, is_accepted=False, any_whitespace=False
    )


def test_object_with_pattern_properties_and_property_names():
    schema = {
        "type": "object",
        "patternProperties": {
            "^[a-zA-Z]+$": {"type": "string"},
            "^[0-9]+$": {"type": "integer"},
            "^[a-zA-Z]*_[0-9]*$": {"type": "object"},
        },
    }

    instance_accepted = [
        {"aBcDe": "aaa"},
        {"12345": 12345},
        {"abc_123": {"key": "value"}},
        {"_": {"key": "value"}},
        {"a": "value", "b": "another_value", "000": 12345, "abc_123": {"key": "value"}},
        {"000": 12345, "a": "value", "abc_123": {"key": "value"}, "b": "another_value"},
    ]

    instance_rejected = [
        {"233A": "adfa"},
        {"aBcDe": 12345},
        {"12345": "aaa"},
        {"abc_123": 12345},
        {"a": "value", "b": "another_value", "000": 12345, "abc_123": "aaa"},
        {
            "a": "value",
            "b": "another_value",
            "000": 12345,
            "???": {"key": "value"},
            "abc_123": {"key": "value"},
        },
        {"000": 12345, "a": "value", "abc_123": {"key": "value"}, "b": 12345},
    ]

    for instance in instance_accepted:
        check_schema_with_instance(schema, instance, any_whitespace=False)
    for instance in instance_rejected:
        check_schema_with_instance(schema, instance, is_accepted=False, any_whitespace=False)

    schema = {"type": "object", "propertyNames": {"pattern": "^[a-zA-Z0-9_]+$"}}

    instance_accepted = [
        {"aBcDe": "aaa"},
        {"12345": 12345},
        {"abc_123": {"key": "value"}},
        {"_": {"key": "value"}},
        {"a": "value", "b": "another_value", "000": 12345, "abc_123": {"key": "value"}},
        {"000": 12345, "a": "value", "abc_123": {"key": "value"}, "b": "another_value"},
    ]

    instance_rejected = [
        {"aBc?De": "aaa"},
        {"1234|5": 12345},
        {"abc_1.23": {"key": "value"}},
        {"_/": {"key": "value"}},
        {"a&": "value", "b": "another_value", "000": 12345, "abc_123": {"key": "value"}},
        {"00(0": 12345, "a": "value", "abc_123": {"key": "value"}, "b": "another_value"},
    ]

    for instance in instance_accepted:
        check_schema_with_instance(schema, instance, any_whitespace=False)
    for instance in instance_rejected:
        check_schema_with_instance(schema, instance, is_accepted=False, any_whitespace=False)


def test_object_with_property_numbers():
    base_schema = {
        "properties": {
            "key1": {"type": "string"},
            "key2": {"type": "string"},
            "key3": {"type": "string"},
            "key4": {"type": "string"},
        }
    }
    # fmt: off
    instances = [
        ({}, 0 , False),
        ({"key1": "value1"}, 1, False),
        ({"key4": "value4"}, 1, False),
        ({"additional_key": "value"}, 1, True),
        ({"key1": "value1", "additional_key": "value"}, 2, True),
        ({"key1": "value1", "key2": "value2"}, 2, False),
        ({"key1": "value1", "key4": "value4"}, 2, False),
        ({"key2": "value2", "key3": "value3"}, 2, False),
        ({"key1": "value1", "key2": "value2", "additional_key": "value"}, 3, True),
        ({"key1": "value1", "key4": "value4", "additional_key": "value"}, 3, True),
        ({"key3": "value3", "key4": "value4", "additional_key": "value"}, 3, True),
        ({"key1": "value1", "key2": "value2", "key3": "value3"}, 3, False),
        ({"key2": "value2", "key3": "value3", "key4": "value4"}, 3, False),
        ({"key1": "value1", "key2": "value2", "key3": "value3", "additional_key": "value"}, 4, True),
        ({"key2": "value2", "key3": "value3", "key4": "value4", "additional_key": "value"}, 4, True),
        ({"key1": "value1", "key2": "value2", "key3": "value3", "key4": "value4"}, 4, False),
        ({"key1": "value1", "key2": "value2", "key3": "value3", "key4": "value4", "additional_key": "value"}, 5, True),
        ({"additional_key1": "value1", "additional_key2": "value2"}, 2, True),
        ({"key1": "value1", "key2": "value2", "additional_key1": "value", "additional_key2": "value2"}, 4 , True),
        ({"key1": "value1", "key2": "value2", "key3": "value3", "additional_key1": "value", "additional_key2": "value2"}, 5, True),
        ({"key1": "value1", "key2": "value2", "key3": "value3", "key4": "value4", "additional_key1": "value", "additional_key2": "value2"}, 6, True),
        ({"additional_key1": "value1", "additional_key2": "value2", "additional_key3": "value3"}, 3, True),
        ({"additional_key1": "value1", "additional_key2": "value2", "additional_key3": "value3", "additional_key4": "value4", "additional_key5": "value5", "additional_key6": "value6"}, 6, True),
    ]
    # fmt: on

    # Case 1. all properties are optional
    # Case 1.1. no additional properties
    schema = {**base_schema}
    for instance, num_properties, have_additional in instances:
        check_schema_with_instance(
            schema, instance, is_accepted=not have_additional, any_whitespace=False
        )

    for lower_bound in range(8):
        schema = {**base_schema, "minProperties": lower_bound}
        for instance, num_properties, have_additional in instances:
            if lower_bound > len(base_schema["properties"]):
                continue
            if num_properties < lower_bound:
                is_accepted = False
            else:
                is_accepted = not have_additional
            check_schema_with_instance(
                schema, instance, is_accepted=is_accepted, any_whitespace=False
            )

        for upper_bound in range(lower_bound, 8):
            schema = {**base_schema, "minProperties": lower_bound, "maxProperties": upper_bound}
            for instance, num_properties, have_additional in instances:
                if lower_bound > len(base_schema["properties"]):
                    continue
                if num_properties < lower_bound or num_properties > upper_bound:
                    is_accepted = False
                else:
                    is_accepted = not have_additional
                check_schema_with_instance(
                    schema, instance, is_accepted=is_accepted, any_whitespace=False
                )

    # Case 1.2. additional properties allowed
    schema = {**base_schema, "additionalProperties": {"type": "string"}}
    for instance, num_properties, have_additional in instances:
        check_schema_with_instance(schema, instance, any_whitespace=False)

    for lower_bound in range(8):
        schema = {
            **base_schema,
            "minProperties": lower_bound,
            "additionalProperties": {"type": "string"},
        }
        for instance, num_properties, have_additional in instances:
            if num_properties < lower_bound:
                is_accepted = False
            else:
                is_accepted = True
            check_schema_with_instance(
                schema, instance, is_accepted=is_accepted, any_whitespace=False
            )

        for upper_bound in range(lower_bound, 8):
            schema = {
                **base_schema,
                "minProperties": lower_bound,
                "maxProperties": upper_bound,
                "additionalProperties": {"type": "string"},
            }
            for instance, num_properties, have_additional in instances:
                if lower_bound > len(base_schema["properties"]):
                    continue
                if num_properties < lower_bound or num_properties > upper_bound:
                    is_accepted = False
                else:
                    is_accepted = True
                check_schema_with_instance(
                    schema, instance, is_accepted=is_accepted, any_whitespace=False
                )

    # Case 2. required properties are defined
    # Case 2.1. no additional properties
    required_properties_instance = [
        [],
        ["key1"],
        ["key3"],
        ["key4"],
        ["key1", "key2"],
        ["key1", "key4"],
        ["key3", "key4"],
        ["key1", "key2", "key3"],
        ["key2", "key3", "key4"],
        ["key1", "key2", "key3", "key4"],
    ]

    for required_properties in required_properties_instance:
        schema = {**base_schema, "required": required_properties}
        for instance, num_properties, have_additional in instances:
            is_accepted = (
                all(prop in instance for prop in required_properties) and not have_additional
            )
            check_schema_with_instance(
                schema, instance, is_accepted=is_accepted, any_whitespace=False
            )

        for lower_bound in range(8):
            schema = {**base_schema, "minProperties": lower_bound, "required": required_properties}
            for instance, num_properties, have_additional in instances:
                if lower_bound > len(base_schema["properties"]):
                    continue
                if num_properties < lower_bound:
                    is_accepted = False
                else:
                    is_accepted = (
                        all(prop in instance for prop in required_properties)
                        and not have_additional
                    )
                check_schema_with_instance(
                    schema, instance, is_accepted=is_accepted, any_whitespace=False
                )

            for upper_bound in range(lower_bound, 8):
                schema = {
                    **base_schema,
                    "minProperties": lower_bound,
                    "maxProperties": upper_bound,
                    "required": required_properties,
                }
                for instance, num_properties, have_additional in instances:
                    if lower_bound > len(base_schema["properties"]) or upper_bound < len(
                        required_properties
                    ):
                        continue
                    if num_properties < lower_bound or num_properties > upper_bound:
                        is_accepted = False
                    else:
                        is_accepted = (
                            all(prop in instance for prop in required_properties)
                            and not have_additional
                        )
                    check_schema_with_instance(
                        schema, instance, is_accepted=is_accepted, any_whitespace=False
                    )

    # Case 2.2. additional properties allowed
    for required_properties in required_properties_instance:
        schema = {
            **base_schema,
            "required": required_properties,
            "additionalProperties": {"type": "string"},
        }
        for instance, num_properties, have_additional in instances:
            is_accepted = all(prop in instance for prop in required_properties)
            check_schema_with_instance(
                schema, instance, is_accepted=is_accepted, any_whitespace=False
            )

        for lower_bound in range(8):
            schema = {
                **base_schema,
                "minProperties": lower_bound,
                "required": required_properties,
                "additionalProperties": {"type": "string"},
            }
            for instance, num_properties, have_additional in instances:
                if lower_bound > len(base_schema["properties"]):
                    continue
                if num_properties < lower_bound:
                    is_accepted = False
                else:
                    is_accepted = all(prop in instance for prop in required_properties)
                check_schema_with_instance(
                    schema, instance, is_accepted=is_accepted, any_whitespace=False
                )

            for upper_bound in range(lower_bound, 8):
                schema = {
                    **base_schema,
                    "minProperties": lower_bound,
                    "maxProperties": upper_bound,
                    "required": required_properties,
                    "additionalProperties": {"type": "string"},
                }
                for instance, num_properties, have_additional in instances:
                    if lower_bound > len(base_schema["properties"]) or upper_bound < len(
                        required_properties
                    ):
                        continue
                    if num_properties < lower_bound or num_properties > upper_bound:
                        is_accepted = False
                    else:
                        is_accepted = all(prop in instance for prop in required_properties)
                    check_schema_with_instance(
                        schema, instance, is_accepted=is_accepted, any_whitespace=False
                    )

    # Case 3. No properties defined
    for lower_bound in range(8):
        schema = {
            "type": "object",
            "minProperties": lower_bound,
            "additionalProperties": {"type": "string"},
        }
        for instance, num_properties, have_additional in instances:
            if num_properties < lower_bound:
                is_accepted = False
            else:
                is_accepted = True
            check_schema_with_instance(
                schema, instance, is_accepted=is_accepted, any_whitespace=False
            )

        for upper_bound in range(lower_bound, 8):
            schema = {
                "type": "object",
                "minProperties": lower_bound,
                "maxProperties": upper_bound,
                "additionalProperties": {"type": "string"},
            }
            for instance, num_properties, have_additional in instances:
                if num_properties < lower_bound or num_properties > upper_bound:
                    is_accepted = False
                else:
                    is_accepted = True
                check_schema_with_instance(
                    schema, instance, is_accepted=is_accepted, any_whitespace=False
                )


def test_object_error_handle():
    # Test error handling for invalid object schemas

    def compile_from_schema(schema):
        xgr.Grammar.from_json_schema(
            json.dumps(schema), any_whitespace=True, indent=None, separators=None, strict_mode=True
        )

    schema = {"type": "object", "properties": "not an object"}
    with pytest.raises(Exception) as e:
        compile_from_schema(schema)
    assert "properties must be an object" in str(e.value)

    schema = {"type": "object", "required": {"key": "not an array"}}
    with pytest.raises(Exception) as e:
        compile_from_schema(schema)
    assert "required must be an array" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema({"type": "object", "patternProperties": ["not an object"]})
    assert "patternProperties must be an object" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema({"type": "object", "propertyNames": "not an object"})
    assert "propertyNames must be an object" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema({"type": "object", "propertyNames": {"type": "object"}})
    assert "propertyNames must be an object that validates string" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema({"type": "object", "minProperties": "not an integer"})
    assert "minProperties must be an integer" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema({"type": "object", "maxProperties": "not an integer"})
    assert "maxProperties must be an integer" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema({"type": "object", "minProperties": -1})
    assert "minProperties must be a non-negative integer" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema({"type": "object", "maxProperties": -1})
    assert "maxProperties must be a non-negative integer" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema({"type": "object", "minProperties": 5, "maxProperties": 3})
    assert "minProperties is greater than maxProperties" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema({"type": "object", "maxProperties": 1, "required": ["key1", "key2"]})
    assert "maxProperties is less than the number of required properties" in str(e.value)

    with pytest.raises(Exception) as e:
        compile_from_schema(
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {"key": {"type": "string"}},
                "minProperties": 2,
            }
        )
    assert (
        "minProperties is greater than the number of properties, but additional properties aren't allowed"
        in str(e.value)
    )


def test_closed_object_required_not_in_properties():
    """Regression test for #1029: a closed object whose required key is not a declared
    property is unsatisfiable. Do not raise when the object is only closed by strict_mode
    (no additionalProperties keyword), or when patternProperties might match the key.
    """

    def compile_from_schema(schema, strict_mode=True):
        xgr.Grammar.from_json_schema(
            json.dumps(schema),
            any_whitespace=True,
            indent=None,
            separators=None,
            strict_mode=strict_mode,
        )

    issue_schema = {
        "type": "object",
        "properties": {"a": {"type": "boolean"}},
        "required": ["missing"],
        "additionalProperties": False,
    }
    with pytest.raises(Exception) as e:
        compile_from_schema(issue_schema, strict_mode=False)
    assert (
        "required property 'missing' is not in properties, but additional properties aren't allowed"
        in str(e.value)
    )

    unevaluated_schema = {
        "type": "object",
        "properties": {"a": {"type": "boolean"}},
        "required": ["missing"],
        "unevaluatedProperties": False,
    }
    with pytest.raises(Exception) as e:
        compile_from_schema(unevaluated_schema, strict_mode=False)
    assert (
        "required property 'missing' is not in properties, but additional properties aren't allowed"
        in str(e.value)
    )

    # First missing key in the schema's required array order, not hash order.
    with pytest.raises(Exception) as e:
        compile_from_schema(
            {
                "type": "object",
                "properties": {"a": {"type": "boolean"}},
                "required": ["z_missing", "a_missing"],
                "additionalProperties": False,
            },
            strict_mode=False,
        )
    assert (
        "required property 'z_missing' is not in properties, but additional properties aren't allowed"
        in str(e.value)
    )

    # strict_mode=True closes the object by default, but without an explicit
    # additionalProperties/unevaluatedProperties keyword this must still compile.
    compile_from_schema(
        {"type": "object", "properties": {"a": {"type": "boolean"}}, "required": ["missing"]},
        strict_mode=True,
    )

    # patternProperties might match the required key; do not reject.
    compile_from_schema(
        {
            "type": "object",
            "properties": {"a": {"type": "boolean"}},
            "required": ["missing"],
            "patternProperties": {"^missing$": {"type": "boolean"}},
            "additionalProperties": False,
        },
        strict_mode=False,
    )

    # Satisfiable: the required key is a declared property.
    satisfiable = {
        "type": "object",
        "properties": {"a": {"type": "boolean"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    check_schema_with_instance(
        satisfiable, {"a": False}, is_accepted=True, any_whitespace=False, strict_mode=False
    )
    check_schema_with_instance(
        satisfiable, {}, is_accepted=False, any_whitespace=False, strict_mode=False
    )
    check_schema_with_instance(
        satisfiable, {"b": False}, is_accepted=False, any_whitespace=False, strict_mode=False
    )


def test_additional_properties_type_enforcement():
    """Regression test for #208: additionalProperties: true must still
    enforce declared types for defined (non-required) properties."""

    # Case 1: additionalProperties: true + empty required + wrong type -> REJECT
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "additionalProperties": True,
        "required": [],
    }
    check_schema_with_instance(
        schema, '{"a": "wrong"}', is_accepted=False, any_whitespace=False, strict_mode=False
    )

    # Case 2: Same schema + correct type -> ACCEPT
    check_schema_with_instance(
        schema, '{"a": 42}', is_accepted=True, any_whitespace=False, strict_mode=False
    )

    # Case 3: Same schema + truly additional property (unknown key) -> ACCEPT
    check_schema_with_instance(
        schema, '{"b": "anything"}', is_accepted=True, any_whitespace=False, strict_mode=False
    )

    # Case 4: Defined prop correct type + additional prop -> ACCEPT
    check_schema_with_instance(
        schema,
        '{"a": 42, "extra": "val"}',
        is_accepted=True,
        any_whitespace=False,
        strict_mode=False,
    )

    # Case 5: Multiple defined properties, partial required, wrong type on non-required -> REJECT
    schema2 = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "additionalProperties": True,
        "required": ["name"],
    }
    check_schema_with_instance(
        schema2,
        '{"name": "Alice", "age": "twenty"}',
        is_accepted=False,
        any_whitespace=False,
        strict_mode=False,
    )

    # Case 6: Same schema + correct types -> ACCEPT
    check_schema_with_instance(
        schema2,
        '{"name": "Alice", "age": 30}',
        is_accepted=True,
        any_whitespace=False,
        strict_mode=False,
    )

    # Case 7: Empty object should be accepted (no required properties in schema 1)
    check_schema_with_instance(
        schema, "{}", is_accepted=True, any_whitespace=False, strict_mode=False
    )


def test_generate_range_regex():
    # Basic range tests
    assert _generate_range_regex(12, 16) == r"^((1[2-6]))$"
    assert _generate_range_regex(1, 10) == r"^(([1-9]|10))$"
    assert (
        _generate_range_regex(2134, 3459)
        == r"^((213[4-9]|21[4-8]\d|219\d|2[2-8]\d{2}|29\d{2}|30\d{2}|3[1-3]\d{2}|34[0-5]\d))$"
    )

    # Negative to positive range
    assert _generate_range_regex(-5, 10) == r"^(-([1-5])|0|([1-9]|10))$"

    # Pure negative range
    assert _generate_range_regex(-15, -10) == r"^(-(1[0-5]))$"

    # Large ranges
    assert _generate_range_regex(-1999, -100) == r"^(-([1-9]\d{2}|1\d{3}))$"
    assert _generate_range_regex(1, 9999) == r"^(([1-9]|[1-9]\d|[1-9]\d{2}|[1-9]\d{3}))$"

    # Unbounded ranges (None cases)
    assert _generate_range_regex(None, None) == r"^-?\d+$"
    assert _generate_range_regex(5, None) == r"^([5-9]|[1-9]\d{1,})$"
    assert _generate_range_regex(None, 0) == r"^(-[1-9]\d*|0)$"
    assert _generate_range_regex(-5, None) == r"^(-([1-5])|0|[1-9]\d*)$"
    assert _generate_range_regex(None, -2) == r"^(-[2-9]|-[1-9]\d{1,})$"

    # Medium range
    assert (
        _generate_range_regex(78, 1278)
        == r"^((7[8-9]|8\d|9\d|[1-9]\d{2}|10\d{2}|11\d{2}|120\d|12[1-6]\d|127[0-8]))$"
    )

    # Symmetric range around zero
    assert _generate_range_regex(-100, 100) == r"^(-([1-9]|[1-9]\d|100)|0|([1-9]|[1-9]\d|100))$"

    # Upper bound negative
    assert (
        _generate_range_regex(None, -123)
        == r"^(-12[3-9]|-1[3-8]\d|-19\d|-[2-8]\d{2}|-9\d{2}|-[1-9]\d{3,})$"
    )

    # Additional edge cases
    # Single number
    assert _generate_range_regex(5, 5) == r"^((5))$"

    # Zero-inclusive ranges
    assert _generate_range_regex(-10, 0) == r"^(-([1-9]|10)|0)$"
    assert _generate_range_regex(0, 10) == r"^(0|([1-9]|10))$"

    # Regression: multi-digit two-sided ranges must not over-accept values that
    # share the lower bound's leading digits (e.g. [100, 110] rejecting 111).
    assert _generate_range_regex(100, 110) == r"^((10\d|110))$"
    assert _generate_range_regex(12345, 12347) == r"^((1234[5-7]))$"
    # Regression: negative multi-digit maximum must cover every value below it.
    assert _generate_range_regex(None, -10) == r"^(-[1-9]\d|-[1-9]\d{2,})$"
    assert _generate_range_regex(None, -50) == r"^(-[5-9]\d|-[1-9]\d{2,})$"
    # Regression: positive multi-digit minimum.
    assert _generate_range_regex(100, None) == r"^([1-9]\d{2}|[1-9]\d{3,})$"
    # Bounds beyond 32 bits (the generator operates on int64).
    assert _generate_range_regex(10000000000, 10000000002) == r"^((1000000000[0-2]))$"


instance__accepted__test_email_format = [
    (r"simple@example.com", True),
    (r"very.common@example.com", True),
    (r"FirstName.LastName@EasierReading.org", True),
    (r"x@example.com", True),
    (r"long.email-address-with-hyphens@and.subdomains.example.com", True),
    (r"user.name+tag+sorting@example.com", True),
    (r"name/surname@example.com", True),
    (r"admin@example", True),
    (r"example@s.example", True),
    (r"\" \"@example.org", True),  #
    (r"\"john..doe\"@example.org", True),  #
    (r"mailhost!username@example.org", True),
    (r"\"very.(),:;<>[]\\\".VERY.\\\"very@\\\\ \\\"very\\\".unusual\"@strange.example.com", True),
    (r"user%example.com@example.org", True),
    (r"user-@example.org", True),
    (r"abc.example.com", False),
    (r"a@b@c@example.com", False),
    (r'a"b(c)d,e:f;g<h>i[j\k]l@example.com', False),
    (r'just"not"right@example.com', False),
    (r'this is"not\allowed@example.com', False),
    (r"this\ still\"not\\allowed@example.com", False),
    (r"i.like.underscores@but_they_are_not_allowed_in_this_part", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_email_format)
def test_email_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "email"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_date_format = [
    (r"0000-01-01", True),
    (r"9999-12-31", True),
    (r"10-01-01", False),
    (r"2025-00-01", False),
    (r"2025-13-01", False),
    (r"2025-01-00", False),
    (r"2025-01-32", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_date_format)
def test_date_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "date"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_time_format = [
    (r"00:00:00Z", True),
    (r"23:59:60Z", True),
    (r"12:34:56Z", True),
    (r"12:34:56+07:08", True),
    (r"12:34:56-07:08", True),
    (r"12:34:56.7Z", True),
    (r"12:34:56.7+08:09", True),
    (r"12:34:56.7-08:09", True),
    (r"00:00:00", False),
    (r"23:59:60", False),
    (r"12:34:56.7", False),
    (r"12:34:56.7890", False),
    (r"24:00:00", False),
    (r"00:60:00", False),
    (r"00:00:61", False),
    (r"00:00:00.", False),
    (r"12:34:56+07:", False),
    (r"12:34:56-07:", False),
    (r"12:34:56.7+-08:09", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_time_format)
def test_time_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "time"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_date_time_format = [
    (r"2024-05-19T14:23:45Z", True),
    (r"2019-11-30T08:15:27+05:30", True),
    (r"2030-02-01T22:59:59-07:00", True),
    (r"2021-07-04T00:00:00.123456Z", True),
    (r"2022-12-31T23:45:12-03:00", True),
    (r"2024-12-31T23:45:60.123456Z", True),
    (r"2024-12-31T23:60:12.123456+05:30", False),
    (r"2024-13-15T14:30:00Z", False),
    (r"2023-02-2010:59:59Z", False),
    (r"2021-11-05T24:00:00+05:30", False),
    (r"2022-08-20T12:61:10-03:00", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_date_time_format)
def test_date_time_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "date-time"}
    check_schema_grammar_builds(schema)
    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_duration_format = [
    (r"P0Y", True),
    (r"P12M", True),
    (r"P345D", True),
    (r"P6789W", True),
    (r"P01234D", True),
    (r"PT9H", True),
    (r"PT87M", True),
    (r"PT654S", True),
    (r"P1Y23M456D", True),
    (r"P23M456D", True),
    (r"P1Y0M456D", True),
    (r"P1Y23M", True),
    (r"PT9H87M654S", True),
    (r"PT87M654S", True),
    (r"PT9H0M654S", True),
    (r"PT9H87M", True),
    (r"P1Y23M456DT9H87M654S", True),
    (r"P", False),
    (r"PD", False),
    (r"P1", False),
    (r"PT", False),
    (r"P1Y456D", False),
    (r"PT9H654S", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_duration_format)
def test_duration_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "duration"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_ipv6_format = [
    (r"0123:4567:890a:bced:fABC:DEF0:1234:5678", True),
    (r"::6666:6666:6666:6666:6666:6666", True),
    (r"::6666:6666:6666:6666:6666", True),
    (r"::6666:6666:6666:6666", True),
    (r"::6666:6666:6666", True),
    (r"::6666:6666", True),
    (r"::6666", True),
    (r"::", True),
    (r"8888:8888:8888:8888:8888:8888::", True),
    (r"8888:8888:8888:8888:8888::", True),
    (r"8888:8888:8888:8888::", True),
    (r"8888:8888:8888::", True),
    (r"8888:8888::", True),
    (r"8888::", True),
    (r"1111::2222", True),
    (r"1111:1111::2222", True),
    (r"1111::2222:2222", True),
    (r"1111:1111:1111::2222", True),
    (r"1111:1111::2222:2222", True),
    (r"1111::2222:2222:2222", True),
    (r"1111:1111:1111:1111::2222", True),
    (r"1111:1111:1111::2222:2222", True),
    (r"1111:1111::2222:2222:2222", True),
    (r"1111::2222:2222:2222:2222", True),
    (r"1111:1111:1111:1111:1111::2222", True),
    (r"1111:1111:1111:1111::2222:2222", True),
    (r"1111:1111:1111::2222:2222:2222", True),
    (r"1111:1111::2222:2222:2222:2222", True),
    (r"1111::2222:2222:2222:2222:2222", True),
    (r"1111:1111:1111:1111:1111:1111::2222", True),
    (r"1111:1111:1111:1111:1111::2222:2222", True),
    (r"1111:1111:1111:1111::2222:2222:2222", True),
    (r"1111:1111:1111::2222:2222:2222:2222", True),
    (r"1111:1111::2222:2222:2222:2222:2222", True),
    (r"1111::2222:2222:2222:2222:2222:2222", True),
    (r"2001:db8:3:4::192.0.2.33", True),
    (r"64:ff9b::192.0.2.33", True),
    (r"::ffff:0:255.255.255.255", True),
    (r"::111.111.222.222", True),
    (r":", False),
    (r":::", False),
    (r"::5555:5555:5555:5555:5555:5555:5555:5555", False),
    (r"5555::5555:5555:5555:5555:5555:5555:5555", False),
    (r"5555:5555::5555:5555:5555:5555:5555:5555", False),
    (r"5555:5555:5555::5555:5555:5555:5555:5555", False),
    (r"5555:5555:5555:5555::5555:5555:5555:5555", False),
    (r"5555:5555:5555:5555:5555::5555:5555:5555", False),
    (r"5555:5555:5555:5555:5555:5555::5555:5555", False),
    (r"5555:5555:5555:5555:5555:5555:5555::5555", False),
    (r"5555:5555:5555:5555:5555:5555:5555:5555::", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_ipv6_format)
def test_ipv6_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "ipv6"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_ipv4_format = [
    # (r"0.0.0.0", True),
    (r"00.00.00.00", True),
    (r"000.000.000.000", True),
    (r"255.255.255.255", True),
    (r"1", False),
    (r"1.", False),
    (r"1.1", False),
    (r"1.1.", False),
    (r"1.1.1", False),
    (r"1.1.1.", False),
    (r"0001.0001.0001.0001", False),
    (r"256.256.256.256", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_ipv4_format)
def test_ipv4_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "ipv4"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_hostname_format = [
    (r"0", True),
    (r"9", True),
    (r"a", True),
    (r"z", True),
    (r"www.github.com", True),
    (r"w-w-w.g-i-t-h-u-b.c-o-m", True),
    (r"ww-w.gi-th-ub.co-m", True),
    (r"w--ww.git---hub.co----m", True),
    (r".", False),
    (r"-", False),
    (r"-.", False),
    (r".-", False),
    (r"_", False),
    (r"a.", False),
    (r"-b", False),
    (r"c-", False),
    (r"d.-", False),
    (r"e-.", False),
    (r"-f.", False),
    (r"g-.h", False),
    (r"-i.j", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_hostname_format)
def test_hostname_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "hostname"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_uuid_format = [
    (r"00000000-0000-0000-0000-000000000000", True),
    (r"FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF", True),
    (r"01234567-89AB-CDEF-abcd-ef0123456789", True),
    (r"-", False),
    (r"----", False),
    (r"AAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA", False),
    (r"BBBBBBBB-BBB-BBBB-BBBB-BBBBBBBBBBBB", False),
    (r"CCCCCCCC-CCCC-CCC-CCCC-CCCCCCCCCCCC", False),
    (r"DDDDDDDD-DDDD-DDDD-DDD-DDDDDDDDDDDD", False),
    (r"EEEEEEEE-EEEE-EEEE-EEEE-EEEEEEEEEEE", False),
    (r"AAAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA", False),
    (r"BBBBBBBB-BBBBB-BBBB-BBBB-BBBBBBBBBBBB", False),
    (r"CCCCCCCC-CCCC-CCCCC-CCCC-CCCCCCCCCCCC", False),
    (r"DDDDDDDD-DDDD-DDDD-DDDDD-DDDDDDDDDDDD", False),
    (r"EEEEEEEE-EEEE-EEEE-EEEE-EEEEEEEEEEEEE", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_uuid_format)
def test_uuid_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "uuid"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_uri_format = [
    (r"aaa:?azAZ09-._~%Ff!$&'()*+,;=:@#azAZ09-._~%Aa!$&'()*+,;=:@", True),
    (r"z+.-:", True),
    (r"abc:", True),
    (r"abc:a", True),
    (r"abc:/", True),
    (r"abc:/a", True),
    (r"abc://", True),
    (r"abc://///////", True),
    (r"abc://azAZ09-._~%Ff!$&'()*+,;=:@", True),
    (r"abc://:", True),
    (r"abc://:0123", True),
    (r"abc://azAZ09-._~%Ff!$&'()*+,;=", True),
    (r"xyz:/a", True),
    (r"xyz:/azAZ09-._~%Ff!$&'()*+,;=:@", True),
    (r"aaa:?[#]", False),
    (r"abc://@@", False),
    (r"abc://::", False),
    (r"abc:/[]", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_uri_format)
def test_uri_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "uri"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_uri_reference_format = [
    (r"?azAZ09-._~%Ff!$&'()*+,;=:@#azAZ09-._~%Aa!$&'()*+,;=:@", True),
    (r"", True),
    (r"a", True),
    (r"/", True),
    (r"/a", True),
    (r"//", True),
    (r"/////////", True),
    (r"//azAZ09-._~%Ff!$&'()*+,;=:@", True),
    (r"//:", True),
    (r"//:0123", True),
    (r"//azAZ09-._~%Ff!$&'()*+,;=", True),
    (r"/a", True),
    (r"/azAZ09-._~%Ff!$&'()*+,;=:@", True),
    (r"?[#]", False),
    (r"//@@", False),
    (r"//::", False),
    (r"/[]", False),
    (r":", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_uri_reference_format)
def test_uri_reference_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "uri-reference"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_uri_template_format = [
    (r"", True),
    (r"!#$&()*+,-./09:;=?@AZ[]_az~%Ff", True),
    (r"{+a}{#a}{.a}{/a}{;a}{?a}{&a}{=a}{,a}{!a}{@a}{|a}", True),
    (r"{%Ff}", True),
    (r"{i.j.k}", True),
    (r"{a_b_c:1234}", True),
    (r"{x_y_z*}", True),
    (r'"', False),
    (r"'", False),
    (r"%", False),
    (r"<", False),
    (r">", False),
    (r"\\\\", False),
    (r"^", False),
    (r"`", False),
    (r"{", False),
    (r"|", False),
    (r"}", False),
    (r"{n.}", False),
    (r"{m:100001}", False),
    (r"%1", False),
    (r"%Gg", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_uri_template_format)
def test_uri_template_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "uri-template"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_json_pointer_format = [
    (r"/", True),
    (r"//", True),
    (r"/a/bc/def/ghij", True),
    (r"/~0/~1/", True),
    (r"abc", False),
    (r"/~", False),
    (r"/~2", False),
    (r"/\u007E", False),
    (r"/\uD800", False),
]


@pytest.mark.parametrize("instance, accepted", instance__accepted__test_json_pointer_format)
def test_json_pointer_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "json-pointer"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


instance__accepted__test_relative_json_pointer_format = [
    (r"0/", True),
    (r"123/a/bc/def/ghij", True),
    (r"45/~0/~1/", True),
    (r"6789#", True),
    (r"#", False),
    (r"abc", False),
    (r"/", False),
    (r"9/~2", False),
]


@pytest.mark.parametrize(
    "instance, accepted", instance__accepted__test_relative_json_pointer_format
)
def test_relative_json_pointer_format(instance: str, accepted: bool):
    schema = {"type": "string", "format": "relative-json-pointer"}

    check_schema_grammar_builds(schema)

    check_schema_with_instance(schema, '"' + instance + '"', is_accepted=accepted)


@pytest.mark.parametrize(
    "format_name, instance",
    [
        ("email", r'"\"\a\"@b"'),
        ("email", r'"\"\u\"@b"'),
        ("json-pointer", '"/\x01"'),
        ("json-pointer", '"/"a"'),
        ("json-pointer", r'"/\"'),
        ("relative-json-pointer", '"0/\x01"'),
    ],
)
def test_formats_reject_invalid_json_strings(format_name: str, instance: str):
    with pytest.raises(json.JSONDecodeError):
        json.loads(instance)
    grammar = xgr.Grammar.from_json_schema({"type": "string", "format": format_name})
    assert not _is_grammar_accept_string(grammar, instance)


@pytest.mark.parametrize(
    "format_name, value",
    [
        ("json-pointer", '/"'),
        ("json-pointer", "/\\"),
        ("relative-json-pointer", '0/"'),
        ("relative-json-pointer", "0/\\"),
    ],
)
def test_pointer_formats_accept_json_escapes(format_name: str, value: str):
    grammar = xgr.Grammar.from_json_schema({"type": "string", "format": format_name})
    assert _is_grammar_accept_string(grammar, json.dumps(value))


@pytest.mark.parametrize(
    "format_name, instance",
    [
        ("json-pointer", r'"/\u0001"'),
        ("json-pointer", r'"/\/"'),
        ("json-pointer", r'"/\n"'),
        ("relative-json-pointer", r'"0/\u0001"'),
    ],
)
def test_pointer_formats_accept_other_json_escapes(format_name: str, instance: str):
    json.loads(instance)
    grammar = xgr.Grammar.from_json_schema({"type": "string", "format": format_name})
    assert _is_grammar_accept_string(grammar, instance)


def test_min_max_length():
    schema = {"type": "string", "minLength": 1, "maxLength": 10}

    check_schema_grammar_builds(schema, any_whitespace=True)

    instance_accepted = '"abcdefghij"'
    instance_rejected = '"abcdefghijk"'

    check_schema_with_instance(schema, instance_accepted, any_whitespace=True)
    check_schema_with_instance(schema, instance_rejected, is_accepted=False, any_whitespace=True)


# --- pattern/format combined with minLength/maxLength (issue #749) ----------------------------
#
# GenerateString takes exactly one branch, so a pattern or a built-in format shadows the
# minLength/maxLength branch and the bounds are dropped. Composing them is not supported yet; the
# converter warns so the dropped bounds are at least observable. These tests pin down both halves:
# the warning fires for every shape that drops a bound, and for nothing else.


def _compile_and_capture(capfd, schema, json_format="json"):
    if json_format == "json":
        xgr.Grammar.from_json_schema(json.dumps(schema))
    else:
        _json_schema_to_ebnf(schema, json_format=json_format)
    captured = capfd.readouterr()
    return captured.err + captured.out


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string", "pattern": "^a+$", "maxLength": 2},
        {"type": "string", "pattern": "^a+$", "minLength": 1},
        {"type": "string", "pattern": "^a+$", "minLength": 1, "maxLength": 5},
        # A built-in format is compiled to a regex, so it shadows the bounds exactly like a pattern.
        {"type": "string", "format": "email", "maxLength": 10},
        {"type": "string", "format": "date", "minLength": 1},
    ],
)
def test_string_generative_with_length_warns(capfd, schema):
    output = _compile_and_capture(capfd, schema)
    assert "minLength/maxLength" in output, output


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string", "pattern": "^a+$"},
        {"type": "string", "format": "email"},
        {"type": "string", "minLength": 1, "maxLength": 10},
        # An unrecognized format is a plain annotation: it does not shadow the length branch, so
        # the bounds are still enforced and there is nothing to warn about.
        {"type": "string", "format": "not-a-builtin-format", "maxLength": 5},
        # minLength 0 is the default bound; nothing is dropped.
        {"type": "string", "pattern": "^a+$", "minLength": 0},
    ],
)
def test_string_without_the_combination_does_not_warn(capfd, schema):
    output = _compile_and_capture(capfd, schema)
    assert "minLength/maxLength" not in output, output


def test_string_generative_with_length_warns_for_xml_tool_calls(capfd):
    # XMLToolCallingConverter::GenerateString returns from its own pattern branch without calling
    # the base version, so a warning placed there would never reach XML tool calls.
    schema = {
        "type": "object",
        "properties": {"k": {"type": "string", "pattern": "^[a-z]+$", "maxLength": 3}},
        "required": ["k"],
    }
    output = _compile_and_capture(capfd, schema, json_format="qwen_xml")
    assert "minLength/maxLength" in output, output


def test_string_pattern_with_length_still_ignores_the_bound(capfd):
    # The warning does not change the grammar: this documents the behavior it warns about, so the
    # day the bounds are actually composed this test fails and has to be updated deliberately.
    bounded = {"type": "string", "pattern": "^[a-z]+$", "maxLength": 3}
    unbounded = {"type": "string", "pattern": "^[a-z]+$"}
    grammar = xgr.Grammar.from_json_schema(json.dumps(bounded))
    capfd.readouterr()
    assert str(grammar) == str(xgr.Grammar.from_json_schema(json.dumps(unbounded)))
    assert _is_grammar_accept_string(grammar, '"abcd"')


# --- unrecognized string formats (issue #967) -----------------------------------------------------
#
# Only the built-in formats compile to a regex. Any other format is an annotation the converter
# cannot enforce, so the string is generated as if the keyword were absent; the converter warns so
# that is observable instead of silent.


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string", "format": "non_existing_format"},
        # A format real schema generators emit that is not built in (pydantic's SecretStr).
        {"type": "string", "format": "password"},
        # A pattern still constrains the string; only the format is dropped.
        {"type": "string", "format": "non_existing_format", "pattern": "^[a-z]+$"},
        {"type": "string", "format": "non_existing_format", "maxLength": 5},
    ],
)
def test_string_unknown_format_warns(capfd, schema):
    output = _compile_and_capture(capfd, schema)
    assert f'format "{schema["format"]}" is not supported' in output, output


@pytest.mark.parametrize("fmt", ["email", "date", "date-time", "uuid", "uri"])
def test_string_builtin_format_does_not_warn(capfd, fmt):
    output = _compile_and_capture(capfd, {"type": "string", "format": fmt})
    assert "is not supported" not in output, output


def test_string_unknown_format_warns_for_xml_tool_calls(capfd):
    schema = {
        "type": "object",
        "properties": {"k": {"type": "string", "format": "non_existing_format"}},
        "required": ["k"],
    }
    output = _compile_and_capture(capfd, schema, json_format="qwen_xml")
    assert 'format "non_existing_format" is not supported' in output, output


def test_string_unknown_format_still_ignores_the_format(capfd):
    # The warning does not change the grammar: an unknown format accepts what a plain string does,
    # so the day such a format is enforced this test fails and is updated deliberately.
    annotated = {"type": "string", "format": "non_existing_format"}
    grammar = xgr.Grammar.from_json_schema(json.dumps(annotated))
    plain = xgr.Grammar.from_json_schema(json.dumps({"type": "string"}))
    capfd.readouterr()
    for instance in ['"hello"', '""', '"a \\"quoted\\" word"', '"\\u00e9"', "1", "null"]:
        assert _is_grammar_accept_string(grammar, instance) == _is_grammar_accept_string(
            plain, instance
        ), instance
    assert _is_grammar_accept_string(grammar, '"hello"')


def test_type_array():
    schema = {
        "type": ["integer", "string"],
        "minLength": 1,
        "maxLength": 10,
        "minimum": 1,
        "maximum": 10,
    }

    check_schema_grammar_builds(schema, any_whitespace=True)

    instance_accepted = "1"
    instance_accepted_2 = '"1234567890"'
    instance_rejected = "11"
    instance_rejected_2 = '"12345678901"'

    check_schema_with_instance(schema, instance_accepted, any_whitespace=True)
    check_schema_with_instance(schema, instance_accepted_2, any_whitespace=True)
    check_schema_with_instance(schema, instance_rejected, is_accepted=False, any_whitespace=True)
    check_schema_with_instance(schema, instance_rejected_2, is_accepted=False, any_whitespace=True)


def test_type_array_empty():
    schema = {"type": []}

    check_schema_grammar_builds(schema, any_whitespace=True)


def test_empty_array():
    schema = {"items": {"type": "string"}, "type": "array"}

    check_schema_grammar_builds(schema, any_whitespace=True)

    instance_accepted = "[]"
    instance_accepted_2 = '["a"]'

    check_schema_with_instance(schema, instance_accepted, any_whitespace=True)
    check_schema_with_instance(schema, instance_accepted_2, any_whitespace=True)


def test_empty_object():
    schema = {"properties": {"name": {"type": "string"}}, "type": "object"}

    check_schema_grammar_builds(schema, any_whitespace=True)

    instance_accepted = "{}"
    instance_accepted_2 = '{"name": "test"}'

    check_schema_with_instance(schema, instance_accepted, any_whitespace=True)
    check_schema_with_instance(schema, instance_accepted_2, any_whitespace=True)


def test_primitive_type_string():
    schema = {"type": "string"}

    check_schema_grammar_builds(schema, any_whitespace=True)

    instance_accepted = '"test"'
    instance_rejected = "123"

    check_schema_with_instance(schema, instance_accepted, any_whitespace=True)
    check_schema_with_instance(schema, instance_rejected, is_accepted=False, any_whitespace=True)


def test_primitive_type_object():
    schema = {"type": "object"}

    check_schema_grammar_builds(schema, any_whitespace=True)

    instance_accepted = '{"name": "test"}'
    instance_rejected = '"test"'

    check_schema_with_instance(schema, instance_accepted, any_whitespace=True)
    check_schema_with_instance(schema, instance_rejected, is_accepted=False, any_whitespace=True)


def test_generate_float_regex():
    assert (
        _generate_float_regex(1.0, 5.0)
        == r"^(1\.[1-9]\d{0,5}|1\.0[1-9]\d{0,4}|1\.00[1-9]\d{0,3}|1\.000[1-9]\d{0,2}|1\.0000[1-9]\d{0,1}|1\.00000[1-9]|1\.0{1,6}|1|(([2-4]))(\.\d{1,6})?|5\.0{1,6}|5)$"
    )

    assert (
        _generate_float_regex(1.5, 5.75)
        == r"^(1\.[6-9]\d{0,5}|1\.5[1-9]\d{0,4}|1\.50[1-9]\d{0,3}|1\.500[1-9]\d{0,2}|1\.5000[1-9]\d{0,1}|1\.50000[1-9]|1\.50{0,5}|(([2-4]))(\.\d{1,6})?|5\.[0-6]\d{0,5}|5\.7[0-4]\d{0,4}|5\.0{1,6}|5\.70{0,5}|5\.750{0,4}|5)$"
    )

    assert (
        _generate_float_regex(-3.14, 2.71828)
        == r"^(-0\.[1-9]\d{0,5}|-0\.0[1-9]\d{0,4}|-0\.00[1-9]\d{0,3}|-0\.000[1-9]\d{0,2}|-0\.0000[1-9]\d{0,1}|-0\.00000[1-9]|-(([1-2]))(\.\d{1,6})?|-3\.0\d{0,5}|-3\.1[0-3]\d{0,4}|-3\.0{1,6}|-3\.10{0,5}|-3\.140{0,4}|-3|0(\.0{1,6})?|-0(\.0{1,6})|0\.[1-9]\d{0,5}|0\.0[1-9]\d{0,4}|0\.00[1-9]\d{0,3}|0\.000[1-9]\d{0,2}|0\.0000[1-9]\d{0,1}|0\.00000[1-9]|((1))(\.\d{1,6})?|2\.[0-6]\d{0,5}|2\.70\d{0,4}|2\.71[0-7]\d{0,3}|2\.718[0-1]\d{0,2}|2\.7182[0-7]\d{0,1}|2\.0{1,6}|2\.70{0,5}|2\.710{0,4}|2\.7180{0,3}|2\.71820{0,2}|2\.718280{0,1}|2)$"
    )

    assert (
        _generate_float_regex(0.5, None)
        == r"^(0\.[6-9]\d{0,5}|0\.5[1-9]\d{0,4}|0\.50[1-9]\d{0,3}|0\.500[1-9]\d{0,2}|0\.5000[1-9]\d{0,1}|0\.50000[1-9]|0\.50{0,5}|([1-9]|[1-9]\d{1,})(\.\d{1,6})?)$"
    )

    assert (
        _generate_float_regex(None, -1.5)
        == r"^(-1\.[6-9]\d{0,5}|-1\.5[1-9]\d{0,4}|-1\.50[1-9]\d{0,3}|-1\.500[1-9]\d{0,2}|-1\.5000[1-9]\d{0,1}|-1\.50000[1-9]|-1\.50{0,5}|-([2-9]|[1-9]\d{1,})(\.\d{1,6})?)$"
    )

    assert _generate_float_regex(None, None) == r"^-?\d+(\.\d{1,6})?$"

    assert _generate_float_regex(3.14159, 3.14159) == r"^(3\.141590{0,1})$"

    assert _generate_float_regex(10.5, 2.5) == r"^()$"

    assert _generate_float_regex(5.123456, 5.123457) == r"^(5\.123456|5\.123457)$"

    assert (
        _generate_float_regex(-0.000001, 0.000001)
        == r"^(-0\.000001|0(\.0{1,6})?|-0(\.0{1,6})|0\.000001)$"
    )

    # exclusive bounds drop the boundary value itself
    assert (
        _generate_float_regex(0, None, exclusive_start=True)
        == r"^(0\.[1-9]\d{0,5}|0\.0[1-9]\d{0,4}|0\.00[1-9]\d{0,3}|0\.000[1-9]\d{0,2}|0\.0000[1-9]\d{0,1}|0\.00000[1-9]|([1-9]|[1-9]\d{1,})(\.\d{1,6})?)$"
    )
    assert _generate_float_regex(0, None) == (
        r"^(0(\.0{1,6})?|0\.[1-9]\d{0,5}|0\.0[1-9]\d{0,4}|0\.00[1-9]\d{0,3}|0\.000[1-9]\d{0,2}|0\.0000[1-9]\d{0,1}|0\.00000[1-9]|([1-9]|[1-9]\d{1,})(\.\d{1,6})?)$"
    )
    assert _generate_float_regex(2.5, 2.5, exclusive_end=True) == r"^()$"


def test_generate_float_regex_cross_zero_accepts_negative_zero_decimal():
    regex = re.compile(_generate_float_regex(-4.0, 4.0))
    for value in ("-0.1", "-0.5", "-0.999999"):
        assert regex.fullmatch(value) is not None
    # negative zero written with an all-zero fraction denotes 0, which is in range
    for value in ("-0.0", "-0.000000"):
        assert regex.fullmatch(value) is not None
    assert regex.fullmatch("-0") is None
    assert regex.fullmatch("-4.1") is None
    assert regex.fullmatch("4.1") is None

    near_zero_regex = re.compile(_generate_float_regex(-0.5, 0.5))
    assert near_zero_regex.fullmatch("-0.1") is not None
    assert near_zero_regex.fullmatch("-0.5") is not None
    assert near_zero_regex.fullmatch("-0.9") is None

    schema = {"type": "number", "minimum": -4.0, "maximum": 4.0}
    check_schema_with_instance(schema, "-0.5")
    check_schema_with_instance(schema, "-0.1")
    check_schema_with_instance(schema, "-4.1", is_accepted=False)
    check_schema_with_instance(schema, "4.1", is_accepted=False)

    near_zero_schema = {"type": "number", "minimum": -0.5, "maximum": 0.5}
    check_schema_with_instance(near_zero_schema, "-0.1")
    check_schema_with_instance(near_zero_schema, "-0.5")
    check_schema_with_instance(near_zero_schema, "-0.9", is_accepted=False)


def test_generate_float_regex_one_sided_integer_boundaries():
    minimum_regex = re.compile(_generate_float_regex(4.0, None))
    assert minimum_regex.fullmatch("4.1") is not None
    assert minimum_regex.fullmatch("4.999999") is not None
    assert minimum_regex.fullmatch("3.999999") is None

    maximum_regex = re.compile(_generate_float_regex(None, -4.0))
    assert maximum_regex.fullmatch("-4.1") is not None
    assert maximum_regex.fullmatch("-4.999999") is not None
    assert maximum_regex.fullmatch("-3.999999") is None

    check_schema_with_instance({"type": "number", "minimum": 4.0}, "4.1")
    check_schema_with_instance({"type": "number", "minimum": 4.0}, "3.9", is_accepted=False)
    check_schema_with_instance({"type": "number", "maximum": -4.0}, "-4.1")
    check_schema_with_instance({"type": "number", "maximum": -4.0}, "-3.9", is_accepted=False)


def test_generate_float_regex_fractional_upper_bound_includes_floor_integer():
    positive_regex = re.compile(_generate_float_regex(1.5, 5.75))
    assert positive_regex.fullmatch("5") is not None
    assert positive_regex.fullmatch("5.75") is not None
    assert positive_regex.fullmatch("6") is None

    negative_regex = re.compile(_generate_float_regex(None, -1.5))
    assert negative_regex.fullmatch("-2") is not None
    assert negative_regex.fullmatch("-2.0") is not None
    assert negative_regex.fullmatch("-1") is None

    mixed_regex = re.compile(_generate_float_regex(-3.14, 2.71828))
    assert mixed_regex.fullmatch("2") is not None
    assert mixed_regex.fullmatch("2.71828") is not None
    assert mixed_regex.fullmatch("3") is None


def test_float_minimum_no_wildcard_in_grammar():
    """Float minimum/maximum boundary values should not produce regex wildcard in grammar."""
    schema = '{"type":"number","minimum":0.5}'
    grammar = xgr.Grammar.from_json_schema(schema)
    grammar_str = str(grammar)
    # The root rule should use literal "." not wildcard [\0-\U0010ffff]
    for line in grammar_str.split("\n"):
        if line.startswith("root"):
            assert "[\\0-\\U0010ffff]" not in line, f"Wildcard found in: {line}"

    schema2 = '{"type":"number","maximum":9.5}'
    grammar2 = xgr.Grammar.from_json_schema(schema2)
    for line in str(grammar2).split("\n"):
        if line.startswith("root"):
            assert "[\\0-\\U0010ffff]" not in line, f"Wildcard found in: {line}"

    schema3 = '{"type":"number","minimum":0.5,"maximum":9.5}'
    grammar3 = xgr.Grammar.from_json_schema(schema3)
    for line in str(grammar3).split("\n"):
        if line.startswith("root"):
            assert "[\\0-\\U0010ffff]" not in line, f"Wildcard found in: {line}"


number_range_instances = [
    # exclusiveMinimum with an integer-valued bound: (0, 1) must be representable, bound rejected
    ({"type": "number", "exclusiveMinimum": 0}, "0.1", True),
    ({"type": "number", "exclusiveMinimum": 0}, "0", False),
    ({"type": "number", "minimum": 0}, "0", True),
    ({"type": "number", "minimum": 0}, "-0.5", False),
    # minimum above 1
    ({"type": "number", "minimum": 2}, "1.5", False),
    ({"type": "number", "minimum": 2}, "2", True),
    # upper bounds
    ({"type": "number", "exclusiveMaximum": 1}, "1", False),
    ({"type": "number", "exclusiveMaximum": 1}, "0.99", True),
    ({"type": "number", "maximum": -2}, "-1.5", False),
    ({"type": "number", "maximum": -2}, "-2", True),
    # both bounds: a value above the maximum must be rejected
    ({"type": "number", "minimum": 1, "maximum": 5}, "5.7", False),
    ({"type": "number", "minimum": 1, "maximum": 5}, "5", True),
    ({"type": "number", "exclusiveMinimum": 1, "exclusiveMaximum": 5}, "1", False),
    ({"type": "number", "minimum": 0.1, "maximum": 0.3}, "0.2", True),
    ({"type": "number", "minimum": 0.1, "maximum": 0.3}, "0.35", False),
    # multi-digit integer part must not leak (regression: 159.5 over-accepted)
    ({"type": "number", "minimum": 140, "maximum": 159}, "159", True),
    ({"type": "number", "minimum": 140, "maximum": 159}, "159.5", False),
    ({"type": "number", "minimum": 140, "maximum": 159}, "149.5", True),
    # fractional-bound boundaries earlier patch-style generators got wrong
    ({"type": "number", "minimum": -3.14, "maximum": 2.71828}, "-3.9", False),
    ({"type": "number", "minimum": 0.1, "maximum": 0.5}, "0.2", True),
    ({"type": "number", "minimum": -0.5, "maximum": 0.5}, "-0.9", False),
    # an integer-valued bound must admit/reject fractions on the correct side
    ({"type": "number", "minimum": 4.0}, "4.1", True),
    ({"type": "number", "minimum": 4.0}, "3.9", False),
    ({"type": "number", "maximum": -4.0}, "-4.1", True),
    # both minimum and exclusiveMinimum: the stricter bound wins
    ({"type": "number", "minimum": 5, "exclusiveMinimum": 3}, "4", False),
    ({"type": "number", "minimum": 3, "exclusiveMinimum": 3}, "3", False),
    ({"type": "number", "maximum": 3, "exclusiveMaximum": 3}, "3", False),
    # mixed inclusive/exclusive
    ({"type": "number", "minimum": 2, "exclusiveMaximum": 5}, "5", False),
    ({"type": "number", "exclusiveMinimum": 2, "maximum": 5}, "2", False),
    # single-value range
    ({"type": "number", "minimum": 5, "maximum": 5}, "5", True),
    ({"type": "number", "minimum": 5, "maximum": 5}, "5.000001", False),
    # negative exclusive
    ({"type": "number", "exclusiveMinimum": -5.5}, "-5.5", False),
    ({"type": "number", "exclusiveMinimum": -5.5}, "-5.499999", True),
    # bounds with more fraction digits than the 6-digit precision must round
    # toward the feasible region (upper rounds down, lower rounds up) so no
    # out-of-range value leaks in
    ({"type": "number", "maximum": 0.9999999}, "1", False),
    ({"type": "number", "maximum": 0.9999999}, "0.999999", True),
    ({"type": "number", "maximum": 4.9999996}, "5", False),
    ({"type": "number", "maximum": 0.0000006}, "0.000001", False),
    ({"type": "number", "maximum": 0.0000006}, "0", True),
    ({"type": "number", "minimum": 1.0000004}, "1", False),
    ({"type": "number", "minimum": 1.0000004}, "1.000001", True),
    ({"type": "number", "minimum": 5, "exclusiveMaximum": 5.0000001}, "5", True),
    # both bounds collapse onto the same grid point but the value is in range
    ({"type": "number", "minimum": 1, "exclusiveMaximum": 1.0000004}, "1", True),
    ({"type": "number", "exclusiveMinimum": 0.9999999, "maximum": 1}, "1", True),
    # large-magnitude bounds (>= 1e18) must not be clamped to ~1e18
    ({"type": "number", "minimum": 5e18}, "1000000000000000000", False),
    ({"type": "number", "minimum": 5e18}, "6000000000000000000", True),
    ({"type": "number", "maximum": 1e19}, "5000000000000000000", True),
]


@pytest.mark.parametrize("schema, instance, accepted", number_range_instances)
def test_number_range_value_acceptance(schema, instance, accepted):
    check_schema_with_instance(schema, instance, is_accepted=accepted)


unsatisfiable_range_schemas = [
    # minimum greater than maximum
    {"type": "number", "minimum": 10, "maximum": 5},
    {"type": "integer", "minimum": 10, "maximum": 5},
    # min == max but the single candidate value is excluded by an exclusive bound
    {"type": "number", "exclusiveMinimum": 5, "exclusiveMaximum": 5},
    {"type": "number", "minimum": 5, "exclusiveMaximum": 5},
    {"type": "number", "exclusiveMinimum": 5, "maximum": 5},
    {"type": "number", "minimum": 5.5, "exclusiveMaximum": 5.5},
    {"type": "number", "minimum": 5, "exclusiveMinimum": 5, "maximum": 5},
    {"type": "integer", "exclusiveMinimum": 5, "exclusiveMaximum": 6},
    {"type": "integer", "minimum": 5, "exclusiveMaximum": 5},
]


@pytest.mark.parametrize("schema", unsatisfiable_range_schemas)
def test_unsatisfiable_range_raises(schema):
    """An impossible numeric range must be rejected at build time."""
    with pytest.raises(RuntimeError):
        xgr.Grammar.from_json_schema(json.dumps(schema))


integer_range_instances = [
    # minimum above 1: single-digit integers below the bound must be rejected
    ({"type": "integer", "minimum": 2}, "1", False),
    ({"type": "integer", "minimum": 2}, "2", True),
    ({"type": "integer", "exclusiveMinimum": 2}, "2", False),
    ({"type": "integer", "exclusiveMinimum": 2}, "3", True),
    # negative maximum / negative minimum
    ({"type": "integer", "maximum": -2}, "-1", False),
    ({"type": "integer", "maximum": -2}, "-2", True),
    ({"type": "integer", "minimum": -5}, "-6", False),
    ({"type": "integer", "minimum": -5}, "-5", True),
    # multi-digit two-sided: a value above max sharing the lower bound's digits must be rejected
    ({"type": "integer", "minimum": 100, "maximum": 110}, "110", True),
    ({"type": "integer", "minimum": 100, "maximum": 110}, "111", False),
    # negative multi-digit maximum (regression: -11..-99 were dropped / over-accepted)
    ({"type": "integer", "maximum": -10}, "-11", True),
    ({"type": "integer", "maximum": -50}, "-49", False),
    ({"type": "integer", "maximum": -50}, "-51", True),
    # multi-digit positive minimum
    ({"type": "integer", "minimum": 100}, "99", False),
    ({"type": "integer", "minimum": 100}, "100", True),
    # int64 boundaries: negating INT64_MIN must not overflow
    (
        {"type": "integer", "minimum": -9223372036854775808, "maximum": 0},
        "-9223372036854775808",
        True,
    ),
    (
        {"type": "integer", "minimum": 0, "maximum": 9223372036854775807},
        "9223372036854775807",
        True,
    ),
    (
        {"type": "integer", "minimum": 0, "maximum": 9223372036854775807},
        "9223372036854775808",
        False,
    ),
    # both minimum and exclusiveMinimum: the stricter bound wins (regression: inclusive min discarded)
    ({"type": "integer", "minimum": 5, "exclusiveMinimum": 3}, "4", False),
    ({"type": "integer", "minimum": 5, "exclusiveMinimum": 3}, "5", True),
    ({"type": "integer", "maximum": 3, "exclusiveMaximum": 5}, "4", False),
    # single-value range
    ({"type": "integer", "minimum": 5, "maximum": 5}, "5", True),
    ({"type": "integer", "minimum": 5, "maximum": 5}, "4", False),
    # exclusive at a multi-digit boundary
    ({"type": "integer", "exclusiveMinimum": 99}, "99", False),
    ({"type": "integer", "exclusiveMinimum": 99}, "100", True),
]


@pytest.mark.parametrize("schema, instance, accepted", integer_range_instances)
def test_integer_range_value_acceptance(schema, instance, accepted):
    check_schema_with_instance(schema, instance, is_accepted=accepted)


number_range_sweep_bounds = [
    {"minimum": 0},
    {"exclusiveMinimum": 0},
    {"maximum": 0},
    {"exclusiveMaximum": 0},
    {"minimum": 2},
    {"exclusiveMinimum": 2},
    {"minimum": -2},
    {"maximum": 5},
    {"minimum": 0.5},
    {"exclusiveMinimum": 0.5},
    {"maximum": 0.5},
    {"exclusiveMaximum": 0.5},
    {"minimum": 99.5},
    {"maximum": -2.25},
    {"minimum": 1, "maximum": 5},
    {"exclusiveMinimum": 1, "exclusiveMaximum": 5},
    {"minimum": -1.5, "maximum": 1.5},
    {"minimum": 0.1, "maximum": 0.3},
    {"minimum": -5.5, "maximum": -2.25},
    {"minimum": 9, "maximum": 31},
    {"minimum": 5.123456, "maximum": 5.123457},
    # multi-digit integer parts: stress the integer "middle" reuse
    {"minimum": 140, "maximum": 159},
    {"minimum": 100, "maximum": 110},
    {"minimum": -159, "maximum": -140},
    {"minimum": -110, "maximum": -100},
    {"minimum": 99, "maximum": 101},
    {"minimum": 12.5, "maximum": 130.25},
    {"exclusiveMinimum": 100, "exclusiveMaximum": 110},
    {"maximum": -10.5},
    {"minimum": 1000.5},
    {"minimum": -120, "maximum": 120},
    # fractional bounds with non-trivial boundary fractions on both sides
    {"minimum": -3.14, "maximum": 2.71828},
    {"minimum": 0.1, "maximum": 0.5},
    {"minimum": -0.5, "maximum": 0.5},
    {"minimum": 4.0},
    {"maximum": -4.0},
    {"minimum": -4, "maximum": 4},
    {"minimum": 5, "exclusiveMinimum": 3},
    {"maximum": 3, "exclusiveMaximum": 5},
    {"minimum": 1, "exclusiveMinimum": 2, "maximum": 9, "exclusiveMaximum": 8},
]


@pytest.mark.parametrize("bounds", number_range_sweep_bounds)
def test_number_range_acceptance_sweep(bounds):
    """The grammar for a range-constrained number must agree with plain float
    comparison for every candidate value around the bounds (limited to 6
    fractional digits, the converter's precision)."""

    def in_range(value: float) -> bool:
        if "minimum" in bounds and not value >= bounds["minimum"]:
            return False
        if "exclusiveMinimum" in bounds and not value > bounds["exclusiveMinimum"]:
            return False
        if "maximum" in bounds and not value <= bounds["maximum"]:
            return False
        if "exclusiveMaximum" in bounds and not value < bounds["exclusiveMaximum"]:
            return False
        return True

    candidates = {0.0, 1.0, -1.0, 0.5, -0.5, 10.0, -10.0, 100.0, -100.0}
    for bound in bounds.values():
        # Larger deltas reach the multi-digit interior on the unbounded side of
        # one-sided ranges (where the dense floor-loop below cannot help).
        for delta in (0.0, 0.000001, 0.1, 0.5, 1.0, 2.0, 10.0, 37.0, 123.5, 1234.0):
            candidates.add(bound + delta)
            candidates.add(bound - delta)
    # Densely cover the interior of bounded ranges so multi-digit integer parts
    # (the integer "middle" of the float range) are exercised, not just the
    # immediate neighbourhood of each bound.
    numeric = list(bounds.values())
    lo_i = int(min(numeric)) - 3
    hi_i = int(max(numeric)) + 3
    if hi_i - lo_i <= 400:
        for k in range(lo_i, hi_i + 1):
            candidates.add(float(k))
            candidates.add(k + 0.5)

    grammar = xgr.Grammar.from_json_schema(json.dumps({"type": "number", **bounds}))
    for value in sorted(candidates):
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        if text in ("", "-0"):
            text = "0"
        value = float(text)
        accepted = _is_grammar_accept_string(grammar, text)
        assert accepted == in_range(value), (
            f"bounds={bounds} value={text}: grammar "
            f"{'accepted' if accepted else 'rejected'}, float comparison says "
            f"{'in range' if in_range(value) else 'out of range'}"
        )


integer_range_sweep_bounds = [
    {"minimum": 2},
    {"exclusiveMinimum": 2},
    {"maximum": -2},
    {"minimum": -5},
    {"minimum": 100},
    {"maximum": -10},
    {"maximum": -50},
    {"maximum": -99},
    {"maximum": -100},
    {"minimum": 100, "maximum": 110},
    {"minimum": 0, "maximum": 9},
    {"minimum": 78, "maximum": 1278},
    {"minimum": -120, "maximum": 120},
    {"minimum": -1999, "maximum": -100},
    {"minimum": 5, "maximum": 100},
    {"minimum": 999, "maximum": 1001},
    {"minimum": 95, "maximum": 105},
    {"minimum": -10, "maximum": -5},
    {"exclusiveMinimum": 9, "exclusiveMaximum": 31},
    {"minimum": 12345, "maximum": 54321},
    {"minimum": 10000000000},
    {"minimum": 5, "exclusiveMinimum": 3},
    {"maximum": 3, "exclusiveMaximum": 5},
    {"minimum": 1, "exclusiveMinimum": 2, "maximum": 9, "exclusiveMaximum": 8},
]


@pytest.mark.parametrize("bounds", integer_range_sweep_bounds)
def test_integer_range_acceptance_sweep(bounds):
    """The grammar for a range-constrained integer must agree with plain integer
    comparison for every candidate value around the bounds."""

    def in_range(value: int) -> bool:
        if "minimum" in bounds and not value >= bounds["minimum"]:
            return False
        if "exclusiveMinimum" in bounds and not value > bounds["exclusiveMinimum"]:
            return False
        if "maximum" in bounds and not value <= bounds["maximum"]:
            return False
        if "exclusiveMaximum" in bounds and not value < bounds["exclusiveMaximum"]:
            return False
        return True

    candidates = set(range(-30, 31))
    for bound in bounds.values():
        for delta in range(-12, 13):
            candidates.add(bound + delta)
        candidates |= {bound * 10, bound * 100, -bound}
    candidates |= {0, 999, 1000, 1001, -999, -1000, -1001, 12344, 12345, 54321, 54322}

    grammar = xgr.Grammar.from_json_schema(json.dumps({"type": "integer", **bounds}))
    for value in sorted(candidates):
        text = str(value)
        accepted = _is_grammar_accept_string(grammar, text)
        assert accepted == in_range(value), (
            f"bounds={bounds} value={text}: grammar "
            f"{'accepted' if accepted else 'rejected'}, integer comparison says "
            f"{'in range' if in_range(value) else 'out of range'}"
        )


def test_limited_whitespace_cnt():
    expected_grammar = r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9])) (=(basic_string_sub))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=(basic_string_sub_4 [,}\]:]))
basic_string ::= (("\"" basic_string_sub)) (=(basic_string_sub_4 "}"))
root ::= (("{" basic_string_sub_4 "\"key\"" basic_string_sub_4 ":" basic_string_sub_4 basic_string basic_string_sub_4 "}"))
basic_string_sub_2 ::= ("" | ([ \n\r\t] basic_string_sub_3))
basic_string_sub_3 ::= ("" | ([ \n\r\t]))
basic_string_sub_4 ::= ((basic_string_sub_2))
"""
    schema = {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}
    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=True, max_whitespace_cnt=2)
    grammar = GrammarFunctor.grammar_optimizer(grammar)
    assert grammar is not None
    assert str(grammar) == expected_grammar
    assert _is_grammar_accept_string(grammar, '{  "key"  :  "value"  }')
    assert _is_grammar_accept_string(grammar, '{"key":"value"}')
    assert _is_grammar_accept_string(grammar, '{\r\n"key"\r:\t"value"\n\r}')
    assert not _is_grammar_accept_string(grammar, '{   "key"  :  "value"   }')
    assert not _is_grammar_accept_string(grammar, '{    "key"  :  "value"    }')
    assert not _is_grammar_accept_string(grammar, '{\r\n\r"key":"value"}')


def test_limited_whitespace_compile():
    expected_grammar = r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9])) (=(basic_string_sub))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=(basic_string_sub_4 [,}\]:]))
basic_string ::= (("\"" basic_string_sub)) (=(basic_string_sub_4 "}"))
root ::= (("{" basic_string_sub_4 "\"key\"" basic_string_sub_4 ":" basic_string_sub_4 basic_string basic_string_sub_4 "}"))
basic_string_sub_2 ::= ("" | ([ \n\r\t] basic_string_sub_3))
basic_string_sub_3 ::= ("" | ([ \n\r\t]))
basic_string_sub_4 ::= ((basic_string_sub_2))
"""
    schema = {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}
    tokenizer_info = xgr.TokenizerInfo([])
    compiler = xgr.GrammarCompiler(tokenizer_info)
    compiled_grammar = compiler.compile_json_schema(
        schema, any_whitespace=True, max_whitespace_cnt=2
    )
    assert compiled_grammar is not None
    grammar = compiled_grammar.grammar
    assert str(grammar) == expected_grammar, str(grammar)
    assert grammar is not None
    assert _is_grammar_accept_string(grammar, '{  "key"  :  "value"  }')
    assert _is_grammar_accept_string(grammar, '{"key":"value"}')
    assert _is_grammar_accept_string(grammar, '{\r\n"key"\r:\t"value"\n\r}')
    assert not _is_grammar_accept_string(grammar, '{   "key"  :  "value"   }')
    assert not _is_grammar_accept_string(grammar, '{    "key"  :  "value"    }')
    assert not _is_grammar_accept_string(grammar, '{\r\n\r"key":"value"}')


def test_utf8_in_enum():
    schema = {"type": "string", "enum": ["こんにちは", "😊", "你好", "hello", "\n"]}
    grammar = xgr.Grammar.from_json_schema(schema)
    assert _is_grammar_accept_string(grammar, '"こんにちは"')
    assert _is_grammar_accept_string(grammar, '"😊"')
    assert _is_grammar_accept_string(grammar, '"你好"')
    assert _is_grammar_accept_string(grammar, '"hello"')
    assert _is_grammar_accept_string(grammar, '"\\n"')


def test_utf8_string_in_const():
    schema = {"const": "常数constじょうすう\n\r\t"}
    grammar = xgr.Grammar.from_json_schema(schema)
    assert _is_grammar_accept_string(grammar, '"常数constじょうすう\\n\\r\\t"')


def test_control_char_in_property_key():
    vocab = [bytes([i]) for i in range(256)]
    metadata = json.dumps(
        {
            "vocab_type": 0,
            "vocab_size": 256,
            "prepend_space_in_tokenization": False,
            "add_prefix_space": False,
            "stop_token_ids": [0],
        }
    )
    tokenizer_info = xgr.TokenizerInfo.from_vocab_and_metadata(vocab, metadata)
    schema = {
        "type": "object",
        "properties": {"key\x01ctrl": {"type": "string"}},
        "required": ["key\x01ctrl"],
    }

    compiler = xgr.GrammarCompiler(tokenizer_info)
    grammar = compiler.compile_json_schema(json.dumps(schema))

    matcher = xgr.GrammarMatcher(grammar)
    for token_id in b'{"key':
        assert matcher.accept_token(token_id)
    assert not matcher.accept_token(1)

    matcher = xgr.GrammarMatcher(grammar)
    for token_id in b'{"key':
        assert matcher.accept_token(token_id)
    assert matcher.accept_token(ord("\\"))


def test_utf8_object_array_in_enum():
    schema = {
        "type": ["object", "array"],
        "enum": [
            {"key": "こんにちは"},
            {"key": "😊"},
            {"key": "你好"},
            {"key": "hello"},
            {"key": "\n"},
            [123, "こんにちは", "😊", "你好", "hello", "\n"],
        ],
    }
    grammar = xgr.Grammar.from_json_schema(schema)
    assert _is_grammar_accept_string(grammar, '{"key":"こんにちは"}')
    assert _is_grammar_accept_string(grammar, '{"key":"😊"}')
    assert _is_grammar_accept_string(grammar, '{"key":"你好"}')
    assert _is_grammar_accept_string(grammar, '{"key":"hello"}')
    assert _is_grammar_accept_string(grammar, '{"key":"\\n"}')
    assert _is_grammar_accept_string(grammar, '[123,"こんにちは","😊","你好","hello","\\n"]')


def test_utf8_object_const():
    schema = {"type": "object", "const": {"key": "こんにちは常数constじょうすう\n\r\t"}}
    grammar = xgr.Grammar.from_json_schema(schema)
    assert _is_grammar_accept_string(grammar, '{"key":"こんにちは常数constじょうすう\\n\\r\\t"}')


def test_utf8_array_const():
    schema = {"type": "array", "const": ["こんにちは", "😊", "你好", "hello", "\n"]}
    grammar = xgr.Grammar.from_json_schema(schema)
    assert _is_grammar_accept_string(grammar, '["こんにちは","😊","你好","hello","\\n"]')


def test_pattern_properties_with_properties():
    """Regression test for #487: patternProperties + properties should not ignore properties."""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "grade": {"type": "string"}},
        "required": ["name", "grade"],
        "patternProperties": {"^grade$": {"type": "string"}},
    }

    check_schema_with_instance(schema, {"name": "John", "grade": "B"}, any_whitespace=False)
    check_schema_with_instance(schema, {"grade": "B"}, is_accepted=False, any_whitespace=False)


def test_pattern_properties_extra_key():
    """Regression test for #487: patternProperties type constraints must be enforced."""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "patternProperties": {"^extra_.*$": {"type": "integer"}},
    }

    check_schema_with_instance(schema, {"name": "John", "extra_1": 42}, any_whitespace=False)
    check_schema_with_instance(
        schema, {"name": "John", "extra_1": "not_a_number"}, is_accepted=False, any_whitespace=False
    )


def test_pattern_properties_additional_false():
    """Regression test for #487: additionalProperties=false with both properties and patternProperties."""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "patternProperties": {"^grade$": {"type": "string"}},
        "additionalProperties": False,
    }

    check_schema_with_instance(schema, {"name": "John"}, any_whitespace=False)
    check_schema_with_instance(schema, {"name": "John", "grade": "A"}, any_whitespace=False)
    check_schema_with_instance(
        schema, {"name": "John", "other": "x"}, is_accepted=False, any_whitespace=False
    )


def test_property_names_no_trailing_content():
    """Regression test for #487: propertyNames with generic pattern must not allow trailing content."""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "grade": {"type": "string"}},
        "required": ["name", "grade"],
        "propertyNames": {"pattern": "^.*$"},
    }

    check_schema_with_instance(schema, {"name": "John", "grade": "B"}, any_whitespace=False)
    grammar = xgr.Grammar.from_json_schema(json.dumps(schema), any_whitespace=False)
    assert not _is_grammar_accept_string(grammar, '{"name":"John","grade":"B"} extra')
    assert not _is_grammar_accept_string(grammar, '{"name":"John","grade":"B"}{}')


def test_property_names_with_properties():
    """Regression test for #487: propertyNames pattern should constrain key names."""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "propertyNames": {"pattern": "^[a-z]+$"},
    }

    check_schema_with_instance(schema, {"name": "John"}, any_whitespace=False)
    check_schema_with_instance(schema, {"Name": "John"}, is_accepted=False, any_whitespace=False)


@pytest.mark.parametrize("keyword", ["additionalProperties", "unevaluatedProperties"])
@pytest.mark.parametrize(
    "instance, accepted",
    [
        ({"a": 123}, True),
        ({"a": -1, "b": 2}, True),
        ({"a": "oops"}, False),
        ({"a": 1.5}, False),
        ({"a": True}, False),
        ({"A": 123}, False),
    ],
)
def test_property_names_preserve_typed_values(keyword: str, instance: dict, accepted: bool):
    schema = {
        "type": "object",
        "propertyNames": {"pattern": "^[a-z]+$"},
        keyword: {"type": "integer"},
    }
    check_schema_with_instance(schema, instance, is_accepted=accepted)


def test_multiple_pattern_properties_with_properties():
    """Regression test for #487: multiple patternProperties + properties coexistence."""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "patternProperties": {"^extra_.*$": {"type": "integer"}, "^meta_.*$": {"type": "string"}},
    }

    check_schema_with_instance(
        schema, {"name": "John", "extra_1": 42, "meta_tag": "info"}, any_whitespace=False
    )
    check_schema_with_instance(schema, {"name": "John"}, any_whitespace=False)
    check_schema_with_instance(
        schema, {"name": "John", "extra_1": "not_int"}, is_accepted=False, any_whitespace=False
    )


# A key that matches several patternProperties entries (or a named property and an entry) must
# satisfy every matching value schema. Regression tests for #965 and #964.
OVERLAPPING_PATTERN_SCHEMA = {
    "type": "object",
    "patternProperties": {"^a[a-z]*$": {"type": "string"}, "^[a-z]*z$": {"type": "integer"}},
}


@pytest.mark.parametrize("any_order", [False, True])
@pytest.mark.parametrize(
    "instance, accepted",
    [
        ('{"abz":1}', False),  # matches both: must be a string and an integer
        ('{"abz":"x"}', False),
        ('{"ab":"x"}', True),
        ('{"bz":1}', True),
        ('{"ab":"x","bz":1}', True),
        ('{"ab":1}', False),
        ("{}", True),
    ],
)
def test_overlapping_pattern_properties_conflict(instance: str, accepted: bool, any_order: bool):
    """Regression test for #965: overlapping patternProperties value schemas are AND, not OR."""
    grammar = xgr.Grammar.from_json_schema(
        json.dumps(OVERLAPPING_PATTERN_SCHEMA), any_order=any_order
    )
    assert _is_grammar_accept_string(grammar, instance) == accepted


def test_overlapping_pattern_properties_keys_are_disjoint():
    """Keys matching both entries are carved out of both key rules; other keys are untouched."""
    ebnf = _json_schema_to_ebnf(OVERLAPPING_PATTERN_SCHEMA)
    assert 'Regex("^a[a-z]*$"' not in ebnf
    assert 'Regex("^[a-z]*z$"' not in ebnf
    # The two value rules are still the plain basic types: only the key rules changed.
    assert "basic_string" in ebnf and "basic_integer" in ebnf


@pytest.mark.parametrize("any_order", [False, True])
@pytest.mark.parametrize(
    "instance, accepted",
    [('{"x":1}', False), ('{"x":"a"}', False), ('{"x":"a","x":1}', False), ("{}", True)],
)
def test_property_and_pattern_property_conflict(instance: str, accepted: bool, any_order: bool):
    """Regression test for #964: a named property matching a patternProperties entry with a
    conflicting value schema can take no value."""
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "patternProperties": {"^x$": {"type": "integer"}},
    }
    grammar = xgr.Grammar.from_json_schema(json.dumps(schema), any_order=any_order)
    assert _is_grammar_accept_string(grammar, instance) == accepted


def test_required_property_and_pattern_property_conflict_is_unsatisfiable():
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "required": ["x"],
        "patternProperties": {"^x$": {"type": "integer"}},
    }
    grammar = xgr.Grammar.from_json_schema(json.dumps(schema))
    for instance in ['{"x":1}', '{"x":"a"}', "{}"]:
        assert not _is_grammar_accept_string(grammar, instance)


@pytest.mark.parametrize(
    "schema, instance, accepted",
    [
        # Identical value schemas: a key matching both entries is fine.
        (
            {
                "type": "object",
                "patternProperties": {
                    "^a[a-z]*$": {"type": "string"},
                    "^[a-z]*z$": {"type": "string"},
                },
            },
            '{"abz":"hello"}',
            True,
        ),
        # An unconstrained entry yields to the typed entry on the keys they share.
        (
            {
                "type": "object",
                "patternProperties": {"^[a-z]+$": {}, "^a[a-z]*$": {"type": "string"}},
            },
            '{"ab":1}',
            False,
        ),
        (
            {
                "type": "object",
                "patternProperties": {"^[a-z]+$": {}, "^a[a-z]*$": {"type": "string"}},
            },
            '{"ab":"x","q":1}',
            True,
        ),
        # Three entries: a key matching an unconstrained entry and two conflicting ones.
        (
            {
                "type": "object",
                "patternProperties": {
                    "^[a-z]+$": {},
                    "^a[a-z]*$": {"type": "string"},
                    "^[a-z]*z$": {"type": "integer"},
                },
            },
            '{"abz":true}',
            False,
        ),
        (
            {
                "type": "object",
                "patternProperties": {
                    "^[a-z]+$": {},
                    "^a[a-z]*$": {"type": "string"},
                    "^[a-z]*z$": {"type": "integer"},
                },
            },
            '{"ab":"x","bz":1,"q":true}',
            True,
        ),
        # An unconstrained named property takes the matching entry's schema.
        (
            {
                "type": "object",
                "properties": {"x": {}},
                "patternProperties": {"^x$": {"type": "integer"}},
            },
            '{"x":"a"}',
            False,
        ),
        (
            {
                "type": "object",
                "properties": {"x": {}},
                "patternProperties": {"^x$": {"type": "integer"}},
            },
            '{"x":1}',
            True,
        ),
        # A typed named property keeps its schema; the unconstrained entry must not take its name.
        (
            {
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "patternProperties": {"^[a-z]$": {}},
            },
            '{"x":"a"}',
            False,
        ),
        (
            {
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "patternProperties": {"^[a-z]$": {}},
            },
            '{"x":1,"y":"a"}',
            True,
        ),
        # Named properties alongside overlapping entries.
        (
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                **OVERLAPPING_PATTERN_SCHEMA,
            },
            '{"name":"n","abz":1}',
            False,
        ),
        (
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                **OVERLAPPING_PATTERN_SCHEMA,
            },
            '{"name":"n","ab":"x","bz":2}',
            True,
        ),
        # Property count constraints go through the other GetPartialRuleForProperties paths.
        (
            {
                "properties": {"name": {"type": "string"}},
                "minProperties": 2,
                **OVERLAPPING_PATTERN_SCHEMA,
            },
            '{"name":"n","abz":1}',
            False,
        ),
        (
            {
                "properties": {"name": {"type": "string"}},
                "minProperties": 2,
                **OVERLAPPING_PATTERN_SCHEMA,
            },
            '{"name":"n","bz":1}',
            True,
        ),
        ({"maxProperties": 2, **OVERLAPPING_PATTERN_SCHEMA}, '{"ab":"x","abz":1}', False),
        ({"maxProperties": 2, **OVERLAPPING_PATTERN_SCHEMA}, '{"ab":"x","bz":1}', True),
        # A typed additionalProperties next to overlapping entries.
        (
            {"additionalProperties": {"type": "boolean"}, **OVERLAPPING_PATTERN_SCHEMA},
            '{"abz":1}',
            False,
        ),
    ],
)
def test_overlapping_pattern_properties_cases(
    schema: Dict[str, Any], instance: str, accepted: bool
):
    check_schema_with_instance(schema, instance, is_accepted=accepted)
    # The fixed-whitespace grammar expects json.dumps separators; hand it the parsed instance.
    check_schema_with_instance(
        schema, json.loads(instance), is_accepted=accepted, any_whitespace=False
    )


def test_overlapping_pattern_properties_unknown_conjunction_keeps_choice():
    """Two overlapping object schemas cannot be combined without a schema merge; the grammar
    keeps accepting either (with a warning) rather than rejecting valid instances."""
    schema = {
        "type": "object",
        "patternProperties": {
            "^a[a-z]*$": {"type": "object", "properties": {"i": {"type": "integer"}}},
            "^[a-z]*z$": {"type": "object", "properties": {"s": {"type": "string"}}},
        },
    }
    check_schema_with_instance(schema, '{"abz":{"i":1}}')
    check_schema_with_instance(schema, '{"abz":{"s":"x"}}')
    check_schema_with_instance(schema, '{"abz":1}', is_accepted=False)


def test_overlapping_pattern_properties_token_mask():
    """The compiled token masks reject every value after a key that matches conflicting entries,
    and keep a valid continuation after every prefix of an accepted instance."""
    vocab = ["{", "}", '"', "a", "b", "z", ":", ",", "1", "x", " "]
    tokenizer_info = xgr.TokenizerInfo(vocab)
    compiler = xgr.GrammarCompiler(tokenizer_info, cache_enabled=False)
    compiled = compiler.compile_json_schema(json.dumps(OVERLAPPING_PATTERN_SCHEMA))
    bitmask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)

    def allowed(matcher):
        matcher.fill_next_token_bitmask(bitmask)
        return {vocab[i] for i in range(len(vocab)) if int(bitmask[0, i // 32]) & (1 << (i % 32))}

    matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    assert matcher.accept_string('{"abz')
    assert '"' not in allowed(matcher)  # the key cannot close: it would match both entries

    matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    assert matcher.accept_string('{"ab":')
    assert allowed(matcher) >= {'"', " "}
    assert "1" not in allowed(matcher)

    for instance in ['{"ab":"x","bz":1}', '{"bz":1}', '{"a":"x"}']:
        matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
        for char in instance:
            assert allowed(matcher), f"dead end before {char!r} in {instance}"
            assert matcher.accept_string(char)
        assert matcher.is_terminated()


def test_overlapping_pattern_properties_unchanged_grammar_without_conflict():
    """Entries whose key languages do not overlap, or whose value schemas agree, keep the exact
    rules they had (a single Regex node per key): the analysis only rewrites overlapping
    entries with conflicting value schemas."""
    disjoint = {
        "type": "object",
        "patternProperties": {"^a[a-z]*$": {"type": "string"}, "^b[a-z]*$": {"type": "integer"}},
    }
    same = {
        "type": "object",
        "patternProperties": {"^a[a-z]*$": {"type": "string"}, "^[a-z]*z$": {"type": "string"}},
    }
    any_disjoint = {
        "type": "object",
        "patternProperties": {"^a[a-z]*$": {}, "^b[a-z]*$": {"type": "integer"}},
    }
    for schema in [disjoint, same, any_disjoint]:
        ebnf = _json_schema_to_ebnf(schema)
        assert "_key_exclude" not in ebnf
        for pattern in schema["patternProperties"]:
            assert f'Regex("{pattern}", json_string=true)' in ebnf


@pytest.mark.parametrize("json_format", ["qwen_xml", "gemma"])
def test_overlapping_pattern_properties_other_formats(json_format: str):
    """The raw-key formats carve the conflicting keys as well."""
    ebnf = _json_schema_to_ebnf(OVERLAPPING_PATTERN_SCHEMA, json_format=json_format)
    assert "_key_exclude" in ebnf
    grammar = xgr.Grammar.from_ebnf(ebnf)
    if json_format == "gemma":
        assert not _is_grammar_accept_string(grammar, "{abz:1}")
        assert not _is_grammar_accept_string(grammar, '{abz:<|"|>x<|"|>}')
        assert _is_grammar_accept_string(grammar, '{ab:<|"|>x<|"|>,bz:1}')
    else:
        assert not _is_grammar_accept_string(grammar, "<parameter=abz>1</parameter>")
        assert _is_grammar_accept_string(
            grammar, "<parameter=ab>x</parameter><parameter=bz>1</parameter>"
        )


def test_forward_slash_in_const():
    # Regression: picojson used to serialize const/enum strings with "\/"
    # for every "/", which the EBNF lexer then rejected as an invalid
    # escape sequence (or, in lenient builds, only accepted the escaped
    # literal form, never the plain JSON the model actually emits).
    schema = {"const": "http://example.com/path"}
    grammar = xgr.Grammar.from_json_schema(schema)
    assert _is_grammar_accept_string(grammar, '"http://example.com/path"')
    assert not _is_grammar_accept_string(grammar, '"http:\\/\\/example.com\\/path"')


def test_forward_slash_in_enum():
    schema = {"enum": ["a/b", "c/d/e"]}
    grammar = xgr.Grammar.from_json_schema(schema)
    assert _is_grammar_accept_string(grammar, '"a/b"')
    assert _is_grammar_accept_string(grammar, '"c/d/e"')
    assert not _is_grammar_accept_string(grammar, '"a\\/b"')


def _accept_any_order(
    schema: Dict[str, Any],
    instance: str,
    expect: bool,
    *,
    any_order: bool = True,
    any_whitespace: bool = False,
):
    grammar = xgr.Grammar.from_json_schema(
        json.dumps(schema), any_whitespace=any_whitespace, any_order=any_order
    )
    assert _is_grammar_accept_string(grammar, instance) == expect


def test_any_order_ebnf():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "boolean"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    ebnf = _json_schema_to_ebnf(schema, any_whitespace=False, any_order=True)
    # One rule per required key, and for each set of required keys still missing a rule for the
    # next entry and a rule for the separator before it; the optional key is the "item" that may
    # come anywhere.
    assert "root ::= " in ebnf
    assert "root_item ::=" in ebnf
    assert "root_required_0 ::=" in ebnf and "root_required_1 ::=" in ebnf
    assert all(f"root_missing_{mask} ::=" in ebnf for mask in (1, 2, 3))
    assert all(f"root_next_{mask} ::=" in ebnf for mask in (1, 2, 3))


@pytest.mark.parametrize(
    "instance, expect",
    [
        ('{"a": 1, "b": "x"}', True),  # declared order
        ('{"b": "x", "a": 1}', True),  # reordered required
        ('{"a": 1, "a": 2}', False),  # a required key twice, and b missing
        ('{"a": 1, "b": "x", "a": 2}', False),  # a required key twice
        ('{"a": 1, "c": true}', False),  # an optional key does not stand in for a required one
        ('{"a": 1, "b": "x", "c": true}', True),  # with optional
        ('{"b": "x", "a": 1, "c": true}', True),  # reordered required + optional
        ('{"c": true, "a": 1, "b": "x"}', True),  # optional fully interleaved before required
        ('{"a": 1, "c": true, "b": "x"}', True),  # optional between the two required entries
        ('{"a": 1}', False),  # only one required entry
        ('{"a": 1, "b": "x", "c": true, "c": false}', True),  # an optional key may repeat
        ('{"a": 1, "b": "x", "d": 5}', False),  # additionalProperties false
        ("{}", False),  # required present -> not empty
    ],
)
def test_any_order_acceptance(instance: str, expect: bool):
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "boolean"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    _accept_any_order(schema, instance, expect)


def test_any_order_additional_properties_unbounded():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": True,
    }
    _accept_any_order(schema, '{"a": 1}', True)
    _accept_any_order(schema, '{"a": 1, "b": "x"}', True)
    _accept_any_order(
        schema, '{"a": 1, "z": 5, "y": "q", "w": true}', True
    )  # extra keys, unbounded
    _accept_any_order(schema, '{"z": 5, "y": "q"}', False)  # no extra key stands in for a


def test_any_order_pattern_properties_unbounded():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "patternProperties": {"^x_": {"type": "integer"}},
        "additionalProperties": False,
    }
    _accept_any_order(schema, '{"a": 1}', True)
    _accept_any_order(schema, '{"a": 1, "x_": 5, "x_": 9}', True)  # pattern keys, unbounded


def test_any_order_applies_to_nested_objects():
    schema = {
        "type": "object",
        "properties": {
            "outer_a": {"type": "integer"},
            "nested": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
                "additionalProperties": False,
            },
        },
        "required": ["outer_a", "nested"],
        "additionalProperties": False,
    }
    # any_order applies to every object: both the top-level and the nested object are reorderable.
    _accept_any_order(schema, '{"nested": {"x": 1, "y": 2}, "outer_a": 5}', True)
    _accept_any_order(schema, '{"outer_a": 5, "nested": {"y": 2, "x": 1}}', True)
    _accept_any_order(schema, '{"nested": {"y": 2, "x": 1}, "outer_a": 5}', True)
    # Required keys are tracked in the nested object too.
    _accept_any_order(schema, '{"nested": {"x": 1, "x": 2}, "outer_a": 5}', False)


def test_any_order_no_required_fields():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "additionalProperties": False,
    }
    _accept_any_order(schema, "{}", True)  # empty allowed
    _accept_any_order(schema, '{"b": "x"}', True)
    _accept_any_order(schema, '{"b": "x", "a": 1}', True)
    _accept_any_order(schema, '{"a": 1, "a": 2, "b": "x"}', True)  # unbounded, no count limit


def test_any_order_min_max_properties():
    # required {a}, optional {b, c}; total properties must be in [2, 3].
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "boolean"}},
        "required": ["a"],
        "additionalProperties": False,
        "minProperties": 2,
        "maxProperties": 3,
    }
    _accept_any_order(schema, '{"a": 1, "b": "x"}', True)  # 2 props
    _accept_any_order(schema, '{"a": 1, "c": true}', True)  # 2 props
    _accept_any_order(schema, '{"a": 1, "b": "x", "c": true}', True)  # 3 props
    _accept_any_order(schema, '{"a": 1, "c": true, "b": "x"}', True)  # 3 props, optional reordered
    _accept_any_order(schema, '{"a": 1}', False)  # 1 prop < minProperties=2
    # With a bound on the number of entries only the count is held, not the required key.
    _accept_any_order(schema, '{"b": "x", "c": true}', True)


def test_any_order_max_properties_equals_required_count():
    # maxProperties == #required (2): no room for the optional field.
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "boolean"}},
        "required": ["a", "b"],
        "additionalProperties": False,
        "maxProperties": 2,
    }
    _accept_any_order(schema, '{"a": 1, "b": "x"}', True)  # exactly the 2 required
    _accept_any_order(schema, '{"b": "x", "a": 1}', True)  # reordered required
    _accept_any_order(
        schema, '{"a": 1, "b": "x", "c": true}', False
    )  # 3 props > max=2, no optional allowed


def test_any_order_min_properties_with_additional():
    # required {a}; additionalProperties allowed; minProperties=3 => >= 2 optional/extra entries.
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": True,
        "minProperties": 3,
    }
    _accept_any_order(schema, '{"a": 1, "b": "x"}', False)  # 2 props < min=3
    _accept_any_order(schema, '{"a": 1, "b": "x", "z": 5}', True)  # 3 props (extra key)
    _accept_any_order(schema, '{"a": 1, "z": 5, "y": 6, "w": 7}', True)  # 4 props, unbounded above
    # minProperties above the number of required keys: only the count is held, not the key a.
    _accept_any_order(schema, '{"b": "x", "z": 5, "y": 6}', True)


def test_any_order_backward_compatible():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    # any_order=False (the default) must produce the exact same grammar as before.
    default = _json_schema_to_ebnf(schema, any_whitespace=False)
    explicit_false = _json_schema_to_ebnf(schema, any_whitespace=False, any_order=False)
    assert default == explicit_false
    # The any_order-only rules must not appear in the fixed-order grammar.
    assert "root_missing_" not in default
    assert "root_missing_" in _json_schema_to_ebnf(schema, any_whitespace=False, any_order=True)


def test_any_order_qwen_xml():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    ordered = _json_schema_to_ebnf(json.dumps(schema), json_format="qwen_xml", any_order=False)
    any_order = _json_schema_to_ebnf(json.dumps(schema), json_format="qwen_xml", any_order=True)

    # Ordered keeps declared order; any_order follows the required keys still missing.
    assert "root_missing_" not in ordered
    assert "root_missing_3 ::=" in any_order
    assert _is_grammar_accept_string(
        ordered, "<parameter=a>1</parameter><parameter=b>x</parameter>"
    )
    assert not _is_grammar_accept_string(
        ordered, "<parameter=b>x</parameter><parameter=a>1</parameter>"
    )
    assert _is_grammar_accept_string(
        any_order, "<parameter=b>x</parameter><parameter=a>1</parameter>"
    )
    assert not _is_grammar_accept_string(
        any_order, "<parameter=a>1</parameter><parameter=a>2</parameter>"
    )


def _all_required(count: int) -> dict:
    keys = [f"k{index}" for index in range(count)]
    return {
        "type": "object",
        "properties": {key: {"type": "integer"} for key in keys},
        "required": keys,
        "additionalProperties": False,
    }


def test_any_order_tracks_up_to_eight_required_keys():
    def instance(keys):
        return "{" + ", ".join(f'"{key}": 1' for key in keys) + "}"

    tracked = _all_required(8)
    keys = tracked["required"]
    _accept_any_order(tracked, instance(reversed(keys)), True)
    _accept_any_order(tracked, instance(keys[:-1]), False)  # one required key missing
    _accept_any_order(tracked, instance(keys[:-1] + keys[:1]), False)  # a repeat in its place

    # Above eight required keys only their number is held.
    counted = _all_required(9)
    keys = counted["required"]
    _accept_any_order(counted, instance(reversed(keys)), True)
    _accept_any_order(counted, instance(keys[:-1]), False)
    _accept_any_order(counted, instance(keys[:-1] + keys[:1]), True)
    assert "root_missing_" not in _json_schema_to_ebnf(
        counted, any_whitespace=False, any_order=True
    )


def test_any_order_counts_a_required_key_that_is_not_declared():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a", "z"],
        "additionalProperties": True,
    }
    _accept_any_order(schema, '{"z": 1, "a": 2}', True)
    _accept_any_order(schema, '{"a": 2}', False)
    _accept_any_order(schema, '{"q": 1, "a": 2}', True)  # two entries: z is not tracked


@pytest.mark.parametrize("cache_enabled", [True, False])
def test_compile_json_schema_any_order(cache_enabled: bool):
    # Regression: compile_json_schema once dropped any_order on the value-producing path, silently
    # returning a fixed-order grammar. Both cache states route through that call.
    tokenizer_info = xgr.TokenizerInfo([f"<{i}>" for i in range(16)])
    compiler = xgr.GrammarCompiler(tokenizer_info, cache_enabled=cache_enabled)
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    ordered = str(compiler.compile_json_schema(schema, any_whitespace=False).grammar)
    any_order = str(
        compiler.compile_json_schema(schema, any_whitespace=False, any_order=True).grammar
    )
    # any_order=True relaxes ordering through its own rules; the default has none of them.
    assert "root_missing_" not in ordered
    assert "root_missing_" in any_order
    assert ordered != any_order


def test_prefix_items_truncated_prefix_accepted():
    # Regression for issue #824: prefixItems entries are positional, so an
    # instance may validly end after any prefix position. With a two-item
    # prefix and unrestricted additional items the correct accept set is
    # 1111 for ['[]', '["a"]', '["a",1]', '["a",1,true]']. The exact-length
    # case passes either way; the discriminating fixtures are the empty and
    # one-element arrays.
    schema = {
        "type": "array",
        "prefixItems": [{"type": "string"}, {"type": "integer"}],
        "items": {},
    }
    for instance in ("[]", '["a"]', '["a", 1]', '["a", 1, true]'):
        check_schema_with_instance(schema, instance, is_accepted=True)


def test_prefix_items_min_items_forces_prefix_head():
    # Regression for issue #824: minItems still forces the head of the prefix.
    schema = {
        "type": "array",
        "prefixItems": [{"type": "string"}, {"type": "integer"}],
        "items": {},
        "minItems": 1,
    }
    check_schema_with_instance(schema, "[]", is_accepted=False)
    check_schema_with_instance(schema, '["a"]', is_accepted=True)
    check_schema_with_instance(schema, '["a", 1]', is_accepted=True)
    check_schema_with_instance(schema, '["a", 1, true]', is_accepted=True)


def test_prefix_items_no_additional_items_allows_shorter():
    # Regression for issue #824: items: false forbids elements beyond the
    # prefix but must not force the full prefix length.
    schema = {
        "type": "array",
        "prefixItems": [{"type": "string"}, {"type": "integer"}],
        "items": False,
    }
    check_schema_with_instance(schema, "[]", is_accepted=True)
    check_schema_with_instance(schema, '["a"]', is_accepted=True)
    check_schema_with_instance(schema, '["a", 1]', is_accepted=True)
    check_schema_with_instance(schema, '["a", 1, true]', is_accepted=False)


def test_property_names_preserves_additional_properties_value_schema():
    # Regression for issue #826: propertyNames constrains only the key; a
    # typed additionalProperties schema must still constrain the value.
    value = {
        "type": "object",
        "properties": {"n": {"type": "number"}},
        "required": ["n"],
        "additionalProperties": False,
    }
    schema = {"type": "object", "propertyNames": {"type": "string"}, "additionalProperties": value}
    check_schema_with_instance(schema, '{"a":"plain"}', is_accepted=False)
    check_schema_with_instance(schema, '{"a":{"n":1}}', is_accepted=True)
    check_schema_with_instance(schema, '{"a":{"n":"x"}}', is_accepted=False)


def test_bounds_beyond_int32():
    # Bounds become int32 repetition ranges: a maximum beyond int32 is unbounded in practice and a
    # minimum beyond it can never be satisfied. Neither may wrap around and crash the converter.
    schema = {
        "type": "array",
        "items": {"type": "string", "maxLength": 2**32},
        "maxItems": 2**31 + 1,
    }
    grammar = xgr.Grammar.from_json_schema(json.dumps(schema))
    assert _is_grammar_accept_string(grammar, '["a", "b"]')
    with pytest.raises(RuntimeError):
        xgr.Grammar.from_json_schema(json.dumps({"type": "array", "minItems": 2**31 + 1}))
    with pytest.raises(RuntimeError):
        xgr.Grammar.from_json_schema(json.dumps({"type": "string", "minLength": 2**31 + 1}))


@pytest.mark.thread_unsafe
def test_deeply_nested_json_rejected():
    # The JSON parser recurses once per nesting level; the depth is bounded by the maximum
    # recursion depth instead of overflowing the stack.
    def schema(depth: int) -> str:
        return '{"unused": ' + "[" * depth + "0" + "]" * depth + "}"

    with xgr.max_recursion_depth(50):
        xgr.Grammar.from_json_schema(schema(40))
        with pytest.raises(RuntimeError, match="Maximum recursion depth exceeded"):
            xgr.Grammar.from_json_schema(schema(60))


if __name__ == "__main__":
    pytest.main(sys.argv)
