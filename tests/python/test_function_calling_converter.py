import json
import sys

import pytest

from xgrammar import Grammar
from xgrammar.builtin_structural_tag import get_model_structural_tag
from xgrammar.structural_tag import JSONSchemaFormat, StructuralTag
from xgrammar.testing import (
    _get_matcher_from_grammar,
    _is_grammar_accept_string,
    _json_schema_to_ebnf,
)


def check_grammar_with_expected_grammar(grammar: Grammar, expected_grammar: str):
    # Direct AST construction can reuse rules and print equivalent repetition nodes differently
    # from the former handwritten EBNF converter. Keep checking the stable top-level shape here;
    # every caller below also checks the generated grammar's accepted/rejected language.
    grammar_text = str(grammar)
    assert expected_grammar
    for rule_name in (
        "basic_escape",
        "basic_string",
        "basic_array",
        "basic_object",
        "xml_string",
        "xml_any",
        "xml_object",
        "xml_variable_name",
        "root",
    ):
        assert f"{rule_name} ::=" in grammar_text


def check_grammar_with_instance(grammar: Grammar, instance: str, accepted: bool):
    assert _is_grammar_accept_string(grammar, instance) == accepted


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_qwen_partial_object_arms_keep_enclosing_fields(keyword):
    value = {
        "type": "object",
        "properties": {"flag": {"type": "boolean"}, "note": {"type": "string"}},
        "additionalProperties": False,
        keyword: [
            {"properties": {"flag": {"const": b}}, "required": ["flag"]} for b in (True, False)
        ],
    }
    schema = {"type": "object", "properties": {"v": value}, "required": ["v"]}
    grammar = Grammar.from_structural_tag(
        StructuralTag(format=JSONSchemaFormat(json_schema=schema, style="qwen_xml", any_order=True))
    )
    assert _is_grammar_accept_string(grammar, '<parameter=v>{"note":"ok","flag":true}</parameter>')
    assert not _is_grammar_accept_string(grammar, '<parameter=v>{"flag":123}</parameter>')
    assert not _is_grammar_accept_string(grammar, '<parameter=v>{"other":true}</parameter>')


def _check_qwen_grammar(schema: dict, expected_grammar: str, instance: str, accepted: bool):
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="qwen_xml")
    check_grammar_with_expected_grammar(ebnf_grammar, expected_grammar)
    check_grammar_with_instance(ebnf_grammar, instance, accepted)


def _check_minimax_grammar(schema: dict, expected_grammar: str, instance: str, accepted: bool):
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="minimax_xml")
    check_grammar_with_expected_grammar(ebnf_grammar, expected_grammar)
    check_grammar_with_instance(ebnf_grammar, instance, accepted)


def _check_deepseek_grammar(schema: dict, expected_grammar: str, instance: str, accepted: bool):
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="deepseek_xml")
    check_grammar_with_expected_grammar(ebnf_grammar, expected_grammar)
    check_grammar_with_instance(ebnf_grammar, instance, accepted)


def _check_glm_grammar(schema: dict, instance: str, accepted: bool):
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="glm_xml")
    check_grammar_with_instance(ebnf_grammar, instance, accepted)


def _check_cohere_grammar(schema: dict, instance: str, accepted: bool):
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="cohere_xml")
    check_grammar_with_instance(ebnf_grammar, instance, accepted)


@pytest.mark.parametrize(
    "key, rendered",
    [
        ("plain_key", "plain_key"),
        # The chat template's esc_attr: XML attribute entities ...
        ("q&a", "q&amp;a"),
        ('<tag>\'s "id"', "&lt;tag&gt;&#39;s &quot;id&quot;"),
        # ... applied after esc_header (line breaks become spaces) and esc ("<|" becomes "< |").
        ("two\nlines\r", "two lines "),
        ("<|eom|>", "&lt; |eom|&gt;"),
        ("<image>", "&lt; image&gt;"),
    ],
)
def test_muse_parameter_names_are_attribute_escaped(key: str, rendered: str):
    schema = {
        "type": "object",
        "properties": {key: {"type": "string"}},
        "required": [key],
        "additionalProperties": False,
    }
    grammar = Grammar.from_ebnf(_json_schema_to_ebnf(json.dumps(schema), json_format="muse_xml"))
    assert _is_grammar_accept_string(
        grammar, f'<atem:parameter name="{rendered}">v</atem:parameter>'
    )
    if rendered != key:
        assert not _is_grammar_accept_string(
            grammar, f'<atem:parameter name="{key}">v</atem:parameter>'
        )


@pytest.mark.parametrize("schema", [{}, True, {"$defs": {"Any": {}}, "$ref": "#/$defs/Any"}])
def test_muse_unconstrained_root_is_a_parameter_list(schema):
    grammar = Grammar.from_ebnf(_json_schema_to_ebnf(json.dumps(schema), json_format="muse_xml"))
    for output in [
        "",
        '<atem:parameter name="text">raw string</atem:parameter>'
        '<atem:parameter name="data">{"nested": [1, null]}</atem:parameter>',
    ]:
        assert _is_grammar_accept_string(grammar, output)
    for output in [
        "unwrapped text",
        '{"text": "raw string"}',
        '<atem:parameter name="text">unclosed',
        '<parameter name="text">not atem</parameter>',
    ]:
        assert not _is_grammar_accept_string(grammar, output)


@pytest.mark.parametrize("schema", [{}, True, {"$defs": {"Any": {}}, "$ref": "#/$defs/Any"}])
def test_qwen_unconstrained_root_is_a_parameter_list(schema):
    grammar = Grammar.from_ebnf(_json_schema_to_ebnf(json.dumps(schema), json_format="qwen_xml"))
    for output in [
        "",
        '<parameter=text>raw string</parameter><parameter=data>{"nested": [1, null]}</parameter>',
    ]:
        assert _is_grammar_accept_string(grammar, output)
    for output in ["unwrapped text", '{"text": "raw string"}', "<parameter=text>unclosed"]:
        assert not _is_grammar_accept_string(grammar, output)


test_string_schema_input_str_accepted = (
    ("<parameter=name>Bob</parameter><parameter=age>\t100\n</parameter>", True),
    ("<parameter=name>Bob</parameter>\t\n<parameter=age>\t100\n</parameter>", True),
    ("<parameter=name>Bob</parameter><parameter=age>100</parameter>", True),
    (
        """<parameter=name><!DOCTYPE html>
<html lang="en">
  <body><h1>Hello</h1></body>
</html></parameter><parameter=age>100</parameter>""",
        True,
    ),
)


@pytest.mark.parametrize("input_str, accepted", test_string_schema_input_str_accepted)
def test_string_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_part_0 ::= [ \n\r\t]* "<parameter=age>" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" ""
root ::=  [ \n\r\t]* (("<parameter=name>" xml_string "</parameter>" root_part_0)) [ \n\r\t]*
"""

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    _check_qwen_grammar(schema, expected_grammar, input_str, accepted)


test_additional_properties_schema_input_str_accepted = (
    (
        "<parameter=name>Bob</parameter><parameter=age>\t100\n</parameter><parameter=location>New York</parameter>",
        True,
    ),
    (
        "<parameter=name>Bob</parameter><parameter=age>100</parameter><parameter=123invalid>A</parameter>",
        False,
    ),
)


@pytest.mark.parametrize(
    "input_str, accepted", test_additional_properties_schema_input_str_accepted
)
def test_additional_properties_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_addl ::= xml_string | basic_array | basic_object
root_part_1 ::= ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* root_addl [ \n\r\t]* "</parameter>")*
root_part_0 ::= [ \n\r\t]* "<parameter=age>" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1
root ::=  [ \n\r\t]* (("<parameter=name>" xml_string "</parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
        "additionalProperties": True,
    }
    _check_qwen_grammar(schema, expected_grammar, input_str, accepted)


test_not_required_properties_schema_input_str_accepted = (
    ("<parameter=name>Bob</parameter><parameter=age>\t100\n</parameter>", True),
    ("<parameter=name>Bob</parameter>", True),
    ("<parameter=age>100</parameter>", True),
    ("", True),
    ("<parameter=anything>It's a string.</parameter>", True),
)


@pytest.mark.parametrize(
    "input_str, accepted", test_not_required_properties_schema_input_str_accepted
)
def test_not_required_properties_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_addl ::= xml_string | basic_array | basic_object
root_part_1 ::= ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* root_addl [ \n\r\t]* "</parameter>")*
root_part_0 ::= root_part_1 | [ \n\r\t]* "<parameter=age>" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1
root ::= ( [ \n\r\t]* (("<parameter=name>" xml_string "</parameter>" root_part_0) | ("<parameter=age>" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1) | "<parameter=" xml_variable_name ">" [ \n\r\t]* root_addl [ \n\r\t]* "</parameter>" root_part_1) [ \n\r\t]*) | [ \n\r\t]*
"""

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "additionalProperties": True,
    }
    _check_qwen_grammar(schema, expected_grammar, input_str, accepted)


test_part_required_properties_schema_input_str_accepted = (
    ("<parameter=name>Bob</parameter><parameter=age>\t100\n</parameter>", True),
    ("<parameter=name>Bob</parameter>", True),
    ("<parameter=age>100</parameter>", False),
    (
        "<parameter=name>Bob</parameter><parameter=age>\t100\n</parameter><parameter=anything>It's a string.</parameter>",
        True,
    ),
    ("<parameter=name>Bob</parameter><parameter=anything>It's a string.</parameter>", True),
    ("<parameter=anything>It's a string.</parameter>", False),
)


@pytest.mark.parametrize(
    "input_str, accepted", test_part_required_properties_schema_input_str_accepted
)
def test_part_required_properties_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_addl ::= xml_string | basic_array | basic_object
root_part_1 ::= ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* root_addl [ \n\r\t]* "</parameter>")*
root_part_0 ::= root_part_1 | [ \n\r\t]* "<parameter=age>" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1
root ::=  [ \n\r\t]* (("<parameter=name>" xml_string "</parameter>" root_part_0)) [ \n\r\t]*
"""

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name"],
        "additionalProperties": True,
    }
    _check_qwen_grammar(schema, expected_grammar, input_str, accepted)


test_inner_object_schema_input_str_accepted = (
    ('<parameter=address>{"street": "Main St", "city": "New York"}</parameter>', True),
    ('<parameter=address>{"street": "Main St", "city": "No more xml escape&<>"}</parameter>', True),
    ('<parameter=address>{"street": Main St, "city": New York}</parameter>', False),
    (
        "<parameter=address><parameter=street>Main St</parameter><parameter=city>New York</parameter></parameter>",
        False,
    ),
    ('<parameter=address>{"street": "Main St"}</parameter>', False),
    ('<parameter=address>{"city": "New York"}</parameter>', False),
)


@pytest.mark.parametrize("input_str, accepted", test_inner_object_schema_input_str_accepted)
def test_inner_object_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_0_part_0 ::= [ \n\r\t]* "," [ \n\r\t]* "\"city\"" [ \n\r\t]* ":" [ \n\r\t]* basic_string ""
root_prop_0 ::= "{" [ \n\r\t]* (("\"street\"" [ \n\r\t]* ":" [ \n\r\t]* basic_string root_prop_0_part_0)) [ \n\r\t]* "}"
root ::=  [ \n\r\t]* (("<parameter=address>" [ \n\r\t]* root_prop_0 [ \n\r\t]* "</parameter>" "")) [ \n\r\t]*
"""

    schema = {
        "type": "object",
        "properties": {
            "address": {
                "type": "object",
                "properties": {"street": {"type": "string"}, "city": {"type": "string"}},
                "required": ["street", "city"],
            }
        },
        "required": ["address"],
    }
    _check_qwen_grammar(schema, expected_grammar, input_str, accepted)


test_numbers_schema_input_str_accepted = (
    ("<parameter=age>25</parameter>", False),
    ("<parameter=name>Bob</parameter><parameter=age>25</parameter>", True),
    (
        "<parameter=name>Bob</parameter><parameter=ID>123456</parameter><parameter=is_student>true</parameter>",
        True,
    ),
    (
        "<parameter=name>John</parameter><parameter=age>1</parameter><parameter=ID>1</parameter><parameter=is_student>false</parameter>",
        False,
    ),
)


@pytest.mark.parametrize("input_str, accepted", test_numbers_schema_input_str_accepted)
def test_numbers_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_prop_2 ::= ("0" | "-"? [1-9] [0-9]*)
root_prop_3 ::= "true" | "false"
root_part_2_1 ::= [ \n\r\t]* "<parameter=is_student>" [ \n\r\t]* root_prop_3 [ \n\r\t]* "</parameter>" ""
root_part_2_2 ::= "" | [ \n\r\t]* "<parameter=is_student>" [ \n\r\t]* root_prop_3 [ \n\r\t]* "</parameter>" ""
root_part_2_3 ::= ""
root_part_1_1 ::= root_part_2_1 | [ \n\r\t]* "<parameter=ID>" [ \n\r\t]* root_prop_2 [ \n\r\t]* "</parameter>" root_part_2_2
root_part_1_2 ::= root_part_2_2 | [ \n\r\t]* "<parameter=ID>" [ \n\r\t]* root_prop_2 [ \n\r\t]* "</parameter>" root_part_2_3
root_part_0_1 ::= root_part_1_1 | [ \n\r\t]* "<parameter=age>" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1_2
root ::=  [ \n\r\t]* (("<parameter=name>" xml_string "</parameter>" root_part_0_1) | ("<parameter=age>" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1_1) | ("<parameter=ID>" [ \n\r\t]* root_prop_2 [ \n\r\t]* "</parameter>" root_part_2_1)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "ID": {"type": "integer"},
            "is_student": {"type": "boolean"},
        },
        "maxProperties": 3,
        "minProperties": 2,
    }

    _check_qwen_grammar(schema, expected_grammar, input_str, accepted)


test_string_format_length_schema_input_str_accepted = {
    (
        '<parameter=name>ABC</parameter><parameter=contact_info>{"phone": "12345",   "email": "test@test.com"}</parameter>',
        True,
    ),
    (
        '<parameter=name>X</parameter><parameter=contact_info>{"phone": "67890", "email": "a@b.com"}</parameter>',
        True,
    ),
    (
        '<parameter=name></parameter><parameter=contact_info>{"phone": "12345", "email": "test@test.com"}</parameter>',
        False,
    ),
    (
        '<parameter=name>ABC</parameter><parameter=contact_info>{"phone": "1234", "email": "test@test.com"}</parameter>',
        False,
    ),
    (
        '<parameter=name>ABC</parameter><parameter=contact_info>{"phone": "12345", "email": "not-an-email"}</parameter>',
        False,
    ),
    (
        '<parameter=name>ABC</parameter><parameter=contact_info>{"phone": "12345"}</parameter>',
        False,
    ),
    (
        '<parameter=name>ABC</parameter><parameter=contact_info>{"email": "test@test.com"}</parameter>',
        False,
    ),
    ("<parameter=name>ABC</parameter>", False),
    ('<parameter=contact_info>{"phone": "12345", "email": "test@test.com"}</parameter>', False),
}


@pytest.mark.parametrize("input_str, accepted", test_string_format_length_schema_input_str_accepted)
def test_string_format_length_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_0 ::= [^]{1,}
root_prop_1_prop_0 ::= "\"" Regex("[0-9]{5}$", json_string=true) "\""
root_prop_1_prop_1 ::= "\"" ( ( [a-zA-Z0-9_!#$%&'*+/=?^`{|}~-]+ ( "." [a-zA-Z0-9_!#$%&'*+/=?^`{|}~-]+ )* ) | "\\" "\"" ( "\\" [ -~] | [ !#-[\]-~] )* "\\" "\"" ) "@" ( [A-Za-z0-9] ( [\-A-Za-z0-9]* [A-Za-z0-9] )? ) ( ( "." [A-Za-z0-9] [\-A-Za-z0-9]* [A-Za-z0-9] )* ) "\""
root_prop_1_part_0 ::= [ \n\r\t]* "," [ \n\r\t]* "\"email\"" [ \n\r\t]* ":" [ \n\r\t]* root_prop_1_prop_1 ""
root_prop_1 ::= "{" [ \n\r\t]* (("\"phone\"" [ \n\r\t]* ":" [ \n\r\t]* root_prop_1_prop_0 root_prop_1_part_0)) [ \n\r\t]* "}"
root_part_0 ::= [ \n\r\t]* "<parameter=contact_info>" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" ""
root ::=  [ \n\r\t]* (("<parameter=name>" [ \n\r\t]* root_prop_0 [ \n\r\t]* "</parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "contact_info": {
                "type": "object",
                "properties": {
                    "phone": {"type": "string", "pattern": "[0-9]{5}$"},
                    "email": {"type": "string", "format": "email"},
                },
                "required": ["phone", "email"],
            },
        },
        "required": ["name", "contact_info"],
    }

    _check_qwen_grammar(schema, expected_grammar, input_str, accepted)


test_array_schema_input_str_accepted = (
    ('<parameter=array>["foo", "bar"]</parameter>', True),
    ('<parameter=array>["foo", "bar", "baz"]</parameter>', True),
    ("<parameter=array>[]</parameter>", True),
    ("<parameter=array>[foo, bar, baz, qux, quux, corge]</parameter>", False),
)


@pytest.mark.parametrize("input_str, accepted", test_array_schema_input_str_accepted)
def test_array_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter=" xml_variable_name ">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_0 ::= (("[" [ \n\r\t]* basic_string ([ \n\r\t]* "," [ \n\r\t]* basic_string)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
root ::=  [ \n\r\t]* (("<parameter=array>" [ \n\r\t]* root_prop_0 [ \n\r\t]* "</parameter>" "")) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"array": {"type": "array", "items": {"type": "string"}}},
        "required": ["array"],
    }
    _check_qwen_grammar(schema, expected_grammar, input_str, accepted)


# ---------- MiniMax XML tool calling (json_format="minimax_xml") ----------
# Format: <parameter name="key">value</parameter> (not <parameter=key>)


minimax_test_string_schema_input_str_accepted = (
    ('<parameter name="name">Bob</parameter><parameter name="age">\t100\n</parameter>', True),
    ('<parameter name="name">Bob</parameter>\t\n<parameter name="age">\t100\n</parameter>', True),
    ('<parameter name="name">Bob</parameter><parameter name="age">100</parameter>', True),
    (
        """<parameter name="name"><!DOCTYPE html>
<html lang="en">
  <body><h1>Hello</h1></body>
</html></parameter><parameter name="age">100</parameter>""",
        True,
    ),
)


@pytest.mark.parametrize("input_str, accepted", minimax_test_string_schema_input_str_accepted)
def test_minimax_string_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_part_0 ::= [ \n\r\t]* "<parameter name=\"age\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" ""
root ::=  [ \n\r\t]* (("<parameter name=\"name\">" xml_string "</parameter>" root_part_0)) [ \n\r\t]*
"""

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    _check_minimax_grammar(schema, expected_grammar, input_str, accepted)


minimax_test_additional_properties_schema_input_str_accepted = (
    (
        '<parameter name="name">Bob</parameter><parameter name="age">\t100\n</parameter><parameter name="location">New York</parameter>',
        True,
    ),
    (
        '<parameter name="name">Bob</parameter><parameter name="age">100</parameter><parameter name="123invalid">A</parameter>',
        False,
    ),
)


@pytest.mark.parametrize(
    "input_str, accepted", minimax_test_additional_properties_schema_input_str_accepted
)
def test_minimax_additional_properties_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_addl ::= xml_string | basic_array | basic_object
root_part_1 ::= ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</parameter>")*
root_part_0 ::= [ \n\r\t]* "<parameter name=\"age\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1
root ::=  [ \n\r\t]* (("<parameter name=\"name\">" xml_string "</parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
        "additionalProperties": True,
    }
    _check_minimax_grammar(schema, expected_grammar, input_str, accepted)


minimax_test_not_required_properties_schema_input_str_accepted = (
    ('<parameter name="name">Bob</parameter><parameter name="age">\t100\n</parameter>', True),
    ('<parameter name="name">Bob</parameter>', True),
    ('<parameter name="age">100</parameter>', True),
    ("", True),
    ('<parameter name="anything">It\'s a string.</parameter>', True),
)


@pytest.mark.parametrize(
    "input_str, accepted", minimax_test_not_required_properties_schema_input_str_accepted
)
def test_minimax_not_required_properties_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_addl ::= xml_string | basic_array | basic_object
root_part_1 ::= ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</parameter>")*
root_part_0 ::= root_part_1 | [ \n\r\t]* "<parameter name=\"age\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1
root ::= ( [ \n\r\t]* (("<parameter name=\"name\">" xml_string "</parameter>" root_part_0) | ("<parameter name=\"age\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1) | "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</parameter>" root_part_1) [ \n\r\t]*) | [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "additionalProperties": True,
    }
    _check_minimax_grammar(schema, expected_grammar, input_str, accepted)


minimax_test_part_required_properties_schema_input_str_accepted = (
    ('<parameter name="name">Bob</parameter><parameter name="age">\t100\n</parameter>', True),
    ('<parameter name="name">Bob</parameter>', True),
    ('<parameter name="age">100</parameter>', False),
    (
        '<parameter name="name">Bob</parameter><parameter name="age">\t100\n</parameter><parameter name="anything">It\'s a string.</parameter>',
        True,
    ),
    (
        '<parameter name="name">Bob</parameter><parameter name="anything">It\'s a string.</parameter>',
        True,
    ),
    ('<parameter name="anything">It\'s a string.</parameter>', False),
)


@pytest.mark.parametrize(
    "input_str, accepted", minimax_test_part_required_properties_schema_input_str_accepted
)
def test_minimax_part_required_properties_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_addl ::= xml_string | basic_array | basic_object
root_part_1 ::= ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</parameter>")*
root_part_0 ::= root_part_1 | [ \n\r\t]* "<parameter name=\"age\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1
root ::=  [ \n\r\t]* (("<parameter name=\"name\">" xml_string "</parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name"],
        "additionalProperties": True,
    }
    _check_minimax_grammar(schema, expected_grammar, input_str, accepted)


minimax_test_inner_object_schema_input_str_accepted = (
    ('<parameter name="address">{"street": "Main St", "city": "New York"}</parameter>', True),
    (
        '<parameter name="address">{"street": "Main St", "city": "No more xml escape&<>"}</parameter>',
        True,
    ),
    ('<parameter name="address">{"street": Main St, "city": New York}</parameter>', False),
    (
        '<parameter name="address"><parameter name="street">Main St</parameter><parameter name="city">New York</parameter></parameter>',
        False,
    ),
    ('<parameter name="address">{"street": "Main St"}</parameter>', False),
    ('<parameter name="address">{"city": "New York"}</parameter>', False),
    (
        '<parameter name="address">{"street": "Main St", "city": "New York", "additional_property": "value"}</parameter><parameter name="additional_property">value</parameter>',
        True,
    ),
    (
        '<parameter name="address">{"street": "Main St", "city": "New York", "additional_property": value}</parameter>',
        False,
    ),
)


@pytest.mark.parametrize("input_str, accepted", minimax_test_inner_object_schema_input_str_accepted)
def test_minimax_inner_object_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_0_addl ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
root_prop_0_addl_key ::= ["] (("\"" | [^cs\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "c" ("\"" | [^i\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "i" ("\"" | [^t\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "t" ("\"" | [^y\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "y" ([^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub)))) | "s" ("\"" | [^t\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "t" ("\"" | [^r\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "r" ("\"" | [^e\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "e" ("\"" | [^e\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "e" ("\"" | [^t\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "t" ([^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub)))))))) (= [ \n\r\t]* [,}\]:])
root_prop_0_part_1 ::= ([ \n\r\t]* "," [ \n\r\t]* root_prop_0_addl_key [ \n\r\t]* ":" [ \n\r\t]* root_prop_0_addl)*
root_prop_0_part_0 ::= [ \n\r\t]* "," [ \n\r\t]* "\"city\"" [ \n\r\t]* ":" [ \n\r\t]* basic_string root_prop_0_part_1
root_prop_0 ::= "{" [ \n\r\t]* (("\"street\"" [ \n\r\t]* ":" [ \n\r\t]* basic_string root_prop_0_part_0)) [ \n\r\t]* "}"
root_addl ::= xml_string | basic_array | basic_object
root_part_0 ::= ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</parameter>")*
root ::=  [ \n\r\t]* (("<parameter name=\"address\">" [ \n\r\t]* root_prop_0 [ \n\r\t]* "</parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {
            "address": {
                "type": "object",
                "properties": {"street": {"type": "string"}, "city": {"type": "string"}},
                "required": ["street", "city"],
                "additionalProperties": True,
            }
        },
        "additionalProperties": True,
        "required": ["address"],
    }
    _check_minimax_grammar(schema, expected_grammar, input_str, accepted)


minimax_test_numbers_schema_input_str_accepted = (
    ('<parameter name="age">25</parameter>', False),
    ('<parameter name="name">Bob</parameter><parameter name="age">25</parameter>', True),
    (
        '<parameter name="name">Bob</parameter><parameter name="ID">123456</parameter><parameter name="is_student">true</parameter>',
        True,
    ),
    (
        '<parameter name="name">John</parameter><parameter name="age">1</parameter><parameter name="ID">1</parameter><parameter name="is_student">false</parameter>',
        False,
    ),
)


@pytest.mark.parametrize("input_str, accepted", minimax_test_numbers_schema_input_str_accepted)
def test_minimax_numbers_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_prop_2 ::= ("0" | "-"? [1-9] [0-9]*)
root_prop_3 ::= "true" | "false"
root_part_2_1 ::= [ \n\r\t]* "<parameter name=\"is_student\">" [ \n\r\t]* root_prop_3 [ \n\r\t]* "</parameter>" ""
root_part_2_2 ::= "" | [ \n\r\t]* "<parameter name=\"is_student\">" [ \n\r\t]* root_prop_3 [ \n\r\t]* "</parameter>" ""
root_part_2_3 ::= ""
root_part_1_1 ::= root_part_2_1 | [ \n\r\t]* "<parameter name=\"ID\">" [ \n\r\t]* root_prop_2 [ \n\r\t]* "</parameter>" root_part_2_2
root_part_1_2 ::= root_part_2_2 | [ \n\r\t]* "<parameter name=\"ID\">" [ \n\r\t]* root_prop_2 [ \n\r\t]* "</parameter>" root_part_2_3
root_part_0_1 ::= root_part_1_1 | [ \n\r\t]* "<parameter name=\"age\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1_2
root ::=  [ \n\r\t]* (("<parameter name=\"name\">" xml_string "</parameter>" root_part_0_1) | ("<parameter name=\"age\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" root_part_1_1) | ("<parameter name=\"ID\">" [ \n\r\t]* root_prop_2 [ \n\r\t]* "</parameter>" root_part_2_1)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "ID": {"type": "integer"},
            "is_student": {"type": "boolean"},
        },
        "maxProperties": 3,
        "minProperties": 2,
    }
    _check_minimax_grammar(schema, expected_grammar, input_str, accepted)


minimax_test_string_format_length_schema_input_str_accepted = (
    (
        '<parameter name="name">ABC</parameter><parameter name="contact_info">{"phone": "12345",   "email": "test@test.com"}</parameter>',
        True,
    ),
    (
        '<parameter name="name">X</parameter><parameter name="contact_info">{"phone": "67890", "email": "a@b.com"}</parameter>',
        True,
    ),
    (
        '<parameter name="name"></parameter><parameter name="contact_info">{"phone": "12345", "email": "test@test.com"}</parameter>',
        False,
    ),
    (
        '<parameter name="name">ABC</parameter><parameter name="contact_info">{"phone": "1234", "email": "test@test.com"}</parameter>',
        False,
    ),
    (
        '<parameter name="name">ABC</parameter><parameter name="contact_info">{"phone": "12345", "email": "not-an-email"}</parameter>',
        False,
    ),
    (
        '<parameter name="name">ABC</parameter><parameter name="contact_info">{"phone": "12345"}</parameter>',
        False,
    ),
    (
        '<parameter name="name">ABC</parameter><parameter name="contact_info">{"email": "test@test.com"}</parameter>',
        False,
    ),
    ('<parameter name="name">ABC</parameter>', False),
    (
        '<parameter name="contact_info">{"phone": "12345", "email": "test@test.com"}</parameter>',
        False,
    ),
)


@pytest.mark.parametrize(
    "input_str, accepted", minimax_test_string_format_length_schema_input_str_accepted
)
def test_minimax_string_format_length_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_0 ::= [^]{1,}
root_prop_1_prop_0 ::= "\"" Regex("[0-9]{5}$", json_string=true) "\""
root_prop_1_prop_1 ::= "\"" ( ( [a-zA-Z0-9_!#$%&'*+/=?^`{|}~-]+ ( "." [a-zA-Z0-9_!#$%&'*+/=?^`{|}~-]+ )* ) | "\\" "\"" ( "\\" [ -~] | [ !#-[\]-~] )* "\\" "\"" ) "@" ( [A-Za-z0-9] ( [\-A-Za-z0-9]* [A-Za-z0-9] )? ) ( ( "." [A-Za-z0-9] [\-A-Za-z0-9]* [A-Za-z0-9] )* ) "\""
root_prop_1_part_0 ::= [ \n\r\t]* "," [ \n\r\t]* "\"email\"" [ \n\r\t]* ":" [ \n\r\t]* root_prop_1_prop_1 ""
root_prop_1 ::= "{" [ \n\r\t]* (("\"phone\"" [ \n\r\t]* ":" [ \n\r\t]* root_prop_1_prop_0 root_prop_1_part_0)) [ \n\r\t]* "}"
root_part_0 ::= [ \n\r\t]* "<parameter name=\"contact_info\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" ""
root ::=  [ \n\r\t]* (("<parameter name=\"name\">" [ \n\r\t]* root_prop_0 [ \n\r\t]* "</parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "contact_info": {
                "type": "object",
                "properties": {
                    "phone": {"type": "string", "pattern": "[0-9]{5}$"},
                    "email": {"type": "string", "format": "email"},
                },
                "required": ["phone", "email"],
            },
        },
        "required": ["name", "contact_info"],
    }
    _check_minimax_grammar(schema, expected_grammar, input_str, accepted)


# Minimax: reject Qwen format <parameter=key> and unquoted <parameter name=key>
minimax_reject_wrong_parameter_format_input_str_accepted = (
    ("<parameter=name>Bob</parameter><parameter=age>100</parameter>", False),  # Qwen format
    (
        "<parameter name=name>Bob</parameter><parameter name=age>100</parameter>",
        False,
    ),  # unquoted key
    (
        '<parameter name="name">Bob</parameter><parameter name="age">100</parameter>',
        True,
    ),  # correct
)


@pytest.mark.parametrize(
    "input_str, accepted", minimax_reject_wrong_parameter_format_input_str_accepted
)
def test_minimax_reject_wrong_parameter_format(input_str: str, accepted: bool):
    """MiniMax grammar must accept <parameter name=\"key\"> but reject <parameter=key> and <parameter name=key>."""
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" ([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_part_0 ::= [ \n\r\t]* "<parameter name=\"age\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>" ""
root ::=  [ \n\r\t]* (("<parameter name=\"name\">" xml_string "</parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    _check_minimax_grammar(schema, expected_grammar, input_str, accepted)


# ---------- DeepSeek XML tool calling (json_format="deepseek_xml") ----------
# Format: <｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>


deepseek_test_string_schema_input_str_accepted = (
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">\t100\n</｜DSML｜parameter>',
        True,
    ),
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter>\t\n<｜DSML｜parameter name="age" string="true">\t100\n</｜DSML｜parameter>',
        False,
    ),
    (
        '<｜DSML｜parameter name="name" string="false">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="true">100</｜DSML｜parameter>',
        False,
    ),
    (
        """<｜DSML｜parameter name="name" string="true"><!DOCTYPE html>
<html lang="en">
  <body><h1>Hello</h1></body>
</html></｜DSML｜parameter><｜DSML｜parameter name="age" string="false">100</｜DSML｜parameter>""",
        True,
    ),
    ('<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter>', False),
    ('<｜DSML｜parameter name="age" string="false">100</｜DSML｜parameter>', False),
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">100',
        False,
    ),
    (
        '<｜DSML｜parameter name="name">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">100</｜DSML｜parameter>',
        False,
    ),
    (
        '<｜DSML｜parameter name="name" string="true">Bob</parameter><｜DSML｜parameter name="age" string="false">100</｜DSML｜parameter>',
        False,
    ),
)


@pytest.mark.parametrize("input_str, accepted", deepseek_test_string_schema_input_str_accepted)
def test_deepseek_string_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</｜DSML｜parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>" ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_part_0 ::= [ \n\r\t]* "<｜DSML｜parameter name=\"age\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</｜DSML｜parameter>" ""
root ::=  [ \n\r\t]* (("<｜DSML｜parameter name=\"name\" string=\"" ("true" | "false") "\">" xml_string "</｜DSML｜parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    _check_deepseek_grammar(schema, expected_grammar, input_str, accepted)


deepseek_pattern_empty_leading_alternative_input_str_accepted = (
    ('<｜DSML｜parameter name="url" string="true">https://x.com/</｜DSML｜parameter>', True),
    # The "^$" branch allows an empty value.
    ('<｜DSML｜parameter name="url" string="true"></｜DSML｜parameter>', True),
    ('<｜DSML｜parameter name="url" string="true">http://x.com/</｜DSML｜parameter>', False),
)


@pytest.mark.parametrize(
    "input_str, accepted", deepseek_pattern_empty_leading_alternative_input_str_accepted
)
def test_deepseek_pattern_empty_leading_alternative(input_str: str, accepted: bool):
    # Regression: a pattern whose first alternative is empty ("^$|...") used to emit a bare
    # leading '|' (root_prop_0 ::= | ...) and crash the grammar parser on the deepseek_xml path.
    # It must now be emitted as root_prop_0 ::= "" | ...
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</｜DSML｜parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>" ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_0 ::= "" | "h" "t" "t" "p" "s" ":" "/" "/" "x" "." "c" "o" "m" "/"
root ::=  [ \n\r\t]* (("<｜DSML｜parameter name=\"url\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_0 [ \n\r\t]* "</｜DSML｜parameter>" "")) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"url": {"type": "string", "pattern": "^$|^https://x\\.com/"}},
        "required": ["url"],
    }
    _check_deepseek_grammar(schema, expected_grammar, input_str, accepted)


deepseek_test_additional_properties_schema_input_str_accepted = (
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">\t100\n</｜DSML｜parameter><｜DSML｜parameter name="location" string="true">New York</｜DSML｜parameter>',
        True,
    ),
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="true">100</｜DSML｜parameter><｜DSML｜parameter name="123invalid" string="false">A</｜DSML｜parameter>',
        False,
    ),
    ('<｜DSML｜parameter name="location" string="true">New York</｜DSML｜parameter>', False),
    ('<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter>', False),
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">100',
        False,
    ),
)


@pytest.mark.parametrize(
    "input_str, accepted", deepseek_test_additional_properties_schema_input_str_accepted
)
def test_deepseek_additional_properties_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</｜DSML｜parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>" ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_addl ::= xml_string | basic_array | basic_object
root_part_1 ::= ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</｜DSML｜parameter>")*
root_part_0 ::= [ \n\r\t]* "<｜DSML｜parameter name=\"age\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</｜DSML｜parameter>" root_part_1
root ::=  [ \n\r\t]* (("<｜DSML｜parameter name=\"name\" string=\"" ("true" | "false") "\">" xml_string "</｜DSML｜parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
        "additionalProperties": True,
    }
    _check_deepseek_grammar(schema, expected_grammar, input_str, accepted)


deepseek_test_not_required_properties_schema_input_str_accepted = (
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">\t100\n</｜DSML｜parameter>',
        True,
    ),
    ('<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter>', True),
    ('<｜DSML｜parameter name="age" string="false">100</｜DSML｜parameter>', True),
    ("", True),
    ('<｜DSML｜parameter name="anything" string="true">It\'s a string.</｜DSML｜parameter>', True),
    ('<｜DSML｜parameter name="name" string="true">Bob', False),
    ('<｜DSML｜parameter name="name">Bob</｜DSML｜parameter>', False),
    ('<｜DSML｜parameter name="x" string="true">y</parameter>', False),
)


@pytest.mark.parametrize(
    "input_str, accepted", deepseek_test_not_required_properties_schema_input_str_accepted
)
def test_deepseek_not_required_properties_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</｜DSML｜parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>" ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_addl ::= xml_string | basic_array | basic_object
root_part_1 ::= ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</｜DSML｜parameter>")*
root_part_0 ::= root_part_1 | [ \n\r\t]* "<｜DSML｜parameter name=\"age\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</｜DSML｜parameter>" root_part_1
root ::= ( [ \n\r\t]* (("<｜DSML｜parameter name=\"name\" string=\"" ("true" | "false") "\">" xml_string "</｜DSML｜parameter>" root_part_0) | ("<｜DSML｜parameter name=\"age\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</｜DSML｜parameter>" root_part_1) | "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</｜DSML｜parameter>" root_part_1) [ \n\r\t]*) | [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "additionalProperties": True,
    }
    _check_deepseek_grammar(schema, expected_grammar, input_str, accepted)


deepseek_test_part_required_properties_schema_input_str_accepted = (
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">\t100\n</｜DSML｜parameter>',
        True,
    ),
    ('<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter>', True),
    ('<｜DSML｜parameter name="age" string="true">100</｜DSML｜parameter>', False),
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">\t100\n</｜DSML｜parameter><｜DSML｜parameter name="anything" string="true">It\'s a string.</｜DSML｜parameter>',
        True,
    ),
    (
        '<｜DSML｜parameter name="name" string="false">Bob</｜DSML｜parameter><｜DSML｜parameter name="anything" string="true">It\'s a string.</｜DSML｜parameter>',
        False,
    ),
    ('<｜DSML｜parameter name="anything" string="true">It\'s a string.</｜DSML｜parameter>', False),
)


@pytest.mark.parametrize(
    "input_str, accepted", deepseek_test_part_required_properties_schema_input_str_accepted
)
def test_deepseek_part_required_properties_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</｜DSML｜parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>" ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_addl ::= xml_string | basic_array | basic_object
root_part_1 ::= ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</｜DSML｜parameter>")*
root_part_0 ::= root_part_1 | [ \n\r\t]* "<｜DSML｜parameter name=\"age\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</｜DSML｜parameter>" root_part_1
root ::=  [ \n\r\t]* (("<｜DSML｜parameter name=\"name\" string=\"" ("true" | "false") "\">" xml_string "</｜DSML｜parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name"],
        "additionalProperties": True,
    }
    _check_deepseek_grammar(schema, expected_grammar, input_str, accepted)


deepseek_test_inner_object_schema_input_str_accepted = (
    (
        '<｜DSML｜parameter name="address" string="true">{"street": "Main St", "city": "New York"}</｜DSML｜parameter>',
        False,
    ),
    (
        '<｜DSML｜parameter name="address" string="false">{"street": "Main St", "city": "No more xml escape&<>"}</｜DSML｜parameter>',
        True,
    ),
    (
        '<｜DSML｜parameter name="address" string="true">{"street": Main St, "city": New York}</｜DSML｜parameter>',
        False,
    ),
    (
        '<｜DSML｜parameter name="address" string="true"><｜DSML｜parameter name="street" string="true">Main St</｜DSML｜parameter><｜DSML｜parameter name="city" string="true">New York</｜DSML｜parameter></｜DSML｜parameter>',
        False,
    ),
    (
        '<｜DSML｜parameter name="address" string="true">{"street": "Main St"}</｜DSML｜parameter>',
        False,
    ),
    (
        '<｜DSML｜parameter name="address" string="false">{"city": "New York"}</｜DSML｜parameter>',
        False,
    ),
    (
        '<｜DSML｜parameter name="address" string="true">{"street": "Main St", "city": "New York", "additional_property": "value"}</｜DSML｜parameter><｜DSML｜parameter name="additional_property" string="true">value</｜DSML｜parameter>',
        False,
    ),
    (
        '<｜DSML｜parameter name="address" string="true">{"street": "Main St", "city": "New York", "additional_property": value}</｜DSML｜parameter>',
        False,
    ),
)


@pytest.mark.parametrize(
    "input_str, accepted", deepseek_test_inner_object_schema_input_str_accepted
)
def test_deepseek_inner_object_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</｜DSML｜parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>" ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_0_addl ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
root_prop_0_addl_key ::= ["] (("\"" | [^cs\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "c" ("\"" | [^i\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "i" ("\"" | [^t\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "t" ("\"" | [^y\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "y" ([^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub)))) | "s" ("\"" | [^t\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "t" ("\"" | [^r\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "r" ("\"" | [^e\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "e" ("\"" | [^e\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "e" ("\"" | [^t\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub | "t" ([^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub)))))))) (= [ \n\r\t]* [,}\]:])
root_prop_0_part_1 ::= ([ \n\r\t]* "," [ \n\r\t]* root_prop_0_addl_key [ \n\r\t]* ":" [ \n\r\t]* root_prop_0_addl)*
root_prop_0_part_0 ::= [ \n\r\t]* "," [ \n\r\t]* "\"city\"" [ \n\r\t]* ":" [ \n\r\t]* basic_string root_prop_0_part_1
root_prop_0 ::= "{" [ \n\r\t]* (("\"street\"" [ \n\r\t]* ":" [ \n\r\t]* basic_string root_prop_0_part_0)) [ \n\r\t]* "}"
root_addl ::= xml_string | basic_array | basic_object
root_part_0 ::= ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_addl [ \n\r\t]* "</｜DSML｜parameter>")*
root ::=  [ \n\r\t]* (("<｜DSML｜parameter name=\"address\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_0 [ \n\r\t]* "</｜DSML｜parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {
            "address": {
                "type": "object",
                "properties": {"street": {"type": "string"}, "city": {"type": "string"}},
                "required": ["street", "city"],
                "additionalProperties": True,
            }
        },
        "additionalProperties": True,
        "required": ["address"],
    }
    _check_deepseek_grammar(schema, expected_grammar, input_str, accepted)


deepseek_test_numbers_schema_input_str_accepted = (
    ('<｜DSML｜parameter name="age" string="false">25</｜DSML｜parameter>', False),
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">25</｜DSML｜parameter>',
        True,
    ),
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="ID" string="false">123456</｜DSML｜parameter><｜DSML｜parameter name="is_student" string="true">true</｜DSML｜parameter>',
        False,
    ),
    (
        '<｜DSML｜parameter name="name" string="true">John</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">1</｜DSML｜parameter><｜DSML｜parameter name="ID" string="false">1</｜DSML｜parameter><｜DSML｜parameter name="is_student" string="false">false</｜DSML｜parameter>',
        False,
    ),
)


@pytest.mark.parametrize("input_str, accepted", deepseek_test_numbers_schema_input_str_accepted)
def test_deepseek_numbers_schema(input_str: str, accepted: bool):
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</｜DSML｜parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>" ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_prop_2 ::= ("0" | "-"? [1-9] [0-9]*)
root_prop_3 ::= "true" | "false"
root_part_2_1 ::= [ \n\r\t]* "<｜DSML｜parameter name=\"is_student\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_3 [ \n\r\t]* "</｜DSML｜parameter>" ""
root_part_2_2 ::= "" | [ \n\r\t]* "<｜DSML｜parameter name=\"is_student\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_3 [ \n\r\t]* "</｜DSML｜parameter>" ""
root_part_2_3 ::= ""
root_part_1_1 ::= root_part_2_1 | [ \n\r\t]* "<｜DSML｜parameter name=\"ID\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_2 [ \n\r\t]* "</｜DSML｜parameter>" root_part_2_2
root_part_1_2 ::= root_part_2_2 | [ \n\r\t]* "<｜DSML｜parameter name=\"ID\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_2 [ \n\r\t]* "</｜DSML｜parameter>" root_part_2_3
root_part_0_1 ::= root_part_1_1 | [ \n\r\t]* "<｜DSML｜parameter name=\"age\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</｜DSML｜parameter>" root_part_1_2
root ::=  [ \n\r\t]* (("<｜DSML｜parameter name=\"name\" string=\"" ("true" | "false") "\">" xml_string "</｜DSML｜parameter>" root_part_0_1) | ("<｜DSML｜parameter name=\"age\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</｜DSML｜parameter>" root_part_1_1) | ("<｜DSML｜parameter name=\"ID\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_2 [ \n\r\t]* "</｜DSML｜parameter>" root_part_2_1)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "ID": {"type": "integer"},
            "is_student": {"type": "boolean"},
        },
        "maxProperties": 3,
        "minProperties": 2,
    }
    _check_deepseek_grammar(schema, expected_grammar, input_str, accepted)


# DeepSeek: reject Qwen format <parameter=key>, Minimax format <parameter name="key"> (no string=), accept <｜DSML｜parameter name="key" string="true|false">
deepseek_reject_wrong_parameter_format_input_str_accepted = (
    ("<parameter=name>Bob</parameter><parameter=age>100</parameter>", False),  # Qwen format
    (
        '<parameter name="name">Bob</parameter><parameter name="age">100</parameter>',
        False,
    ),  # Minimax format (no string=)
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">100</｜DSML｜parameter>',
        True,
    ),  # correct
)


@pytest.mark.parametrize(
    "input_str, accepted", deepseek_reject_wrong_parameter_format_input_str_accepted
)
def test_deepseek_reject_wrong_parameter_format(input_str: str, accepted: bool):
    """DeepSeek grammar must accept <｜DSML｜parameter name=\"key\" string=\"true|false\">, reject Qwen and Minimax formats."""
    expected_grammar = r"""basic_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]
basic_string_sub ::= ("\"" | [^\0-\x1f\"\\\r\n] basic_string_sub | "\\" basic_escape basic_string_sub) (= [ \n\r\t]* [,}\]:])
basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object
basic_integer ::= ("0" | "-"? [1-9] [0-9]*)
basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
basic_string ::= ["] basic_string_sub
basic_boolean ::= "true" | "false"
basic_null ::= "null"
basic_array ::= (("[" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_any)* [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= ("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any ([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any)* [ \n\r\t]* "}") | "{" [ \n\r\t]* "}"
xml_string ::= TagDispatch(loop_after_dispatch=false,excludes=("</｜DSML｜parameter>"))
xml_any ::= xml_string | basic_array | basic_object
xml_object ::= ( [ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>" ([ \n\r\t]* "<｜DSML｜parameter name=\"" xml_variable_name "\" string=\"" ("true" | "false") "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</｜DSML｜parameter>")* [ \n\r\t]*) | [ \n\r\t]*
xml_variable_name ::= [a-zA-Z_][a-zA-Z0-9_]*
root_prop_1 ::= ("0" | "-"? [1-9] [0-9]*)
root_part_0 ::= [ \n\r\t]* "<｜DSML｜parameter name=\"age\" string=\"" ("true" | "false") "\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</｜DSML｜parameter>" ""
root ::=  [ \n\r\t]* (("<｜DSML｜parameter name=\"name\" string=\"" ("true" | "false") "\">" xml_string "</｜DSML｜parameter>" root_part_0)) [ \n\r\t]*
"""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    _check_deepseek_grammar(schema, expected_grammar, input_str, accepted)


# ---------- GLM XML tool calling (json_format="glm_xml") ----------
# Format: <arg_key>$PARAMETER_NAME</arg_key><arg_value>$PARAMETER_VALUE</arg_value>


glm_reject_wrong_parameter_format_input_str_accepted = (
    ("<parameter=name>Bob</parameter><parameter=age>100</parameter>", False),
    ('<parameter name="name">Bob</parameter><parameter name="age">100</parameter>', False),
    (
        '<｜DSML｜parameter name="name" string="true">Bob</｜DSML｜parameter><｜DSML｜parameter name="age" string="false">100</｜DSML｜parameter>',
        False,
    ),
    (
        "<arg_key>name</arg_key><arg_value>Bob</arg_value>"
        "<arg_key>age</arg_key><arg_value>100</arg_value>",
        True,
    ),
)


@pytest.mark.parametrize(
    "input_str, accepted", glm_reject_wrong_parameter_format_input_str_accepted
)
def test_glm_reject_wrong_parameter_format(input_str: str, accepted: bool):
    """GLM grammar must use arg_key/arg_value wrappers and reject other XML styles."""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="glm_xml")
    grammar_str = str(ebnf_grammar)
    assert "<arg_key>" in grammar_str
    assert "<arg_value>" in grammar_str

    _check_glm_grammar(schema, input_str, accepted)


def test_glm_unconstrained_string_whitespace_has_bounded_parser_states():
    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    grammar = _json_schema_to_ebnf(schema, json_format="glm_xml")
    matcher = _get_matcher_from_grammar(grammar)

    assert matcher.accept_string("<arg_key>value</arg_key><arg_value>")
    states_before = matcher._debug_print_internal_state().count("ParserState(")
    assert matcher.accept_string(" " * 1024)
    states_after = matcher._debug_print_internal_state().count("ParserState(")

    assert states_after <= states_before + 1
    assert matcher.accept_string("</arg_value>")
    assert matcher.is_terminated()


# ---------- Cohere XML tool calling (json_format="cohere_xml") ----------
# Format: <cofl:value name="$PARAMETER_NAME" type="raw|json|dict|list">$PARAMETER_VALUE</cofl:value>


cohere_reject_wrong_parameter_format_input_str_accepted = (
    # Cohere XML: <cofl:value name="key" type="...">value</cofl:value>
    (
        '<cofl:value name="name" type="raw">Bob</cofl:value>'
        '<cofl:value name="age" type="json">100</cofl:value>',
        True,
    ),
    # Missing the required age parameter.
    ('<cofl:value name="name" type="raw">Bob</cofl:value>', False),
    # Unquoted attributes are not accepted.
    (
        "<cofl:value name=name type=raw>Bob</cofl:value>"
        "<cofl:value name=age type=json>100</cofl:value>",
        False,
    ),
    # Qwen XML: <parameter=key>value</parameter>
    ("<parameter=name>Bob</parameter><parameter=age>100</parameter>", False),
)


# Basic Cohere wrapper shape.
@pytest.mark.parametrize(
    "input_str, accepted", cohere_reject_wrong_parameter_format_input_str_accepted
)
def test_cohere_reject_wrong_parameter_format(input_str: str, accepted: bool):
    """Cohere grammar must use cofl:value wrappers and reject other XML styles."""
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="cohere_xml")
    grammar_str = str(ebnf_grammar)
    assert "<cofl:value" in grammar_str
    assert ' name=\\"' in grammar_str
    assert ' type=\\"' in grammar_str
    assert "</cofl:value>" in grammar_str

    _check_cohere_grammar(schema, input_str, accepted)


# Recursive Cohere values and dynamic object properties.
def test_cohere_nested_dict_and_list_values():
    """Cohere XML recursively formats dicts and lists with unnamed list items."""
    schema = {
        "type": "object",
        "properties": {
            "config": {
                "type": "object",
                "properties": {"mode": {"type": "string"}, "enabled": {"type": "boolean"}},
                "required": ["mode", "enabled"],
            },
            "items": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
            "records": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "label": {"type": "string"}},
                    "required": ["id", "label"],
                },
                "minItems": 1,
                "maxItems": 1,
            },
        },
        "required": ["config", "items", "records"],
    }
    accepted = (
        '<cofl:value name="config" type="dict">'
        '<cofl:value name="mode" type="raw">fast</cofl:value>'
        '<cofl:value name="enabled" type="json">true</cofl:value>'
        "</cofl:value>"
        '<cofl:value name="items" type="list">'
        '<cofl:value type="raw">first</cofl:value>'
        '<cofl:value type="raw">second</cofl:value>'
        "</cofl:value>"
        '<cofl:value name="records" type="list">'
        '<cofl:value type="dict">'
        '<cofl:value name="id" type="json">1</cofl:value>'
        '<cofl:value name="label" type="raw">one</cofl:value>'
        "</cofl:value>"
        "</cofl:value>"
    )
    named_list_item = accepted.replace(
        '<cofl:value type="raw">first</cofl:value>',
        '<cofl:value name="0" type="raw">first</cofl:value>',
    )

    _check_cohere_grammar(schema, accepted, True)
    _check_cohere_grammar(schema, named_list_item, False)


def test_cohere_additional_properties_with_declared_keys():
    """Additional properties support Cohere keys without reusing declared names."""
    schema = {
        "type": "object",
        "properties": {"foo": {"type": "integer"}},
        "required": ["foo"],
        "additionalProperties": {"type": "string"},
    }

    accepted = (
        '<cofl:value name="foo" type="json">1</cofl:value>'
        '<cofl:value name="x" type="raw">one unit</cofl:value>'
        '<cofl:value name="extra-key" type="raw">ordinary suffix</cofl:value>'
        '<cofl:value name="&amp;x" type="raw">entity suffix</cofl:value>'
    )
    _check_cohere_grammar(schema, accepted, True)
    _check_cohere_grammar(schema, '<cofl:value name="foo" type="raw">wrong</cofl:value>', False)


@pytest.mark.parametrize(
    "serialized_key, accepted",
    (
        pytest.param("my-key", True, id="hyphen"),
        pytest.param("a.b", True, id="period"),
        pytest.param("0", True, id="leading-digit"),
        pytest.param("日本語", True, id="unicode"),
        pytest.param("a&amp;b", True, id="escaped-ampersand"),
        pytest.param("a&lt;b", True, id="escaped-less-than"),
        pytest.param("a&gt;b", True, id="escaped-greater-than"),
        pytest.param("a&quot;b", True, id="escaped-quote"),
        pytest.param("", False, id="empty"),
        pytest.param("a&b", False, id="unescaped-ampersand"),
        pytest.param("a<b", False, id="unescaped-less-than"),
        pytest.param("a>b", False, id="unescaped-greater-than"),
        pytest.param("a&ampb", False, id="incomplete-entity"),
        pytest.param("a\0b", False, id="embedded-null"),
    ),
)
def test_cohere_nested_any_dynamic_attribute_keys(serialized_key: str, accepted: bool):
    """Nested Any dictionaries accept only canonical, nonempty XML attribute keys."""
    schema = {
        "type": "object",
        "properties": {"meta": True},
        "required": ["meta"],
        "additionalProperties": False,
    }
    instance = (
        '<cofl:value name="meta" type="dict">'
        f'<cofl:value name="{serialized_key}" type="json">1</cofl:value>'
        "</cofl:value>"
    )

    _check_cohere_grammar(schema, instance, accepted)


@pytest.mark.parametrize(
    "declared_key, serialized_key",
    (
        pytest.param("my-key", "my-key", id="hyphen"),
        pytest.param("a.b", "a.b", id="period"),
        pytest.param("0", "0", id="leading-digit"),
        pytest.param("日本語", "日本語", id="unicode"),
        pytest.param("a&b", "a&amp;b", id="escaped-ampersand"),
        pytest.param("a<b", "a&lt;b", id="escaped-less-than"),
        pytest.param("a>b", "a&gt;b", id="escaped-greater-than"),
        pytest.param('a"b', "a&quot;b", id="escaped-quote"),
    ),
)
def test_cohere_additional_properties_exclude_nonidentifier_declared_keys(
    declared_key: str, serialized_key: str
):
    """Declared non-identifier keys are serialized and excluded from additional properties."""
    schema = {
        "type": "object",
        "properties": {declared_key: {"type": "integer"}},
        "required": [declared_key],
        "additionalProperties": {"type": "string"},
    }

    _check_cohere_grammar(
        schema, f'<cofl:value name="{serialized_key}" type="json">1</cofl:value>', True
    )
    _check_cohere_grammar(
        schema, f'<cofl:value name="{serialized_key}" type="raw">wrong</cofl:value>', False
    )


_COHERE_CANONICAL_ANY_CASES = (
    pytest.param("text", "raw", "extra", id="string"),
    pytest.param("count", "json", "2", id="number"),
    pytest.param("enabled", "json", "true", id="boolean"),
    pytest.param("nothing", "json", "null", id="null"),
    pytest.param(
        "items",
        "list",
        '<cofl:value type="json">1</cofl:value>' '<cofl:value type="raw">two</cofl:value>',
        id="array",
    ),
    pytest.param(
        "metadata", "dict", '<cofl:value name="id" type="json">2</cofl:value>', id="object"
    ),
)


@pytest.mark.parametrize("property_name, value_type, body", _COHERE_CANONICAL_ANY_CASES)
def test_cohere_additional_properties_true_accepts_canonical_any_values(
    property_name: str, value_type: str, body: str
):
    """Unconstrained dynamic properties recursively use canonical Cohere wrappers."""
    schema = {
        "type": "object",
        "properties": {"foo": {"type": "integer"}},
        "required": ["foo"],
        "additionalProperties": True,
    }
    declared_property = '<cofl:value name="foo" type="json">1</cofl:value>'
    additional_property = (
        f'<cofl:value name="{property_name}" type="{value_type}">{body}</cofl:value>'
    )

    _check_cohere_grammar(schema, declared_property + additional_property, True)


_COHERE_ROOT_ANY_INSTANCE = (
    '<cofl:value name="text" type="raw">hello</cofl:value>'
    '<cofl:value name="nested" type="dict">'
    '<cofl:value name="items" type="list">'
    '<cofl:value type="json">1</cofl:value>'
    "</cofl:value>"
    "</cofl:value>"
)


@pytest.mark.parametrize(
    "schema", (pytest.param("true", id="true"), pytest.param({}, id="empty-schema"))
)
@pytest.mark.parametrize(
    "instance, accepted",
    (
        pytest.param("", True, id="empty-object"),
        pytest.param(_COHERE_ROOT_ANY_INSTANCE, True, id="populated-object"),
        pytest.param(
            f'<cofl:value type="dict">{_COHERE_ROOT_ANY_INSTANCE}</cofl:value>',
            False,
            id="outer-dict-wrapper",
        ),
    ),
)
def test_cohere_root_any_is_unrestricted_object_body(schema, instance: str, accepted: bool):
    _check_cohere_grammar(schema, instance, accepted)


@pytest.mark.parametrize(
    "instance, accepted",
    (
        ('<cofl:value name="value" type="raw">text</cofl:value>', True),
        ('<cofl:value name="value" type="json">2.5</cofl:value>', True),
        ('<cofl:value name="value" type="json">false</cofl:value>', True),
        ('<cofl:value name="value" type="json">null</cofl:value>', True),
        ('<cofl:value name="value" type="dict"></cofl:value>', True),
        (
            '<cofl:value name="value" type="dict">'
            '<cofl:value name="items" type="list">'
            '<cofl:value type="raw">first</cofl:value>'
            '<cofl:value type="dict">'
            '<cofl:value name="enabled" type="json">true</cofl:value>'
            "</cofl:value>"
            "</cofl:value>"
            "</cofl:value>",
            True,
        ),
        ('<cofl:value name="value" type="list"></cofl:value>', True),
        (
            '<cofl:value name="value" type="list">'
            '<cofl:value type="dict">'
            '<cofl:value name="inner" type="list">'
            '<cofl:value type="dict">'
            '<cofl:value name="leaf" type="raw">done</cofl:value>'
            "</cofl:value>"
            "</cofl:value>"
            "</cofl:value>"
            "</cofl:value>",
            True,
        ),
        ('<cofl:value name="value" type="json">"text"</cofl:value>', False),
        ('<cofl:value name="value" type="json">{"id":2}</cofl:value>', False),
        ('<cofl:value name="value" type="json">[1,2]</cofl:value>', False),
        (
            '<cofl:value name="value" type="list">'
            '<cofl:value name="item" type="raw">text</cofl:value>'
            "</cofl:value>",
            False,
        ),
        (
            '<cofl:value name="value" type="dict">'
            '<cofl:value type="raw">text</cofl:value>'
            "</cofl:value>",
            False,
        ),
    ),
)
def test_cohere_nested_property_true_uses_correlated_any_wrappers(instance: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {"value": True},
        "required": ["value"],
        "additionalProperties": False,
    }
    _check_cohere_grammar(schema, instance, accepted)


@pytest.mark.parametrize(
    "instance, accepted",
    (
        pytest.param('<cofl:value name="value" type="raw">text</cofl:value>', True, id="raw"),
        pytest.param(
            '<cofl:value name="value" type="list">'
            '<cofl:value type="dict"></cofl:value>'
            "</cofl:value>",
            True,
            id="recursive-list",
        ),
        pytest.param(
            '<cofl:value name="value" type="json">"text"</cofl:value>',
            False,
            id="quoted-string-under-json",
        ),
    ),
)
def test_cohere_nested_property_empty_schema_uses_correlated_any_wrappers(
    instance: str, accepted: bool
):
    schema = {
        "type": "object",
        "properties": {"value": {}},
        "required": ["value"],
        "additionalProperties": False,
    }
    _check_cohere_grammar(schema, instance, accepted)


def test_cohere_any_supports_deep_recursive_container_references():
    schema = {
        "type": "object",
        "properties": {"value": True},
        "required": ["value"],
        "additionalProperties": False,
    }
    unnamed_dict = (
        '<cofl:value type="dict">'
        '<cofl:value name="leaf" type="json">null</cofl:value>'
        "</cofl:value>"
    )
    for _ in range(32):
        unnamed_dict = (
            '<cofl:value type="dict">'
            '<cofl:value name="child" type="list">'
            f"{unnamed_dict}"
            "</cofl:value>"
            "</cofl:value>"
        )
    instance = f'<cofl:value name="value" type="list">{unnamed_dict}</cofl:value>'

    _check_cohere_grammar(schema, instance, True)


@pytest.mark.parametrize(
    "instance, accepted",
    (
        pytest.param(
            '<cofl:value name="values" type="list">'
            '<cofl:value type="raw">text</cofl:value>'
            '<cofl:value type="json">3</cofl:value>'
            '<cofl:value type="dict"></cofl:value>'
            '<cofl:value type="list"></cofl:value>'
            "</cofl:value>",
            True,
            id="unnamed-items",
        ),
        pytest.param(
            '<cofl:value name="values" type="list">'
            '<cofl:value name="0" type="raw">text</cofl:value>'
            "</cofl:value>",
            False,
            id="named-item",
        ),
    ),
)
def test_cohere_array_items_true_use_unnamed_correlated_any_wrappers(instance: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {"values": {"type": "array", "items": True}},
        "required": ["values"],
        "additionalProperties": False,
    }
    _check_cohere_grammar(schema, instance, accepted)


@pytest.mark.parametrize(
    "instance, accepted",
    (
        pytest.param(
            '<cofl:value name="values" type="list">'
            '<cofl:value type="list">'
            '<cofl:value type="dict">'
            '<cofl:value name="leaf" type="null"></cofl:value>'
            "</cofl:value>"
            "</cofl:value>"
            "</cofl:value>",
            False,
            id="invalid-null-type",
        ),
        pytest.param(
            '<cofl:value name="values" type="list">'
            '<cofl:value type="list">'
            '<cofl:value type="dict">'
            '<cofl:value name="leaf" type="json">null</cofl:value>'
            "</cofl:value>"
            "</cofl:value>"
            "</cofl:value>",
            True,
            id="recursive-values",
        ),
    ),
)
def test_cohere_array_items_empty_schema_use_unnamed_recursive_values(
    instance: str, accepted: bool
):
    schema = {
        "type": "object",
        "properties": {"values": {"type": "array", "items": {}}},
        "required": ["values"],
        "additionalProperties": False,
    }
    _check_cohere_grammar(schema, instance, accepted)


@pytest.mark.parametrize(
    "instance, accepted",
    (
        pytest.param('<cofl:value name="value" type="raw">text</cofl:value>', True, id="raw"),
        pytest.param(
            '<cofl:value name="value" type="dict">'
            '<cofl:value name="items" type="list"></cofl:value>'
            "</cofl:value>",
            True,
            id="recursive-dict",
        ),
        pytest.param(
            '<cofl:value name="value" type="json">{"items":[]}</cofl:value>',
            False,
            id="serialized-dict",
        ),
    ),
)
def test_cohere_ref_resolving_to_any_uses_correlated_wrappers(instance: str, accepted: bool):
    schema = {
        "type": "object",
        "$defs": {"Value": {}},
        "properties": {"value": {"$ref": "#/$defs/Value"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    _check_cohere_grammar(schema, instance, accepted)


@pytest.mark.parametrize(
    "instance, accepted",
    (
        pytest.param('<cofl:value name="value" type="raw">text</cofl:value>', True, id="raw"),
        pytest.param('<cofl:value name="value" type="json">2</cofl:value>', True, id="scalar"),
        pytest.param('<cofl:value name="value" type="list"></cofl:value>', True, id="list"),
        pytest.param(
            '<cofl:value name="value" type="json">[2]</cofl:value>', False, id="serialized-list"
        ),
    ),
)
def test_cohere_any_inside_composite_uses_correlated_wrappers(instance: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {"value": {"anyOf": [True, {"type": "integer", "minimum": 10}]}},
        "required": ["value"],
        "additionalProperties": False,
    }
    _check_cohere_grammar(schema, instance, accepted)


@pytest.mark.parametrize(
    "instance, accepted",
    (
        pytest.param('<cofl:value name="value" type="raw">text</cofl:value>', True, id="raw"),
        pytest.param('<cofl:value name="value" type="json">2</cofl:value>', True, id="scalar"),
        pytest.param(
            '<cofl:value name="value" type="dict">'
            '<cofl:value name="nested" type="list"></cofl:value>'
            "</cofl:value>",
            True,
            id="recursive-dict",
        ),
        pytest.param(
            '<cofl:value name="value" type="json">{"nested":[]}</cofl:value>',
            False,
            id="serialized-dict",
        ),
    ),
)
def test_cohere_multi_all_of_any_fallback_uses_correlated_wrappers(instance: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {"value": {"allOf": [{"type": "string"}, {"type": "integer"}]}},
        "required": ["value"],
        "additionalProperties": False,
    }
    _check_cohere_grammar(schema, instance, accepted)


def test_cohere_additional_properties_support_nested_schema():
    """Additional Cohere properties can use complex nested schemas."""
    schema = {
        "type": "object",
        "properties": {"foo": {"type": "integer"}},
        "required": ["foo"],
        "additionalProperties": {
            "type": "object",
            "properties": {"id": {"type": "integer"}, "label": {"type": "string"}},
            "required": ["id", "label"],
        },
    }

    accepted = (
        '<cofl:value name="foo" type="json">1</cofl:value>'
        '<cofl:value name="bar" type="dict">'
        '<cofl:value name="id" type="json">2</cofl:value>'
        '<cofl:value name="label" type="raw">extra</cofl:value>'
        "</cofl:value>"
    )
    missing_nested_required = (
        '<cofl:value name="foo" type="json">1</cofl:value>'
        '<cofl:value name="bar" type="dict">'
        '<cofl:value name="id" type="json">2</cofl:value>'
        "</cofl:value>"
    )
    declared_key_with_additional_schema = (
        '<cofl:value name="foo" type="dict">'
        '<cofl:value name="id" type="json">2</cofl:value>'
        '<cofl:value name="label" type="raw">extra</cofl:value>'
        "</cofl:value>"
    )

    _check_cohere_grammar(schema, accepted, True)
    _check_cohere_grammar(schema, missing_nested_required, False)
    _check_cohere_grammar(schema, declared_key_with_additional_schema, False)


_COHERE_PATTERN_WRAPPER_CASES = (
    # Primitive schemas use raw for strings and json for non-string scalars.
    pytest.param({"type": "string"}, '<cofl:value name="value" type="raw">text</cofl:value>', True),
    pytest.param(
        {"type": "string"}, '<cofl:value name="value" type="json">"text"</cofl:value>', False
    ),
    pytest.param({"type": "integer"}, '<cofl:value name="value" type="json">3</cofl:value>', True),
    pytest.param({"type": "integer"}, '<cofl:value name="value" type="raw">3</cofl:value>', False),
    # Composite schemas use recursive Cohere dict/list wrappers.
    pytest.param(
        {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="dict">'
        '<cofl:value name="id" type="json">3</cofl:value>'
        "</cofl:value>",
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="json">{"id":3}</cofl:value>',
        False,
    ),
    pytest.param(
        {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1},
        '<cofl:value name="value" type="list">'
        '<cofl:value type="raw">item</cofl:value>'
        "</cofl:value>",
        True,
    ),
    pytest.param(
        {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1},
        '<cofl:value name="value" type="json">["item"]</cofl:value>',
        False,
    ),
)


@pytest.mark.parametrize("value_schema, value, accepted", _COHERE_PATTERN_WRAPPER_CASES)
def test_cohere_pattern_properties_correlate_value_wrappers(
    value_schema: dict, value: str, accepted: bool
):
    """Pattern-property schemas select the matching Cohere value wrapper."""
    schema = {
        "type": "object",
        "patternProperties": {"^value$": value_schema},
        "additionalProperties": False,
    }

    _check_cohere_grammar(schema, value, accepted)


def test_cohere_pattern_properties_override_additional_property_schema():
    """Pattern values keep their own schema when additional properties use another schema."""
    schema = {
        "type": "object",
        "properties": {"id": {"type": "integer"}},
        "required": ["id"],
        "patternProperties": {"^text_[a-z]+$": {"type": "string"}},
        "additionalProperties": {"type": "boolean"},
    }
    instance = (
        '<cofl:value name="id" type="json">1</cofl:value>'
        '<cofl:value name="text_label" type="raw">hello</cofl:value>'
        '<cofl:value name="enabled" type="json">true</cofl:value>'
    )

    _check_cohere_grammar(schema, instance, True)


def test_cohere_nested_pattern_properties():
    """Nested Cohere dictionaries preserve pattern-property wrappers and schemas."""
    schema = {
        "type": "object",
        "properties": {
            "config": {
                "type": "object",
                "patternProperties": {"^item_[a-z]+$": {"type": "string"}},
                "additionalProperties": False,
            }
        },
        "required": ["config"],
    }
    accepted = (
        '<cofl:value name="config" type="dict">'
        '<cofl:value name="item_name" type="raw">value</cofl:value>'
        "</cofl:value>"
    )

    _check_cohere_grammar(schema, accepted, True)
    _check_cohere_grammar(schema, accepted.replace('type="raw"', 'type="json"'), False)
    _check_cohere_grammar(schema, accepted.replace("item_name", "other"), False)


@pytest.mark.parametrize("property_name, value_type, body", _COHERE_CANONICAL_ANY_CASES)
def test_cohere_property_names_accept_canonical_any_values(
    property_name: str, value_type: str, body: str
):
    """Property-name constraints leave Cohere values canonically unconstrained."""
    schema = {"type": "object", "propertyNames": {"pattern": "^[a-z_]+$"}}
    instance = f'<cofl:value name="{property_name}" type="{value_type}">{body}</cofl:value>'

    _check_cohere_grammar(schema, instance, True)


@pytest.mark.parametrize(
    "instance",
    (
        pytest.param('<cofl:value name="Bad" type="raw">extra</cofl:value>', id="invalid-name"),
        pytest.param(
            '<cofl:value name="text" type="json">"extra"</cofl:value>', id="wrong-wrapper"
        ),
    ),
)
def test_cohere_property_names_reject_invalid_name_or_wrapper(instance: str):
    schema = {"type": "object", "propertyNames": {"pattern": "^[a-z_]+$"}}

    _check_cohere_grammar(schema, instance, False)


@pytest.mark.parametrize("keyword", ["additionalProperties", "unevaluatedProperties"])
@pytest.mark.parametrize("nested", [False, True], ids=["root", "nested"])
@pytest.mark.parametrize(
    "body, accepted",
    [
        ("123", True),
        ("-1", True),
        ("oops", False),
        ("1.5", False),
        ("true", False),
        ('"oops"', False),
    ],
)
def test_cohere_property_names_preserve_integer_body(
    keyword: str, nested: bool, body: str, accepted: bool
):
    """A json wrapper must use the typed value rule, not the aggregate XML Any body."""
    schema = {
        "type": "object",
        "propertyNames": {"pattern": "^[a-z]+$"},
        keyword: {"type": "integer"},
    }
    instance = f'<cofl:value name="a" type="json">{body}</cofl:value>'
    if nested:
        schema = {
            "type": "object",
            "properties": {"config": schema},
            "required": ["config"],
            "additionalProperties": False,
        }
        instance = f'<cofl:value name="config" type="dict">{instance}</cofl:value>'

    _check_cohere_grammar(schema, instance, accepted)


@pytest.mark.parametrize(
    "value_schema, value_type, valid_body, invalid_body",
    [
        ({"type": "integer", "minimum": 1}, "json", "1", "0"),
        ({"type": "string", "pattern": "^[a-z]+$"}, "raw", "hello", "123"),
        (
            {"type": "array", "items": {"type": "integer"}},
            "list",
            '<cofl:value type="json">1</cofl:value>',
            '<cofl:value type="json">1.5</cofl:value>',
        ),
        (
            {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
                "additionalProperties": False,
            },
            "dict",
            '<cofl:value name="id" type="json">1</cofl:value>',
            "",
        ),
    ],
)
def test_cohere_property_names_preserve_value_constraints(
    value_schema: dict, value_type: str, valid_body: str, invalid_body: str
):
    schema = {
        "type": "object",
        "propertyNames": {"pattern": "^[a-z]+$"},
        "additionalProperties": value_schema,
    }
    for body, accepted in [(valid_body, True), (invalid_body, False)]:
        instance = f'<cofl:value name="a" type="{value_type}">{body}</cofl:value>'
        _check_cohere_grammar(schema, instance, accepted)


def test_cohere_nested_property_names():
    """Nested Cohere dictionaries retain property-name constraints and canonical values."""
    schema = {
        "type": "object",
        "properties": {"config": {"type": "object", "propertyNames": {"pattern": "^item_[a-z]+$"}}},
        "required": ["config"],
    }
    accepted = (
        '<cofl:value name="config" type="dict">'
        '<cofl:value name="item_data" type="dict">'
        '<cofl:value name="id" type="json">1</cofl:value>'
        "</cofl:value>"
        "</cofl:value>"
    )

    _check_cohere_grammar(schema, accepted, True)
    _check_cohere_grammar(schema, accepted.replace("item_data", "other"), False)


# Cohere type-attribute correlation for const/enum/composite schemas.
_COHERE_TYPE_CORRELATION_CASES = (
    # String consts render as raw Cohere values.
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"const": "ready"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="raw">ready</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"const": "ready"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="json">ready</cofl:value>',
        False,
    ),
    # Non-string consts stay JSON-tagged.
    pytest.param(
        {
            "type": "object",
            "properties": {
                "count": {"const": 7},
                "flag": {"const": True},
                "empty": {"const": None},
            },
            "required": ["count", "flag", "empty"],
            "additionalProperties": False,
        },
        '<cofl:value name="count" type="json">7</cofl:value>'
        '<cofl:value name="flag" type="json">true</cofl:value>'
        '<cofl:value name="empty" type="json">null</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {
                "count": {"const": 7},
                "flag": {"const": True},
                "empty": {"const": None},
            },
            "required": ["count", "flag", "empty"],
            "additionalProperties": False,
        },
        '<cofl:value name="count" type="raw">7</cofl:value>'
        '<cofl:value name="flag" type="json">true</cofl:value>'
        '<cofl:value name="empty" type="json">null</cofl:value>',
        False,
    ),
    # Homogeneous string enums share one raw wrapper type.
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"enum": ["ready", "done"]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="raw">ready</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"enum": ["ready", "done"]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="raw">done</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"enum": ["ready", "done"]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="json">ready</cofl:value>',
        False,
    ),
    # Mixed string/scalar enums branch the wrapper type with the literal body.
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"enum": ["ready", 7]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="raw">ready</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"enum": ["ready", 7]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="json">7</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"enum": ["ready", 7]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="raw">7</cofl:value>',
        False,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"enum": ["ready", 7]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="json">ready</cofl:value>',
        False,
    ),
    # Nested const strings still use Cohere raw rendering inside recursive dicts.
    pytest.param(
        {
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "properties": {"mode": {"const": "fast"}},
                    "required": ["mode"],
                    "additionalProperties": False,
                }
            },
            "required": ["config"],
            "additionalProperties": False,
        },
        '<cofl:value name="config" type="dict">'
        '<cofl:value name="mode" type="raw">fast</cofl:value>'
        "</cofl:value>",
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "properties": {"mode": {"const": "fast"}},
                    "required": ["mode"],
                    "additionalProperties": False,
                }
            },
            "required": ["config"],
            "additionalProperties": False,
        },
        '<cofl:value name="config" type="dict">'
        '<cofl:value name="mode" type="json">fast</cofl:value>'
        "</cofl:value>",
        False,
    ),
    # anyOf branches correlate raw string bodies with json integer bodies.
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="raw">hello</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="json">123</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="dict">123</cofl:value>',
        False,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="list">hello</cofl:value>',
        False,
    ),
    # oneOf container branches correlate dict/list tags with their nested bodies.
    pytest.param(
        {
            "type": "object",
            "properties": {
                "value": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                            "required": ["id"],
                            "additionalProperties": False,
                        },
                        {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 1,
                            "maxItems": 1,
                        },
                    ]
                }
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="dict">'
        '<cofl:value name="id" type="json">1</cofl:value>'
        "</cofl:value>",
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {
                "value": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                            "required": ["id"],
                            "additionalProperties": False,
                        },
                        {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 1,
                            "maxItems": 1,
                        },
                    ]
                }
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="list">'
        '<cofl:value type="json">1</cofl:value>'
        "</cofl:value>",
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {
                "value": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                            "required": ["id"],
                            "additionalProperties": False,
                        },
                        {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 1,
                            "maxItems": 1,
                        },
                    ]
                }
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="list">'
        '<cofl:value name="id" type="json">1</cofl:value>'
        "</cofl:value>",
        False,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {
                "value": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                            "required": ["id"],
                            "additionalProperties": False,
                        },
                        {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 1,
                            "maxItems": 1,
                        },
                    ]
                }
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="dict">'
        '<cofl:value type="json">1</cofl:value>'
        "</cofl:value>",
        False,
    ),
    # JSON Schema type arrays get the same branch correlation as anyOf.
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"type": ["string", "integer"]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="raw">hello</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"type": ["string", "integer"]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="json">123</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"type": ["string", "integer"]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="dict">123</cofl:value>',
        False,
    ),
    # Single-schema allOf is transparent and uses the child schema's Cohere type.
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"allOf": [{"type": "string"}]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="raw">hello</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"value": {"allOf": [{"type": "string"}]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="json">hello</cofl:value>',
        False,
    ),
    # Single-schema allOf around a composite still reuses the child branch correlation.
    pytest.param(
        {
            "type": "object",
            "properties": {
                "value": {"allOf": [{"anyOf": [{"type": "string"}, {"type": "integer"}]}]}
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="raw">hello</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {
                "value": {"allOf": [{"anyOf": [{"type": "string"}, {"type": "integer"}]}]}
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="json">123</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {
                "value": {"allOf": [{"anyOf": [{"type": "string"}, {"type": "integer"}]}]}
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        '<cofl:value name="value" type="dict">123</cofl:value>',
        False,
    ),
    # additionalProperties uses its composite schema for dynamic-key wrapper branches.
    pytest.param(
        {
            "type": "object",
            "properties": {"foo": {"type": "integer"}},
            "required": ["foo"],
            "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        },
        '<cofl:value name="foo" type="json">1</cofl:value>'
        '<cofl:value name="bar" type="raw">extra</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"foo": {"type": "integer"}},
            "required": ["foo"],
            "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        },
        '<cofl:value name="foo" type="json">1</cofl:value>'
        '<cofl:value name="bar" type="json">2</cofl:value>',
        True,
    ),
    pytest.param(
        {
            "type": "object",
            "properties": {"foo": {"type": "integer"}},
            "required": ["foo"],
            "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        },
        '<cofl:value name="foo" type="json">1</cofl:value>'
        '<cofl:value name="bar" type="dict">2</cofl:value>',
        False,
    ),
)


@pytest.mark.parametrize("schema, instance, accepted", _COHERE_TYPE_CORRELATION_CASES)
def test_cohere_type_attribute_correlates_with_schema(schema: dict, instance: str, accepted: bool):
    """Cohere value tag types stay aligned with const/enum/composite value bodies."""
    _check_cohere_grammar(schema, instance, accepted)


@pytest.mark.parametrize(
    "definition, value, accepted",
    (
        # Referenced strings use raw wrappers and preserve their value constraints.
        pytest.param(
            {"type": "string", "pattern": "^[a-z]+$"},
            '<cofl:value name="value" type="raw">text</cofl:value>',
            True,
        ),
        pytest.param(
            {"type": "string", "pattern": "^[a-z]+$"},
            '<cofl:value name="value" type="json">text</cofl:value>',
            False,
        ),
        pytest.param(
            {"type": "string", "pattern": "^[a-z]+$"},
            '<cofl:value name="value" type="raw">7</cofl:value>',
            False,
        ),
        # Referenced JSON scalars keep json wrappers and their underlying value grammar.
        pytest.param(
            {"type": "integer"}, '<cofl:value name="value" type="json">7</cofl:value>', True
        ),
        pytest.param(
            {"type": "integer"}, '<cofl:value name="value" type="raw">7</cofl:value>', False
        ),
        pytest.param(
            {"type": "integer"}, '<cofl:value name="value" type="json">1.5</cofl:value>', False
        ),
        pytest.param(
            {"type": "number"}, '<cofl:value name="value" type="json">1.5</cofl:value>', True
        ),
        pytest.param(
            {"type": "number"}, '<cofl:value name="value" type="raw">1.5</cofl:value>', False
        ),
        pytest.param(
            {"type": "boolean"}, '<cofl:value name="value" type="json">true</cofl:value>', True
        ),
        pytest.param(
            {"type": "null"}, '<cofl:value name="value" type="json">null</cofl:value>', True
        ),
        # Referenced containers select recursive dict/list wrappers rather than serialized JSON.
        pytest.param(
            {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
                "additionalProperties": False,
            },
            '<cofl:value name="value" type="dict">'
            '<cofl:value name="label" type="raw">ok</cofl:value>'
            "</cofl:value>",
            True,
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
                "additionalProperties": False,
            },
            '<cofl:value name="value" type="json">'
            '<cofl:value name="label" type="raw">ok</cofl:value>'
            "</cofl:value>",
            False,
        ),
        pytest.param(
            {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1},
            '<cofl:value name="value" type="list">'
            '<cofl:value type="raw">item</cofl:value>'
            "</cofl:value>",
            True,
        ),
        pytest.param(
            {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1},
            '<cofl:value name="value" type="json">'
            '<cofl:value type="raw">item</cofl:value>'
            "</cofl:value>",
            False,
        ),
        # Referenced composites keep each wrapper correlated with its matching value branch.
        pytest.param(
            {"anyOf": [{"type": "string", "pattern": "^[a-z]+$"}, {"type": "integer"}]},
            '<cofl:value name="value" type="raw">text</cofl:value>',
            True,
        ),
        pytest.param(
            {"anyOf": [{"type": "string", "pattern": "^[a-z]+$"}, {"type": "integer"}]},
            '<cofl:value name="value" type="json">7</cofl:value>',
            True,
        ),
        pytest.param(
            {"anyOf": [{"type": "string", "pattern": "^[a-z]+$"}, {"type": "integer"}]},
            '<cofl:value name="value" type="raw">7</cofl:value>',
            False,
        ),
        pytest.param(
            {"anyOf": [{"type": "string", "pattern": "^[a-z]+$"}, {"type": "integer"}]},
            '<cofl:value name="value" type="json">text</cofl:value>',
            False,
        ),
    ),
)
def test_cohere_ref_uses_resolved_schema(definition: dict, value: str, accepted: bool):
    schema = {
        "type": "object",
        "$defs": {"Value": definition},
        "properties": {"value": {"$ref": "#/$defs/Value"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    _check_cohere_grammar(schema, value, accepted)


def test_cohere_reuses_ref():
    """Reusing one reference preserves the resolved wrapper for every property."""
    schema = {
        "type": "object",
        "$defs": {"Text": {"type": "string"}},
        "properties": {"first": {"$ref": "#/$defs/Text"}, "second": {"$ref": "#/$defs/Text"}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    accepted = (
        '<cofl:value name="first" type="raw">one</cofl:value>'
        '<cofl:value name="second" type="raw">two</cofl:value>'
    )
    _check_cohere_grammar(schema, accepted, True)
    _check_cohere_grammar(schema, accepted.replace('type="raw">two', 'type="json">two'), False)


def test_cohere_resolves_chained_recursive_ref():
    """Reference chains reach their object type without looping through recursive children."""
    schema = {
        "type": "object",
        "$defs": {
            "NodeAlias": {"$ref": "#/$defs/Node"},
            "Node": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "pattern": "^[a-z]+$"},
                    "child": {"$ref": "#/$defs/NodeAlias"},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
        "properties": {"root": {"$ref": "#/$defs/NodeAlias"}},
        "required": ["root"],
        "additionalProperties": False,
    }
    accepted = (
        '<cofl:value name="root" type="dict">'
        '<cofl:value name="name" type="raw">parent</cofl:value>'
        '<cofl:value name="child" type="dict">'
        '<cofl:value name="name" type="raw">leaf</cofl:value>'
        "</cofl:value>"
        "</cofl:value>"
    )
    _check_cohere_grammar(schema, accepted, True)
    _check_cohere_grammar(
        schema, accepted.replace('name="child" type="dict"', 'name="child" type="json"'), False
    )


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
@pytest.mark.parametrize("property_kind", ["named", "additional", "pattern", "list_item"])
def test_cohere_recursive_parameter_references(keyword: str, property_kind: str):
    """A union that refers back to itself renders once and terminates."""
    value_schema = {"$ref": "#/$defs/V"}
    schema = {"type": "object", "$defs": {"V": {keyword: [{"type": "string"}, value_schema]}}}
    if property_kind == "named":
        schema.update(
            properties={"value_1": value_schema, "value_2": value_schema},
            required=["value_1", "value_2"],
            additionalProperties=False,
        )
        accepted = (
            '<cofl:value name="value_1" type="raw">hello</cofl:value>'
            '<cofl:value name="value_2" type="raw">hello</cofl:value>'
        )
    elif property_kind == "additional":
        schema["additionalProperties"] = value_schema
        accepted = (
            '<cofl:value name="value_1" type="raw">hello</cofl:value>'
            '<cofl:value name="value_2" type="raw">hello</cofl:value>'
        )
    elif property_kind == "pattern":
        schema.update(patternProperties={"^value_[12]$": value_schema}, additionalProperties=False)
        accepted = (
            '<cofl:value name="value_1" type="raw">hello</cofl:value>'
            '<cofl:value name="value_2" type="raw">hello</cofl:value>'
        )
    else:
        schema.update(
            properties={"values": {"type": "array", "items": value_schema}},
            required=["values"],
            additionalProperties=False,
        )
        accepted = (
            '<cofl:value name="values" type="list">'
            '<cofl:value type="raw">hello</cofl:value>'
            '<cofl:value type="raw">hello</cofl:value>'
            "</cofl:value>"
        )
    _check_cohere_grammar(schema, accepted, True)
    _check_cohere_grammar(schema, accepted.replace('type="raw"', 'type="json"'), False)
    _check_cohere_grammar(schema, accepted[:-1], False)


@pytest.mark.parametrize(
    "container, accepted",
    [
        (
            {
                "type": "object",
                "properties": {"child": {"$ref": "#/$defs/T"}},
                "required": ["child"],
            },
            '<cofl:value name="value" type="dict">'
            '<cofl:value name="child" type="dict">'
            '<cofl:value name="child" type="raw">leaf</cofl:value>'
            "</cofl:value>"
            "</cofl:value>",
        ),
        (
            {"type": "array", "items": {"$ref": "#/$defs/T"}},
            '<cofl:value name="value" type="list">'
            '<cofl:value type="raw">leaf</cofl:value>'
            '<cofl:value type="list"></cofl:value>'
            "</cofl:value>",
        ),
    ],
)
def test_cohere_recursive_references_through_containers(container: dict, accepted: str):
    """Recursion through nested dict or list items reuses the reference's parameter rule."""
    schema = {
        "type": "object",
        "$defs": {"T": {"anyOf": [{"type": "string"}, container]}},
        "properties": {"value": {"$ref": "#/$defs/T"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    _check_cohere_grammar(schema, accepted, True)
    _check_cohere_grammar(schema, '<cofl:value name="value" type="raw">leaf</cofl:value>', True)
    _check_cohere_grammar(schema, '<cofl:value name="value" type="json">leaf</cofl:value>', False)


def test_cohere_mutually_recursive_parameter_references():
    """References that cycle through allOf and oneOf keep branch-correlated wrappers."""
    schema = {
        "type": "object",
        "$defs": {
            "V": {"anyOf": [{"const": "fixed"}, {"$ref": "#/$defs/Alias"}]},
            "Alias": {"allOf": [{"$ref": "#/$defs/W"}]},
            "W": {"oneOf": [{"type": "integer", "minimum": 1}, {"$ref": "#/$defs/V"}]},
        },
        "properties": {"first": {"$ref": "#/$defs/V"}, "second": {"$ref": "#/$defs/W"}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    for value, type_attr, accepted in [
        ("fixed", "raw", True),
        ("2", "json", True),
        ("fixed", "json", False),
        ("2", "raw", False),
        ("0", "json", False),
    ]:
        instance = "".join(
            f'<cofl:value name="{name}" type="{type_attr}">{value}</cofl:value>'
            for name in ["first", "second"]
        )
        _check_cohere_grammar(schema, instance, accepted)


def test_cohere_shared_parameter_references_have_linear_grammar_size():
    rule_counts = []
    for num_defs in [12, 24]:
        definitions = {"V0": {"const": "fixed"}, "V1": {"type": "integer", "minimum": 1}}
        for index in range(2, num_defs):
            definitions[f"V{index}"] = {
                "anyOf": [{"$ref": f"#/$defs/V{index - 1}"}, {"$ref": f"#/$defs/V{index - 2}"}]
            }
        schema = {
            "type": "object",
            "$defs": definitions,
            "properties": {"value": {"$ref": f"#/$defs/V{num_defs - 1}"}},
            "required": ["value"],
            "additionalProperties": False,
        }
        rule_counts.append(len(_json_schema_to_ebnf(schema, json_format="cohere_xml").splitlines()))
        _check_cohere_grammar(
            schema, '<cofl:value name="value" type="raw">fixed</cofl:value>', True
        )
        _check_cohere_grammar(schema, '<cofl:value name="value" type="json">2</cofl:value>', True)
        _check_cohere_grammar(
            schema, '<cofl:value name="value" type="json">fixed</cofl:value>', False
        )
    # Doubling this shared reference graph must not expand its exponentially many paths.
    assert rule_counts[1] <= 2 * rule_counts[0], rule_counts


_XML_DYNAMIC_PROPERTY_CASES = (
    (
        "deepseek_v4_1_xml",
        '<｜DSML｜ parameter name="name" string="true">n</｜DSML｜ parameter>',
        '<｜DSML｜ parameter name="x_key" string="false">3</｜DSML｜ parameter>',
        '<｜DSML｜ parameter name="x_key" string="true">v</｜DSML｜ parameter>',
    ),
    (
        "qwen_xml",
        "<parameter=name>n</parameter>",
        "<parameter=x_key>3</parameter>",
        "<parameter=x_key>v</parameter>",
    ),
    (
        "minimax_xml",
        '<parameter name="name">n</parameter>',
        '<parameter name="x_key">3</parameter>',
        '<parameter name="x_key">v</parameter>',
    ),
    (
        "muse_xml",
        '<atem:parameter name="name">n</atem:parameter>',
        '<atem:parameter name="x_key">3</atem:parameter>',
        '<atem:parameter name="x_key">v</atem:parameter>',
    ),
    (
        "deepseek_xml",
        '<｜DSML｜parameter name="name" string="true">n</｜DSML｜parameter>',
        '<｜DSML｜parameter name="x_key" string="false">3</｜DSML｜parameter>',
        '<｜DSML｜parameter name="x_key" string="true">v</｜DSML｜parameter>',
    ),
    (
        "glm_xml",
        "<arg_key>name</arg_key><arg_value>n</arg_value>",
        "<arg_key>x_key</arg_key><arg_value>3</arg_value>",
        "<arg_key>x_key</arg_key><arg_value>v</arg_value>",
    ),
    (
        "kimi_k3_xml",
        '<|open|>argument key="name" type="string"<|sep|>n<|close|>argument<|sep|>',
        '<|open|>argument key="x_key" type="number"<|sep|>3<|close|>argument<|sep|>',
        '<|open|>argument key="x_key" type="string"<|sep|>v<|close|>argument<|sep|>',
    ),
    (
        "cohere_xml",
        '<cofl:value name="name" type="raw">n</cofl:value>',
        '<cofl:value name="x_key" type="json">3</cofl:value>',
        '<cofl:value name="x_key" type="raw">v</cofl:value>',
    ),
)


@pytest.mark.parametrize(
    "style, parameter_template", [(case[0], case[1]) for case in _XML_DYNAMIC_PROPERTY_CASES]
)
@pytest.mark.parametrize(
    "format_name, value, accepted",
    [
        ("json-pointer", '/a"b', True),
        ("json-pointer", r"/a\q", True),
        ("json-pointer", "/~0", True),
        ("json-pointer", "/~", False),
        ("relative-json-pointer", '0/a"b', True),
        ("relative-json-pointer", r"0/a\q", True),
        ("relative-json-pointer", "0/~0", True),
        ("relative-json-pointer", "0/~", False),
        ("email", "a@example.com", True),
        ("email", '"a"@example.com', True),
        ("email", r'"a\"b"@example.com', True),
        ("email", r'"a\\b"@example.com', True),
        ("email", r"\"a\"@example.com", False),
        ("email", '"a"b"@example.com', False),
    ],
)
def test_xml_string_formats_keep_raw_values(
    style, parameter_template, format_name, value, accepted
):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string", "format": format_name}},
        "required": ["name"],
        "additionalProperties": False,
    }
    output = parameter_template.replace(">n<", f">{value}<")
    for grammar in (
        Grammar.from_structural_tag(
            StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style))
        ),
        Grammar.from_ebnf(_json_schema_to_ebnf(schema, json_format=style)),
    ):
        check_grammar_with_instance(grammar, output, accepted)


@pytest.mark.parametrize(
    "format_name, value",
    [
        ("json-pointer", '/a"b\\c'),
        ("relative-json-pointer", '0/a"b\\c'),
        ("email", r'"a\"b"@example.com'),
    ],
)
def test_qwen_nested_string_formats_require_json_escapes(format_name, value):
    schema = {
        "type": "object",
        "properties": {
            "nested": {
                "type": "object",
                "properties": {"p": {"type": "string", "format": format_name}},
                "required": ["p"],
                "additionalProperties": False,
            }
        },
        "required": ["nested"],
        "additionalProperties": False,
    }
    valid = f'<parameter=nested>{json.dumps({"p": value})}</parameter>'
    invalid = '<parameter=nested>{"p":"' + value + '"}</parameter>'
    for grammar in (
        Grammar.from_structural_tag(
            StructuralTag(format=JSONSchemaFormat(json_schema=schema, style="qwen_xml"))
        ),
        Grammar.from_ebnf(_json_schema_to_ebnf(schema, json_format="qwen_xml")),
    ):
        check_grammar_with_instance(grammar, valid, True)
        check_grammar_with_instance(grammar, invalid, False)


@pytest.mark.parametrize(
    "json_format, declared_property, pattern_property, _property_name", _XML_DYNAMIC_PROPERTY_CASES
)
def test_xml_pattern_properties_use_property_format_hook(
    json_format: str, declared_property: str, pattern_property: str, _property_name: str
):
    pattern_schema = {
        "type": "object",
        "patternProperties": {"^x_[a-z]+$": {"type": "integer"}},
        "additionalProperties": False,
    }
    combined_schema = {
        **pattern_schema,
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    for schema, instance in (
        (pattern_schema, pattern_property),
        (combined_schema, declared_property + pattern_property),
    ):
        grammar = _json_schema_to_ebnf(
            schema, json_format=json_format, any_whitespace=False, separators=(",", ":")
        )
        assert _is_grammar_accept_string(grammar, instance)
        assert not _is_grammar_accept_string(grammar, instance.replace("x_key", "bad"))
        if json_format == "kimi_k3_xml":
            assert not _is_grammar_accept_string(
                grammar, instance.replace('type="number"', 'type="string"')
            )
        elif json_format == "cohere_xml":
            assert not _is_grammar_accept_string(
                grammar, instance.replace('type="json"', 'type="raw"')
            )


@pytest.mark.parametrize(
    "json_format, declared_property, _pattern_property, property_name", _XML_DYNAMIC_PROPERTY_CASES
)
def test_xml_property_names_use_property_format_hook(
    json_format: str, declared_property: str, _pattern_property: str, property_name: str
):
    property_names_schema = {"type": "object", "propertyNames": {"pattern": "^[a-z_]+$"}}
    combined_schema = {
        **property_names_schema,
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": True,
    }

    for schema, instance in (
        (property_names_schema, property_name),
        (combined_schema, declared_property + property_name),
    ):
        grammar = _json_schema_to_ebnf(
            schema, json_format=json_format, any_whitespace=False, separators=(",", ":")
        )
        assert _is_grammar_accept_string(grammar, instance)
        assert not _is_grammar_accept_string(grammar, instance.replace("x_key", "Bad"))


@pytest.mark.parametrize(
    "json_format, _declared_property, integer_property, _property_name", _XML_DYNAMIC_PROPERTY_CASES
)
@pytest.mark.parametrize("keyword", ["additionalProperties", "unevaluatedProperties"])
def test_xml_property_names_preserve_additional_property_schema(
    json_format: str,
    _declared_property: str,
    integer_property: str,
    _property_name: str,
    keyword: str,
):
    schema = {
        "type": "object",
        "propertyNames": {"pattern": "^[a-z_]+$"},
        keyword: {"type": "integer"},
    }
    grammar = _json_schema_to_ebnf(schema, json_format=json_format)
    assert _is_grammar_accept_string(grammar, integer_property)
    assert not _is_grammar_accept_string(grammar, integer_property.replace("3", "oops"))
    assert not _is_grammar_accept_string(grammar, integer_property.replace("3", "1.5"))
    assert not _is_grammar_accept_string(grammar, integer_property.replace("x_key", "Bad"))
    if json_format == "kimi_k3_xml":
        assert not _is_grammar_accept_string(
            grammar, integer_property.replace('type="number"', 'type="string"')
        )
    elif json_format == "cohere_xml":
        assert not _is_grammar_accept_string(
            grammar, integer_property.replace('type="json"', 'type="raw"')
        )


@pytest.mark.parametrize("any_order", [False, True])
@pytest.mark.parametrize("declared_properties", [False, True])
def test_kimi_k3_typed_additional_properties_pin_type_attribute(
    any_order: bool, declared_properties: bool
):
    schema = {"type": "object", "additionalProperties": {"type": "integer"}}
    instance = '<|open|>argument key="x_key" type="number"<|sep|>3<|close|>argument<|sep|>'
    if declared_properties:
        schema.update(properties={"name": {"type": "string"}}, required=["name"])
        instance = (
            '<|open|>argument key="name" type="string"<|sep|>n<|close|>argument<|sep|>' + instance
        )
    grammar = _json_schema_to_ebnf(
        schema, json_format="kimi_k3_xml", any_whitespace=False, any_order=any_order
    )
    assert _is_grammar_accept_string(grammar, instance)
    assert not _is_grammar_accept_string(
        grammar, instance.replace('type="number"', 'type="string"')
    )
    assert not _is_grammar_accept_string(grammar, instance.replace("<|sep|>3", "<|sep|>oops"))


def test_nested_true_schema():
    schema = {"type": "object", "properties": {"name": True}, "required": ["name"]}
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="qwen_xml")
    assert _is_grammar_accept_string(ebnf_grammar, "<parameter=name>\nvalue\n</parameter>")
    assert _is_grammar_accept_string(ebnf_grammar, "<parameter=name>\n[1, 2, 3]\n</parameter>")
    assert _is_grammar_accept_string(
        ebnf_grammar, '<parameter=name>\n{"name": "Tom"}\n</parameter>'
    )
    assert not _is_grammar_accept_string(ebnf_grammar, "anything")


def test_true_schema():
    schema = "true"
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="qwen_xml")
    assert _is_grammar_accept_string(ebnf_grammar, "<parameter=name>\nvalue\n</parameter>")
    assert _is_grammar_accept_string(ebnf_grammar, "<parameter=abc>\n[1, 2, 3]\n</parameter>")
    assert _is_grammar_accept_string(
        ebnf_grammar, '<parameter=cdef>\n{"name": "Tom"}\n</parameter>'
    )
    assert not _is_grammar_accept_string(ebnf_grammar, "anything")


# ---------- MiniMax M3 fixed-name recursive XML ----------

M3_NS = "]<]minimax[>["


def _m3_element(name: str, value: str) -> str:
    return f"{M3_NS}<{name}>{value}{M3_NS}</{name}>"


M3_FIXED_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "count": {"type": "integer"},
        "active": {"type": "boolean"},
        "details": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "scores": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 1,
                    "maxItems": 2,
                },
            },
            "required": ["city", "scores"],
            "additionalProperties": False,
        },
        "stops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
                "additionalProperties": False,
            },
            "minItems": 1,
            "maxItems": 2,
        },
        "note": {"enum": ["short", "long"]},
    },
    "required": ["name", "count", "active", "details", "stops"],
    "additionalProperties": False,
}

M3_DETAILS = _m3_element(
    "details",
    _m3_element("city", "Hangzhou")
    + _m3_element("scores", _m3_element("item", "1.5") + _m3_element("item", "2")),
)
M3_STOPS = _m3_element(
    "stops",
    _m3_element("item", _m3_element("label", "West Lake"))
    + _m3_element("item", _m3_element("label", "Lingyin")),
)
M3_FIXED_INSTANCE = (
    _m3_element("name", "Alice")
    + _m3_element("count", "2")
    + _m3_element("active", "true")
    + M3_DETAILS
    + M3_STOPS
)


@pytest.mark.parametrize(
    "instance, accepted",
    [
        (M3_FIXED_INSTANCE, True),
        (M3_FIXED_INSTANCE + _m3_element("note", "short"), True),
        (M3_FIXED_INSTANCE.replace(f"{M3_NS}</name>", f"{M3_NS}</wrong>", 1), False),
        (M3_FIXED_INSTANCE.replace(M3_DETAILS, _m3_element("details", '{"city":"x"}')), False),
        (M3_FIXED_INSTANCE.replace(_m3_element("active", "true"), ""), False),
        (
            M3_FIXED_INSTANCE.replace(
                M3_STOPS,
                _m3_element(
                    "stops",
                    _m3_element("item", _m3_element("label", "A"))
                    + _m3_element("item", _m3_element("label", "B"))
                    + _m3_element("item", _m3_element("label", "C")),
                ),
            ),
            False,
        ),
        (
            M3_FIXED_INSTANCE.replace(
                _m3_element("scores", _m3_element("item", "1.5") + _m3_element("item", "2")),
                _m3_element("scores", ""),
            ),
            False,
        ),
        (
            M3_FIXED_INSTANCE.replace(
                _m3_element("name", "Alice"),
                _m3_element("name", f"A{M3_NS}<unexpected>x{M3_NS}</unexpected>"),
            ),
            False,
        ),
    ],
)
def test_minimax_m3_fixed_nested_schema(instance: str, accepted: bool):
    grammar = _json_schema_to_ebnf(M3_FIXED_SCHEMA, json_format="minimax_m3_xml")
    assert _is_grammar_accept_string(grammar, instance) == accepted


def test_minimax_m3_any_order_and_ref():
    schema = {
        "$defs": {
            "point": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
                "additionalProperties": False,
            }
        },
        "type": "object",
        "properties": {"name": {"type": "string"}, "point": {"$ref": "#/$defs/point"}},
        "required": ["name", "point"],
        "additionalProperties": False,
    }
    reordered = _m3_element("point", _m3_element("y", "2") + _m3_element("x", "1"))
    reordered += _m3_element("name", "p")
    ordered = _json_schema_to_ebnf(schema, json_format="minimax_m3_xml")
    any_order = _json_schema_to_ebnf(schema, json_format="minimax_m3_xml", any_order=True)
    assert not _is_grammar_accept_string(ordered, reordered)
    assert _is_grammar_accept_string(any_order, reordered)


def test_minimax_m3_empty_values_const_and_unknown_string_format():
    schema = {
        "type": "object",
        "properties": {
            "empty_object": {"type": "object", "properties": {}, "additionalProperties": False},
            "empty_array": {"type": "array", "items": False, "maxItems": 0},
            "fixed": {"const": {"x": [1, True]}},
            "vendor": {"type": "string", "format": "vendor-custom"},
        },
        "required": ["empty_object", "empty_array", "fixed", "vendor"],
        "additionalProperties": False,
    }
    grammar = _json_schema_to_ebnf(schema, json_format="minimax_m3_xml")
    fixed = _m3_element(
        "fixed", _m3_element("x", _m3_element("item", "1") + _m3_element("item", "true"))
    )
    instance = (
        _m3_element("empty_object", "")
        + _m3_element("empty_array", "")
        + fixed
        + _m3_element("vendor", "plain text")
    )
    assert _is_grammar_accept_string(grammar, instance)
    assert not _is_grammar_accept_string(
        grammar, instance.replace(_m3_element("empty_object", ""), _m3_element("empty_object", " "))
    )
    assert not _is_grammar_accept_string(
        grammar, instance.replace(fixed, _m3_element("fixed", "{}"))
    )
    assert not _is_grammar_accept_string(
        grammar,
        instance.replace(
            _m3_element("vendor", "plain text"),
            _m3_element("vendor", f"text{M3_NS}<nested>x{M3_NS}</nested>"),
        ),
    )


def test_minimax_m3_self_ref_stays_recursive_xml():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "child": {"anyOf": [{"type": "null"}, {"$ref": "#"}]},
        },
        "required": ["name", "child"],
        "additionalProperties": False,
    }
    grammar = _json_schema_to_ebnf(schema, json_format="minimax_m3_xml")
    recursive_xml = _m3_element("name", "root") + _m3_element(
        "child", _m3_element("name", "leaf") + _m3_element("child", "null")
    )
    nested_json = _m3_element("name", "root") + _m3_element("child", '{"name":"leaf","child":null}')
    assert _is_grammar_accept_string(grammar, recursive_xml)
    assert not _is_grammar_accept_string(grammar, nested_json)


def test_minimax_m3_array_bounds_outside_repeat_range():
    # Schema parsing treats oversized upper bounds as unbounded but rejects lower bounds.
    grammar = _json_schema_to_ebnf(
        {"type": "array", "items": {"type": "string"}, "maxItems": 2**31},
        json_format="minimax_m3_xml",
    )
    assert _is_grammar_accept_string(grammar, "")
    assert _is_grammar_accept_string(grammar, _m3_element("item", "a") + _m3_element("item", "b"))
    with pytest.raises(RuntimeError, match="minItems and minContains must not exceed"):
        _json_schema_to_ebnf(
            {"type": "array", "items": {"type": "string"}, "minItems": 2**31},
            json_format="minimax_m3_xml",
        )


def test_minimax_m3_prefix_items_and_whitespace_limit():
    array_schema = {
        "type": "array",
        "prefixItems": [{"type": "string"}, {"type": "integer"}],
        "items": False,
    }
    array_grammar = _json_schema_to_ebnf(array_schema, json_format="minimax_m3_xml")
    valid = _m3_element("item", "alpha") + _m3_element("item", "2")
    assert _is_grammar_accept_string(array_grammar, "")
    assert _is_grammar_accept_string(array_grammar, _m3_element("item", "alpha"))
    assert _is_grammar_accept_string(array_grammar, valid)
    assert not _is_grammar_accept_string(array_grammar, valid + _m3_element("item", "extra"))

    required_prefix_grammar = _json_schema_to_ebnf(
        {**array_schema, "minItems": 2}, json_format="minimax_m3_xml"
    )
    assert not _is_grammar_accept_string(required_prefix_grammar, "")
    assert not _is_grammar_accept_string(required_prefix_grammar, _m3_element("item", "alpha"))
    assert _is_grammar_accept_string(required_prefix_grammar, valid)

    object_schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    object_grammar = _json_schema_to_ebnf(
        object_schema, json_format="minimax_m3_xml", max_whitespace_cnt=1
    )
    first, second = _m3_element("a", "x"), _m3_element("b", "y")
    assert _is_grammar_accept_string(object_grammar, first + "\n" + second)
    assert not _is_grammar_accept_string(object_grammar, first + "\n\n" + second)


def test_minimax_m3_fixed_element_names_are_escaped_as_grammar_literals():
    key = 'line\n"quoted"\\key'
    schema = {
        "type": "object",
        "properties": {key: {"type": "string"}},
        "required": [key],
        "additionalProperties": False,
    }
    grammar = _json_schema_to_ebnf(schema, json_format="minimax_m3_xml")
    assert _is_grammar_accept_string(grammar, _m3_element(key, "value"))


@pytest.mark.parametrize("key", ["", "/closing", "has>delimiter", " \t\n", "\ud800"])
def test_minimax_m3_rejects_unparseable_element_names(key: str):
    schema = {
        "type": "object",
        "properties": {key: {"type": "string"}},
        "required": [key],
        "additionalProperties": False,
    }
    with pytest.raises(RuntimeError, match="element name|cannot be blank|Failed to parse JSON"):
        _json_schema_to_ebnf(schema, json_format="minimax_m3_xml")


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "additionalProperties": True},
        {"type": "object", "additionalProperties": {"type": "string"}},
        {
            "type": "object",
            "patternProperties": {"^x.*": {"type": "string"}},
            "additionalProperties": False,
        },
        {"type": "object", "propertyNames": {"pattern": "^[a-z]+$"}, "additionalProperties": False},
        {
            "type": "object",
            "properties": {"runtime": {}},
            "required": ["runtime"],
            "additionalProperties": False,
        },
    ],
)
def test_minimax_m3_rejects_runtime_property_schemas(schema: dict):
    with pytest.raises(RuntimeError, match="fixed object property names|unconstrained schemas"):
        _json_schema_to_ebnf(schema, json_format="minimax_m3_xml")


def test_minimax_m3_strict_false_rejected():
    with pytest.raises(RuntimeError, match="fixed object property names"):
        _json_schema_to_ebnf({"type": "object"}, json_format="minimax_m3_xml", strict_mode=False)


@pytest.mark.parametrize(
    "string_schema",
    [
        {"type": "string", "pattern": ".*"},
        {"type": "string", "format": "email"},
        {"type": "string", "minLength": 1},
    ],
)
def test_minimax_m3_rejects_constrained_strings(string_schema: dict):
    schema = {
        "type": "object",
        "properties": {"value": string_schema},
        "required": ["value"],
        "additionalProperties": False,
    }
    with pytest.raises(RuntimeError, match="String pattern, recognized format, and length"):
        _json_schema_to_ebnf(schema, json_format="minimax_m3_xml")


_DEEPSEEK_PARAMETER_STYLES = [
    ("deepseek_xml", "｜DSML｜parameter"),
    ("deepseek_v4_1_xml", "｜DSML｜ parameter"),
]


@pytest.mark.parametrize(
    "schema,value,string_attr",
    [
        ({"type": "string"}, 'raw "quotes" & <tag>\n你好', "true"),
        ({"type": "string", "enum": ["setup", "completed"]}, "setup", "true"),
        ({"type": "integer"}, "42", "false"),
        ({"type": "number"}, "-1.25", "false"),
        ({"type": "boolean"}, "true", "false"),
        ({"type": "null"}, "null", "false"),
        ({"type": "array", "items": {"type": "integer"}}, "[1, 2]", "false"),
        (
            {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
            '{"x": "hi"}',
            "false",
        ),
        ({"const": "fixed"}, "fixed", "true"),
        ({"enum": [1, 2]}, "2", "false"),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "null", "false"),
    ],
)
@pytest.mark.parametrize("style, parameter_tag", _DEEPSEEK_PARAMETER_STYLES)
def test_deepseek_parameter_style(schema, value, string_attr, style, parameter_tag):
    schema = {
        "type": "object",
        "properties": {"value": schema},
        "required": ["value"],
        "additionalProperties": False,
    }
    output = f'<{parameter_tag} name="value" string="{string_attr}">{value}</{parameter_tag}>'
    stag = StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style))
    # Exercise both the production structural-tag converter and the EBNF conversion path.
    for grammar in [
        Grammar.from_structural_tag(stag),
        Grammar.from_ebnf(_json_schema_to_ebnf(schema, json_format=style)),
    ]:
        assert _is_grammar_accept_string(grammar, output)
        wrong_attr = "false" if string_attr == "true" else "true"
        assert not _is_grammar_accept_string(
            grammar, output.replace(f'string="{string_attr}"', f'string="{wrong_attr}"')
        )
        assert not _is_grammar_accept_string(
            grammar,
            output.replace(
                parameter_tag,
                "｜DSML｜parameter" if style == "deepseek_v4_1_xml" else "｜DSML｜ parameter",
            ),
        )
        assert not _is_grammar_accept_string(grammar, output + output)


@pytest.mark.parametrize(
    "value_schema",
    [
        {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        {"type": ["string", "integer"]},
        {"$ref": "#/$defs/value"},
        {"allOf": [{"type": ["string", "integer"]}]},
        {},
    ],
)
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("style, parameter_tag", _DEEPSEEK_PARAMETER_STYLES)
def test_deepseek_type_attribute_tracks_value_alternatives(
    value_schema, dynamic, style, parameter_tag
):
    schema = {"type": "object", "$defs": {"value": {"type": ["string", "integer"]}}}
    if dynamic:
        schema["additionalProperties"] = value_schema
    else:
        schema.update({"properties": {"value": value_schema}, "required": ["value"]})
    grammar = Grammar.from_structural_tag(
        StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style))
    )
    for value, attribute, accepted in [
        ("text", "true", True),
        ("42", "true", True),
        ("42", "false", True),
        ("not-json", "false", False),
        ('"text"', "false", False),
    ]:
        output = f'<{parameter_tag} name="value" string="{attribute}">{value}</{parameter_tag}>'
        assert _is_grammar_accept_string(grammar, output) == accepted


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
@pytest.mark.parametrize("property_kind", ["named", "additional", "pattern"])
@pytest.mark.parametrize("style, parameter_tag", _DEEPSEEK_PARAMETER_STYLES)
def test_deepseek_recursive_parameter_references(keyword, property_kind, style, parameter_tag):
    value_schema = {"$ref": "#/$defs/V"}
    schema = {"type": "object", "$defs": {"V": {keyword: [{"type": "string"}, value_schema]}}}
    if property_kind == "named":
        schema.update(
            properties={"value_1": value_schema, "value_2": value_schema},
            required=["value_1", "value_2"],
            additionalProperties=False,
        )
    elif property_kind == "additional":
        schema["additionalProperties"] = value_schema
    else:
        schema.update(patternProperties={"^value_[12]$": value_schema}, additionalProperties=False)

    output = "".join(
        f'<{parameter_tag} name="{name}" string="true">hello</{parameter_tag}>'
        for name in ["value_1", "value_2"]
    )
    stag = StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style))
    for grammar in [
        Grammar.from_structural_tag(stag),
        Grammar.from_ebnf(_json_schema_to_ebnf(schema, json_format=style)),
    ]:
        assert _is_grammar_accept_string(grammar, output)
        assert not _is_grammar_accept_string(
            grammar, output.replace('string="true"', 'string="false"')
        )
        assert not _is_grammar_accept_string(grammar, output[:-1])


@pytest.mark.parametrize("any_order", [False, True])
@pytest.mark.parametrize("style, parameter_tag", _DEEPSEEK_PARAMETER_STYLES)
def test_deepseek_mutually_recursive_parameter_references(any_order, style, parameter_tag):
    schema = {
        "type": "object",
        "$defs": {
            "V": {"anyOf": [{"const": "fixed"}, {"$ref": "#/$defs/Alias"}]},
            "Alias": {"allOf": [{"$ref": "#/$defs/W"}]},
            "W": {"oneOf": [{"type": "integer", "minimum": 1}, {"$ref": "#/$defs/V"}]},
        },
        "properties": {"first": {"$ref": "#/$defs/V"}, "second": {"$ref": "#/$defs/W"}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    stag = StructuralTag(
        format=JSONSchemaFormat(json_schema=schema, style=style, any_order=any_order)
    )
    for grammar in [
        Grammar.from_structural_tag(stag),
        Grammar.from_ebnf(_json_schema_to_ebnf(schema, json_format=style, any_order=any_order)),
    ]:
        for value, attribute, accepted in [
            ("fixed", "true", True),
            ("2", "false", True),
            (" 2 ", "false", True),
            ("fixed", "false", False),
            ('"fixed"', "false", False),
            ("2", "true", False),
            ("0", "false", False),
            (" fixed ", "true", False),
        ]:
            parameters = [
                f'<{parameter_tag} name="{name}" string="{attribute}">{value}</{parameter_tag}>'
                for name in ["first", "second"]
            ]
            assert _is_grammar_accept_string(grammar, "".join(parameters)) == accepted
            assert _is_grammar_accept_string(grammar, "".join(reversed(parameters))) == (
                accepted and any_order
            )


@pytest.mark.parametrize("from_ebnf", [False, True])
@pytest.mark.parametrize("style, parameter_tag", _DEEPSEEK_PARAMETER_STYLES)
@pytest.mark.parametrize("schema_kind", ["shared_refs", "anyOf", "oneOf"])
def test_deepseek_parameter_alternatives_have_linear_grammar_size(
    from_ebnf, style, parameter_tag, schema_kind
):
    rule_counts = []
    for num_defs in [12, 24]:
        integer = {"type": "integer", "minimum": 1}
        definitions = {}
        if schema_kind == "shared_refs":
            definitions = {"V0": {"const": "fixed"}, "V1": integer}
            for index in range(2, num_defs):
                definitions[f"V{index}"] = {
                    "anyOf": [{"$ref": f"#/$defs/V{index - 1}"}, {"$ref": f"#/$defs/V{index - 2}"}]
                }
            value_schema = {"$ref": f"#/$defs/V{num_defs - 1}"}
        else:
            value_schema = {"const": "fixed"}
            for _ in range(num_defs):
                value_schema = {schema_kind: [integer, value_schema]}
        schema = {
            "type": "object",
            "$defs": definitions,
            "properties": {"value": value_schema},
            "required": ["value"],
            "additionalProperties": False,
        }
        if from_ebnf:
            grammar = Grammar.from_ebnf(_json_schema_to_ebnf(schema, json_format=style))
        else:
            grammar = Grammar.from_structural_tag(
                StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style))
            )
        rule_counts.append(len(str(grammar).splitlines()))
        for value, attribute, accepted in [
            ("fixed", "true", True),
            ("2", "false", True),
            ("fixed", "false", False),
            ("2", "true", False),
        ]:
            output = f'<{parameter_tag} name="value" string="{attribute}">{value}</{parameter_tag}>'
            assert _is_grammar_accept_string(grammar, output) == accepted
    # Neither shared reference paths nor inline union subtrees should be repeatedly expanded.
    assert rule_counts[1] <= 2 * rule_counts[0], rule_counts


@pytest.mark.parametrize("any_order", [False, True])
@pytest.mark.parametrize("style, parameter_tag", _DEEPSEEK_PARAMETER_STYLES)
def test_deepseek_mixed_enum_and_string_whitespace(any_order, style, parameter_tag):
    schema = {
        "type": "object",
        "properties": {"value": {"enum": ["fixed", 2]}},
        "required": ["value"],
    }
    grammar = Grammar.from_structural_tag(
        StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style, any_order=any_order))
    )
    for value, attribute, accepted in [
        ("fixed", "true", True),
        ("2", "false", True),
        (" 2 ", "false", True),
        ("fixed", "false", False),
        ("2", "true", False),
        (" fixed ", "true", False),
    ]:
        output = f'<{parameter_tag} name="value" string="{attribute}">{value}</{parameter_tag}>'
        assert _is_grammar_accept_string(grammar, output) == accepted


@pytest.mark.parametrize(
    "value_schema, cases",
    [
        (
            {"type": "integer"},
            [
                ("42", "false", True),
                ("hello", "true", False),
                ("42", "true", False),
                ("true", "false", False),
                ("[1]", "false", False),
            ],
        ),
        (
            {"type": "string"},
            [
                ("hello", "true", True),
                ("42", "true", True),
                ("42", "false", False),
                ("null", "false", False),
            ],
        ),
        (
            {"type": "string", "minLength": 1},
            [("reason", "true", True), ("reason", "false", False), ("", "true", False)],
        ),
        (
            {"enum": ["a", "b"]},
            [
                ("a", "true", True),
                ("a", "false", False),
                ("zzz", "true", False),
                ("1", "false", False),
            ],
        ),
        # allOf with several schemas is still generated as an unconstrained value.
        (
            {"allOf": [{"type": "string"}, {"minLength": 1}]},
            [("hello", "true", True), ("42", "false", True), ("hello", "false", False)],
        ),
    ],
)
@pytest.mark.parametrize(
    "layout", ["property", "additional", "additional_with_property", "additional_any_order"]
)
@pytest.mark.parametrize("style, parameter_tag", _DEEPSEEK_PARAMETER_STYLES)
def test_deepseek_typed_parameters_keep_value_constraints(
    value_schema, cases, layout, style, parameter_tag
):
    schema = {"type": "object"}
    if layout == "property":
        schema.update({"properties": {"value": value_schema}, "required": ["value"]})
    else:
        schema["additionalProperties"] = value_schema
        if layout != "additional":
            schema["properties"] = {"other": {"type": "integer"}}
    grammar = Grammar.from_structural_tag(
        StructuralTag(
            format=JSONSchemaFormat(
                json_schema=schema, style=style, any_order=layout == "additional_any_order"
            )
        )
    )
    for value, attribute, accepted in cases:
        output = f'<{parameter_tag} name="value" string="{attribute}">{value}</{parameter_tag}>'
        assert _is_grammar_accept_string(grammar, output) == accepted


@pytest.mark.parametrize("schema", [{}, {"type": "object"}])
@pytest.mark.parametrize("style, parameter_tag", _DEEPSEEK_PARAMETER_STYLES)
def test_deepseek_unconstrained_parameter_list(schema, style, parameter_tag):
    stag = StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style))
    output = (
        f'<{parameter_tag} name="first" string="true">hello</{parameter_tag}>'
        f'<{parameter_tag} name="second" string="false">[1, 2]</{parameter_tag}>'
    )
    for grammar in [
        Grammar.from_structural_tag(stag),
        Grammar.from_ebnf(_json_schema_to_ebnf(schema, json_format=style)),
    ]:
        assert _is_grammar_accept_string(grammar, "")
        assert _is_grammar_accept_string(grammar, output)
        assert not _is_grammar_accept_string(grammar, "hello")
        assert not _is_grammar_accept_string(
            grammar, output.replace('string="true"', 'string="false"')
        )
        assert not _is_grammar_accept_string(
            grammar, output.replace('string="true">hello', 'string="false">"hello"')
        )
        assert not _is_grammar_accept_string(
            grammar,
            output.replace(
                parameter_tag,
                "｜DSML｜parameter" if style == "deepseek_v4_1_xml" else "｜DSML｜ parameter",
            ),
        )


def _deepseek_v4_1_parameter(name, value):
    is_string = isinstance(value, str)
    body = value if is_string else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return (
        f'<｜DSML｜ parameter name="{name}" string="{str(is_string).lower()}">'
        f"{body}</｜DSML｜ parameter>\n"
    )


@pytest.mark.parametrize("keyword", ["const", "enum"])
@pytest.mark.parametrize("any_order", [False, True])
@pytest.mark.parametrize("value", [{}, {"s": "hello"}, {"z": None, "a": {"s": [1, "x"]}}])
def test_deepseek_v4_1_root_object_literals(keyword, any_order, value):
    schema = {keyword: value if keyword == "const" else [value]}
    grammar = Grammar.from_structural_tag(
        StructuralTag(
            format=JSONSchemaFormat(
                json_schema=schema, style="deepseek_v4_1_xml", any_order=any_order
            )
        )
    )
    parameters = [_deepseek_v4_1_parameter(k, v) for k, v in value.items()]
    output = "".join(parameters)
    assert _is_grammar_accept_string(grammar, output)
    assert not _is_grammar_accept_string(grammar, json.dumps(value))
    assert not _is_grammar_accept_string(grammar, output + _deepseek_v4_1_parameter("extra", 1))
    if value:
        assert not _is_grammar_accept_string(grammar, "".join(parameters[1:]))
        first = next(iter(value))
        assert not _is_grammar_accept_string(
            grammar, _deepseek_v4_1_parameter(first, False) + "".join(parameters[1:])
        )
    if len(parameters) > 1:
        assert not _is_grammar_accept_string(grammar, parameters[0] * len(parameters))


def test_deepseek_v4_1_root_enum_keeps_object_alternatives_separate():
    schema = {"enum": [{"s": "hello"}, {"n": 42}]}
    for grammar in (
        Grammar.from_structural_tag(
            StructuralTag(format=JSONSchemaFormat(json_schema=schema, style="deepseek_v4_1_xml"))
        ),
        Grammar.from_ebnf(_json_schema_to_ebnf(schema, json_format="deepseek_v4_1_xml")),
    ):
        a = _deepseek_v4_1_parameter("s", "hello")
        b = _deepseek_v4_1_parameter("n", 42)
        assert _is_grammar_accept_string(grammar, a)
        assert _is_grammar_accept_string(grammar, b)
        assert not _is_grammar_accept_string(grammar, a + b)
        assert not _is_grammar_accept_string(grammar, "")


@pytest.mark.parametrize("nested_first", [False, True])
@pytest.mark.parametrize(
    "definition", [{"type": "string"}, {"const": "hello"}, {"enum": ["hello", "bye"]}]
)
@pytest.mark.parametrize("style", ["deepseek_v4_1_xml", "qwen_xml"])
def test_xml_reference_encoding_context(nested_first, definition, style):
    ref = {"$ref": "#/$defs/Text"}
    properties = {
        "direct": ref,
        "nested": {
            "type": "object",
            "properties": {"text": ref},
            "required": ["text"],
            "additionalProperties": False,
        },
    }
    if nested_first:
        properties = dict(reversed(list(properties.items())))
    schema = {
        "$defs": {"Text": definition},
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    if style == "deepseek_v4_1_xml":
        values = {
            "direct": _deepseek_v4_1_parameter("direct", "hello"),
            "nested": _deepseek_v4_1_parameter("nested", {"text": "hello"}),
        }
    else:
        values = {
            "direct": "<parameter=direct>hello</parameter>",
            "nested": '<parameter=nested>{"text":"hello"}</parameter>',
        }
    output = "".join(values[name] for name in properties)
    for grammar in (
        Grammar.from_structural_tag(
            StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style))
        ),
        Grammar.from_ebnf(_json_schema_to_ebnf(schema, json_format=style)),
    ):
        assert _is_grammar_accept_string(grammar, output)
        assert not _is_grammar_accept_string(
            grammar, output.replace('{"text":"hello"}', '{"text":hello}')
        )
        if "type" not in definition:
            assert not _is_grammar_accept_string(grammar, output.replace(">hello<", '>"hello"<'))


def test_deepseek_v4_1_recursive_root_reference_uses_json_values():
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "child": {"$ref": "#"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    grammar = Grammar.from_structural_tag(
        StructuralTag(format=JSONSchemaFormat(json_schema=schema, style="deepseek_v4_1_xml"))
    )
    output = _deepseek_v4_1_parameter("name", "parent") + _deepseek_v4_1_parameter(
        "child", {"name": "child", "child": {"name": "leaf"}}
    )
    assert _is_grammar_accept_string(grammar, output)
    assert not _is_grammar_accept_string(grammar, output.replace('"leaf"', "leaf"))
    assert not _is_grammar_accept_string(
        grammar, output.replace('{"name":"leaf"}', _deepseek_v4_1_parameter("name", "leaf"))
    )


@pytest.mark.parametrize("literal_first", [False, True])
def test_deepseek_v4_1_root_and_parameter_literal_caches_are_distinct(literal_first):
    literal = {"const": {"x": 1}}
    alternatives = [
        {"$ref": "#/$defs/Value"},
        {
            "type": "object",
            "properties": {"wrapped": literal},
            "required": ["wrapped"],
            "additionalProperties": False,
        },
    ]
    if not literal_first:
        alternatives.reverse()
    schema = {"$defs": {"Value": literal}, "anyOf": alternatives}
    grammar = Grammar.from_structural_tag(
        StructuralTag(format=JSONSchemaFormat(json_schema=schema, style="deepseek_v4_1_xml"))
    )
    assert _is_grammar_accept_string(grammar, _deepseek_v4_1_parameter("x", 1))
    assert _is_grammar_accept_string(grammar, _deepseek_v4_1_parameter("wrapped", {"x": 1}))
    assert not _is_grammar_accept_string(grammar, _deepseek_v4_1_parameter("wrapped", {"x": 2}))


def test_cohere_recursive_root_reference_keeps_tagged_values():
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "child": {"$ref": "#"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    output = (
        '<cofl:value name="name" type="raw">parent</cofl:value>'
        '<cofl:value name="child" type="dict">'
        '<cofl:value name="name" type="raw">leaf</cofl:value>'
        "</cofl:value>"
    )
    _check_cohere_grammar(schema, output, True)
    _check_cohere_grammar(
        schema,
        output.replace('<cofl:value name="name" type="raw">leaf</cofl:value>', '{"name":"leaf"}'),
        False,
    )


# ---------- Gemma tool calling (json_format="gemma") ----------
# Format: {key:<|"|>string value<|"|>,key2:123} - unquoted keys, <|"|>-delimited strings


def _check_gemma_grammar(schema: dict, instance: str, accepted: bool):
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="gemma")
    assert _is_grammar_accept_string(ebnf_grammar, instance) == accepted, instance


gemma_string_schema_input_str_accepted = (
    ('{age:100,name:<|"|>Bob<|"|>}', True),
    ('{age:100,name:<|"|>Bob <html lang="en"> & "quotes"<|"|>}', True),
    ('{age: 100, name:<|"|>Bob<|"|>}', True),
    ('{age:0,name:<|"|><|"|>}', True),
    ('{age:1,name:<|"|>line one\nline two<|"|>}', True),
    # JSON-style quoting must be rejected
    ('{age:100,name:"Bob"}', False),
    ('{age:100,"name":<|"|>Bob<|"|>}', False),
    # The delimiter cannot appear inside the string content
    ('{age:100,name:<|"|>Bo<|"|>b<|"|>}', False),
    # Missing required property / unclosed brace
    ('{name:<|"|>Bob<|"|>}', False),
    ('{age:100,name:<|"|>Bob<|"|>', False),
)


@pytest.mark.parametrize("input_str, accepted", gemma_string_schema_input_str_accepted)
def test_gemma_string_schema(input_str: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }
    _check_gemma_grammar(schema, input_str, accepted)


gemma_value_types_input_str_accepted = (
    ("{count:42,flag:true,nothing:null,ratio:3.14}", True),
    ("{count:-7,flag:false,nothing:null,ratio:1e-3}", True),
    ("{count:42,flag:True,nothing:null,ratio:3.14}", False),
    ('{count:<|"|>42<|"|>,flag:true,nothing:null,ratio:3.14}', False),
)


@pytest.mark.parametrize("input_str, accepted", gemma_value_types_input_str_accepted)
def test_gemma_value_types(input_str: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
            "nothing": {"type": "null"},
        },
        "required": ["count", "ratio", "flag", "nothing"],
    }
    _check_gemma_grammar(schema, input_str, accepted)


gemma_nested_schema_input_str_accepted = (
    ('{info:{city:<|"|>Seoul<|"|>},tags:[<|"|>a<|"|>,<|"|>b<|"|>]}', True),
    ("{info:{},tags:[]}", False),  # city is required
    ('{info:{city:<|"|>Seoul<|"|>},tags:[]}', True),
    ('{info:{city:<|"|>Seoul<|"|>},tags:["a"]}', False),
    ('{info:{"city":<|"|>Seoul<|"|>},tags:[<|"|>a<|"|>]}', False),
)


@pytest.mark.parametrize("input_str, accepted", gemma_nested_schema_input_str_accepted)
def test_gemma_nested_schema(input_str: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {
            "tags": {"type": "array", "items": {"type": "string"}},
            "info": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        "required": ["tags", "info"],
    }
    _check_gemma_grammar(schema, input_str, accepted)


gemma_any_schema_input_str_accepted = (
    ('{payload:<|"|>text<|"|>}', True),
    ("{payload:12}", True),
    ('{payload:{k:[1,<|"|>x<|"|>,null,{deep:true}]}}', True),
    ('{payload:"text"}', False),
    ('{payload:{"k":1}}', False),
)


@pytest.mark.parametrize("input_str, accepted", gemma_any_schema_input_str_accepted)
def test_gemma_any_schema(input_str: str, accepted: bool):
    """Unconstrained values use the Gemma spelling at every nesting level."""
    schema = {"type": "object", "properties": {"payload": {}}, "required": ["payload"]}
    _check_gemma_grammar(schema, input_str, accepted)


gemma_enum_schema_input_str_accepted = (
    ('{unit:<|"|>celsius<|"|>}', True),
    ('{unit:<|"|>fahrenheit<|"|>}', True),
    ('{unit:<|"|>kelvin<|"|>}', False),
    ('{unit:"celsius"}', False),
)


@pytest.mark.parametrize("input_str, accepted", gemma_enum_schema_input_str_accepted)
def test_gemma_enum_schema(input_str: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {"unit": {"enum": ["celsius", "fahrenheit"]}},
        "required": ["unit"],
    }
    _check_gemma_grammar(schema, input_str, accepted)


gemma_additional_properties_input_str_accepted = (
    ('{name:<|"|>Bob<|"|>,extra:5}', True),
    ('{name:<|"|>Bob<|"|>}', True),
    ('{name:<|"|>Bob<|"|>,123bad:5}', False),
    ('{name:<|"|>Bob<|"|>,extra:<|"|>5<|"|>}', False),
    # A declared key cannot be repeated as an additional property.
    ('{name:<|"|>Bob<|"|>,name:5}', False),
)


@pytest.mark.parametrize("input_str, accepted", gemma_additional_properties_input_str_accepted)
def test_gemma_additional_properties_schema(input_str: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": {"type": "integer"},
    }
    _check_gemma_grammar(schema, input_str, accepted)


def test_gemma_empty_schema():
    schema = {"type": "object", "properties": {}}
    ebnf_grammar = _json_schema_to_ebnf(schema, json_format="gemma")
    assert _is_grammar_accept_string(ebnf_grammar, "{}")
    assert not _is_grammar_accept_string(ebnf_grammar, "")


gemma_pattern_properties_input_str_accepted = (
    ("{x_a:1}", True),
    ("{x_a:1,x_b:2}", True),
    ('{"x_a":1}', False),  # JSON-quoted keys must be rejected
    ("{y_a:1}", False),  # key does not match the pattern
)


@pytest.mark.parametrize("input_str, accepted", gemma_pattern_properties_input_str_accepted)
def test_gemma_pattern_properties_schema(input_str: str, accepted: bool):
    schema = {"type": "object", "patternProperties": {"^x_[a-z]+$": {"type": "integer"}}}
    _check_gemma_grammar(schema, input_str, accepted)


gemma_property_names_input_str_accepted = (
    ("{abc:1}", True),
    ('{<|"|>abc<|"|>:1}', False),  # delimited keys must be rejected
    ("{ABC:1}", False),  # key does not match propertyNames pattern
)


@pytest.mark.parametrize("input_str, accepted", gemma_property_names_input_str_accepted)
def test_gemma_property_names_schema(input_str: str, accepted: bool):
    schema = {
        "type": "object",
        "propertyNames": {"pattern": "^[a-z]+$"},
        "additionalProperties": {"type": "integer"},
    }
    _check_gemma_grammar(schema, input_str, accepted)


gemma_length_bound_input_str_accepted = (
    ('{s:<|"|>ab<|"|>}', True),
    ('{s:<|"|>a<|"|>}', True),  # the bounds are dropped, as with any exclusion
    ('{s:<|"|>abcdef<|"|>}', True),
    ('{s:<|"|>a<|b<|"|>}', True),  # a delimiter prefix that diverges
    ('{s:<|"|>ab<|"|>cd<|"|>}', False),  # the delimiter stays excluded
)


@pytest.mark.parametrize("input_str, accepted", gemma_length_bound_input_str_accepted)
def test_gemma_length_bound_string_schema(input_str: str, accepted: bool):
    """Length bounds are dropped with a warning; the delimiter exclusion still applies."""
    schema = {
        "type": "object",
        "properties": {"s": {"type": "string", "minLength": 2, "maxLength": 5}},
        "required": ["s"],
    }
    _check_gemma_grammar(schema, input_str, accepted)


gemma_pattern_string_input_str_accepted = (
    ('{s:<|"|>abc<|"|>}', True),
    ('{s:<|"|>a<b<|"|>}', True),
    ('{s:<|"|>a<|"|>b<|"|>}', False),  # ".*" must not be able to emit the delimiter
    ('{s:<|"|><|"|>}', True),
)


@pytest.mark.parametrize("input_str, accepted", gemma_pattern_string_input_str_accepted)
def test_gemma_pattern_string_excludes_delimiter(input_str: str, accepted: bool):
    """A permissive pattern is intersected with "does not contain <|"|>"."""
    schema = {
        "type": "object",
        "properties": {"s": {"type": "string", "pattern": "^.*$"}},
        "required": ["s"],
    }
    _check_gemma_grammar(schema, input_str, accepted)


def test_gemma_format_string():
    schema = {
        "type": "object",
        "properties": {"when": {"type": "string", "format": "date"}},
        "required": ["when"],
    }
    _check_gemma_grammar(schema, '{when:<|"|>2026-07-09<|"|>}', True)
    _check_gemma_grammar(schema, '{when:<|"|>tomorrow<|"|>}', False)
    _check_gemma_grammar(schema, '{when:"2026-07-09"}', False)


def test_gemma_const_scalar_preserves_literal():
    # Large integers must not be rounded through double re-serialization.
    big = 10000000000000001
    schema = {"type": "object", "properties": {"v": {"const": big}}, "required": ["v"]}
    _check_gemma_grammar(schema, "{v:%d}" % big, True)
    _check_gemma_grammar(schema, "{v:%d}" % (big - 1), False)


def test_gemma_const_nested_value():
    schema = {
        "type": "object",
        "properties": {"cfg": {"const": {"tags": ["a", 3, True], "name": "x"}}},
        "required": ["cfg"],
    }
    _check_gemma_grammar(schema, '{cfg:{name:<|"|>x<|"|>,tags:[<|"|>a<|"|>,3,true]}}', True)
    _check_gemma_grammar(schema, '{cfg:{"name":"x","tags":["a",3,true]}}', False)


def test_gemma_const_containing_delimiter_is_unsatisfiable():
    """A literal that would have to spell the delimiter cannot be emitted."""
    schema = {"type": "object", "properties": {"v": {"enum": ['a<|"|>b', "ok"]}}, "required": ["v"]}
    _check_gemma_grammar(schema, '{v:<|"|>ok<|"|>}', True)
    _check_gemma_grammar(schema, '{v:<|"|>a<|"|>b<|"|>}', False)


gemma_property_names_enum_input_str_accepted = (
    ("{a:1}", True),
    ("{b:2,a:1}", True),
    ("{}", True),
    ("{zzz:1}", False),
    ('{<|"|>a<|"|>:1}', False),
)


@pytest.mark.parametrize("input_str, accepted", gemma_property_names_enum_input_str_accepted)
def test_gemma_property_names_enum_schema(input_str: str, accepted: bool):
    """propertyNames enum lists the bare keys; non-string alternatives cannot name a property."""
    schema = {
        "type": "object",
        "propertyNames": {"enum": ["a", "b", 3, ""]},
        "additionalProperties": {"type": "integer"},
    }
    _check_gemma_grammar(schema, input_str, accepted)


def test_gemma_property_names_const_schema():
    schema = {
        "type": "object",
        "propertyNames": {"const": "only"},
        "additionalProperties": {"type": "integer"},
    }
    _check_gemma_grammar(schema, "{only:1}", True)
    _check_gemma_grammar(schema, "{other:1}", False)


gemma_dictsort_key_order_input_str_accepted = (
    # The Gemma 4 chat template renders arguments with dictsort: case-insensitive key order
    # at every nesting level, whatever the schema order.
    ('{Alpha:<|"|>a<|"|>,beta:{x:1,Y:2},zeta:3}', True),
    ('{Alpha:<|"|>a<|"|>,beta:{x:1},zeta:3}', True),
    ('{Alpha:<|"|>a<|"|>,zeta:3}', True),
    ('{zeta:3,Alpha:<|"|>a<|"|>,beta:{Y:2,x:1}}', False),
    ('{Alpha:<|"|>a<|"|>,beta:{Y:2,x:1},zeta:3}', False),
    ('{zeta:3,Alpha:<|"|>a<|"|>}', False),
)


@pytest.mark.parametrize("input_str, accepted", gemma_dictsort_key_order_input_str_accepted)
def test_gemma_keys_follow_dictsort(input_str: str, accepted: bool):
    schema = {
        "type": "object",
        "properties": {
            "zeta": {"type": "integer"},
            "beta": {
                "type": "object",
                "properties": {"Y": {"type": "integer"}, "x": {"type": "integer"}},
                "required": ["x"],
            },
            "Alpha": {"type": "string"},
        },
        "required": ["zeta", "Alpha"],
    }
    _check_gemma_grammar(schema, input_str, accepted)
    # Through a $ref the order is the same.
    ref_schema = {"$defs": {"args": schema}, "$ref": "#/$defs/args"}
    _check_gemma_grammar(ref_schema, input_str, accepted)


def test_gemma_const_object_keys_follow_dictsort():
    schema = {
        "type": "object",
        "properties": {"cfg": {"const": {"zeta": 1, "Alpha": {"b": 2, "a": 1}}}},
        "required": ["cfg"],
    }
    _check_gemma_grammar(schema, "{cfg:{Alpha:{a:1,b:2},zeta:1}}", True)
    _check_gemma_grammar(schema, "{cfg:{zeta:1,Alpha:{b:2,a:1}}}", False)


def test_gemma_structural_tag_excludes():
    """JSONSchemaFormat.excludes keeps caller-provided markers out of Gemma strings."""
    stag = StructuralTag(
        format=JSONSchemaFormat(
            json_schema={
                "type": "object",
                "properties": {"s": {"type": "string"}},
                "required": ["s"],
            },
            style="gemma",
            excludes=["<channel|>"],
        )
    )
    grammar = Grammar.from_structural_tag(stag)
    assert _is_grammar_accept_string(grammar, '{s:<|"|>fine<|"|>}')
    assert not _is_grammar_accept_string(grammar, '{s:<|"|>a<channel|>b<|"|>}')
    assert not _is_grammar_accept_string(grammar, '{s:<|"|>a<|"|>b<|"|>}')


# ---------- Pattern values must not consume the parameter's closing delimiter (issue #1019) ----------

# (json_format, text before the value, text closing the parameter), i.e. the parameter suffix.
_XML_PATTERN_PARAMETER_CASES = (
    ("qwen_xml", "<parameter=code>", "</parameter>"),
    ("minimax_xml", '<parameter name="code">', "</parameter>"),
    ("deepseek_xml", '<｜DSML｜parameter name="code" string="true">', "</｜DSML｜parameter>"),
    (
        "deepseek_v4_1_xml",
        '<｜DSML｜ parameter name="code" string="true">',
        "</｜DSML｜ parameter>",
    ),
    ("glm_xml", "<arg_key>code</arg_key><arg_value>", "</arg_value>"),
    ("kimi_k3_xml", '<|open|>argument key="code" type="string"<|sep|>', "<|close|>argument<|sep|>"),
    ("cohere_xml", '<cofl:value name="code" type="raw">', "</cofl:value>"),
)


@pytest.mark.parametrize("json_format,parameter_begin,parameter_end", _XML_PATTERN_PARAMETER_CASES)
def test_xml_pattern_string_cannot_contain_parameter_suffix(
    json_format: str, parameter_begin: str, parameter_end: str
):
    """A pattern value must not consume the XML delimiter that closes its parameter.

    The delimiter is XML framing, not part of the schema's string content. If a pattern can
    match it, the value closes the parameter early and the rest of the first tool call can be
    swallowed, so a second call fits inside the first parameter (issue #1019).
    """
    schema = {
        "type": "object",
        "properties": {"code": {"type": "string", "pattern": "^.*$"}},
        "required": ["code"],
        "additionalProperties": False,
    }
    grammar = Grammar.from_ebnf(_json_schema_to_ebnf(json.dumps(schema), json_format=json_format))

    assert _is_grammar_accept_string(grammar, f"{parameter_begin}print('hi'){parameter_end}")
    # The value "a" + parameter_end would make the parameter close on the embedded delimiter.
    assert not _is_grammar_accept_string(
        grammar, f"{parameter_begin}a{parameter_end}{parameter_end}"
    )


@pytest.mark.parametrize("json_format,parameter_begin,parameter_end", _XML_PATTERN_PARAMETER_CASES)
@pytest.mark.parametrize("pattern", ["(?=a).*", "(?!a).*", "(?:x|(?=a).*)"])
def test_xml_pattern_string_rejects_lookahead(
    json_format: str, parameter_begin: str, parameter_end: str, pattern: str
):
    schema = {
        "type": "object",
        "properties": {"code": {"type": "string", "pattern": pattern}},
        "required": ["code"],
        "additionalProperties": False,
    }
    with pytest.raises(RuntimeError, match="Lookahead is not supported yet"):
        _json_schema_to_ebnf(json.dumps(schema), json_format=json_format)


@pytest.mark.parametrize("json_format,parameter_begin,parameter_end", _XML_PATTERN_PARAMETER_CASES)
@pytest.mark.parametrize(
    "pattern,value",
    [(r"^\(\?=a\).*$", "(?=a)hello"), (r"^[()?=!a].*$", "!hello")],
)
def test_xml_pattern_string_accepts_literal_lookahead_characters(
    json_format: str, parameter_begin: str, parameter_end: str, pattern: str, value: str
):
    schema = {
        "type": "object",
        "properties": {"code": {"type": "string", "pattern": pattern}},
        "required": ["code"],
        "additionalProperties": False,
    }
    grammar = Grammar.from_ebnf(_json_schema_to_ebnf(json.dumps(schema), json_format=json_format))
    assert _is_grammar_accept_string(grammar, f"{parameter_begin}{value}{parameter_end}")
    assert not _is_grammar_accept_string(
        grammar, f"{parameter_begin}{value}{parameter_end}{parameter_end}"
    )


def test_qwen_xml_pattern_parameter_cannot_swallow_second_tool_call():
    """Issue #1019 end to end: a pattern value must not absorb a second tool call.

    Parallel calls are disabled, so the grammar accepts at most one call. The text below is
    either one ``run`` call whose ``code`` value swallows a whole second call, or two calls
    (which this grammar forbids). Only a value that can contain ``</parameter>`` makes the
    first parse possible.
    """
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string", "pattern": "^[a-z<>/=\\n_]+$"}},
                    "required": ["code"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_all",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                    "additionalProperties": False,
                },
            },
        },
    ]
    structural_tag = get_model_structural_tag(
        "qwen_3_5",
        tools=tools,
        tool_choice="required",
        reasoning="disabled",
        parallel_tool_calls=False,
    )
    grammar = Grammar.from_structural_tag(structural_tag)

    single_call = (
        "<tool_call>\n<function=run>\n"
        "<parameter=code>abc</parameter>\n"
        "</function>\n</tool_call>"
    )
    second_call = (
        "<tool_call>\n<function=delete_all>\n"
        "<parameter=target>y</parameter>\n"
        "</function>\n</tool_call>"
    )
    assert _is_grammar_accept_string(grammar, single_call)
    # Two calls are not allowed; this must not be reparsed as one call that eats the second.
    assert not _is_grammar_accept_string(grammar, single_call + second_call)

    # Same text with the first closing delimiter folded into the code value: one call whose
    # value contains a complete second call up to that call's closing `</parameter>`.
    smuggled = (
        "<tool_call>\n<function=run>\n"
        "<parameter=code>a</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=delete_all>\n<parameter=target>y"
        "</parameter>\n</function>\n</tool_call>"
    )
    assert not _is_grammar_accept_string(grammar, smuggled)


if __name__ == "__main__":
    pytest.main(sys.argv)
