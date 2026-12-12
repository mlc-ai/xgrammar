import json
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import pytest
from tokenizer_utils import load_tokenizer

import xgrammar as xgr
from xgrammar.structural_tag import JSONSchemaFormat, SequenceFormat, StructuralTag, TagFormat
from xgrammar.testing import _is_grammar_accept_string


class Profiler:
    def __init__(self, tokenizer_id: str):
        tokenizer = load_tokenizer(tokenizer_id, use_fast=True, trust_remote_code=True)
        self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
        self.compiler = xgr.GrammarCompiler(
            self.tokenizer_info, max_threads=16, cache_enabled=False
        )

    def profile_stag(
        self, structural_tag_format: Union[Dict[str, Any], StructuralTag], instance: str
    ):
        if isinstance(structural_tag_format, StructuralTag):
            structural_tag = structural_tag_format
        else:
            structural_tag = {"type": "structural_tag", "format": structural_tag_format}
        time_begin = time.monotonic_ns()
        compiled_grammar = self.compiler.compile_structural_tag(structural_tag)
        time_end = time.monotonic_ns()
        compiler_duration = time_end - time_begin
        print(f"Compiling structural tag {structural_tag_format}")
        print(f"Compile time: {compiler_duration / 1000 / 1000} ms")
        matcher = xgr.GrammarMatcher(compiled_grammar)
        token_bitmask = xgr.allocate_token_bitmask(1, self.tokenizer_info.vocab_size)

        print(f"Matching instance: {instance}")

        for char in instance:
            matcher.accept_string(char)
            time_begin = time.monotonic_ns()
            matcher.fill_next_token_bitmask(token_bitmask)
            time_end = time.monotonic_ns()

            duration = time_end - time_begin
            print(f"Time to generate mask: {duration / 1000} us, Character: '{char}'")


profiler: Optional[Profiler] = None
PROFILER_ON = True
tokenizer_id = "meta-llama/Llama-3.1-8B-Instruct"


@pytest.fixture(autouse=True, scope="module")
def disable_profiler(request):
    global PROFILER_ON
    global profiler
    # Import shared token check from conftest (handles env vars + cached login)
    from conftest import _hf_token_available, _hf_token_explicitly_disabled

    if not _hf_token_available() or _hf_token_explicitly_disabled(request.config):
        PROFILER_ON = False
    else:
        profiler = Profiler(tokenizer_id)


def check_stag_with_grammar(structural_tag_format: Dict[str, Any], expected_grammar_ebnf: str):
    structural_tag = {"type": "structural_tag", "format": structural_tag_format}
    stag_ebnf = xgr.Grammar.from_structural_tag(structural_tag)
    assert (
        str(stag_ebnf) == expected_grammar_ebnf
    ), f"Expected:\n{expected_grammar_ebnf}\nGot:\n{str(stag_ebnf)}"


def check_stag_with_instance(
    structural_tag_format: Union[Dict[str, Any], StructuralTag],
    instance: str,
    is_accepted: bool = True,
    debug_print: bool = False,
):
    if isinstance(structural_tag_format, StructuralTag):
        stag_grammar = xgr.Grammar.from_structural_tag(structural_tag_format)
    else:
        structural_tag = {"type": "structural_tag", "format": structural_tag_format}
        stag_grammar = xgr.Grammar.from_structural_tag(structural_tag)
    accepted = _is_grammar_accept_string(stag_grammar, instance, debug_print=debug_print)
    assert accepted == is_accepted
    if PROFILER_ON:
        profiler.profile_stag(structural_tag_format, instance)


const_string_stag_grammar = [
    (
        {"type": "const_string", "value": "Hello!"},
        r"""const_string ::= (("Hello!"))
root ::= ((const_string))
""",
    )
]

const_string_instance_is_accepted = [
    ("Hello!", True),
    ("Hello", False),
    ("Hello!!", False),
    ("HELLO!", False),
]


def test_const_string_empty():
    check_stag_with_instance({"type": "const_string", "value": ""}, "", True)
    check_stag_with_instance({"type": "const_string", "value": ""}, "x", False)


@pytest.mark.parametrize("stag_format, expected_grammar", const_string_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", const_string_instance_is_accepted)
def test_const_string_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted, debug_print=True)


json_schema_stag_grammar = [
    (
        {
            "type": "json_schema",
            "json_schema": {"type": "object", "properties": {"a": {"type": "string"}}},
        },
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
root_0 ::= (("{" [ \n\r\t]* "\"a\"" [ \n\r\t]* ":" [ \n\r\t]* basic_string [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
root ::= ((root_0))
""",
    )
]


json_schema_instance_is_accepted = [
    ('{"a": "hello"}', True),
    ('{"a": 123}', False),
    ('{"b": "hello"}', False),
    ("invalid json", False),
]


@pytest.mark.parametrize("stag_format, expected_grammar", json_schema_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", json_schema_instance_is_accepted)
def test_json_schema_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


qwen_parameter_xml_stag_grammar = [
    (
        {
            "type": "qwen_xml_parameter",
            "json_schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            },
        },
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
xml_string ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("</parameter>")
)
xml_any ::= ((xml_string) | (basic_array) | (basic_object))
xml_object ::= (([ \n\r\t]* "<parameter=" xml_variable_name ">" xml_object_2 "</parameter>" xml_object_properties{0, -1} [ \n\r\t]*) | ([ \n\r\t]*))
xml_variable_name ::= (([a-zA-Z_] [a-zA-Z0-9_]*))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
xml_object_properties ::= (([ \n\r\t]* "<parameter=" xml_variable_name ">" xml_object_properties_2 "</parameter>"))
root_0 ::= (([ \n\r\t]* "<parameter=name" ">" xml_string "</parameter>" root_part_0 [ \n\r\t]*))
root_prop_1 ::= (("0") | (root_prop_1_1 [1-9] [0-9]*))
root_part_0 ::= (([ \n\r\t]* "<parameter=age" ">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>"))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
xml_object_1 ::= ((basic_array) | (basic_object))
xml_object_2 ::= ((xml_string) | ([ \n\r\t]* xml_object_1 [ \n\r\t]*))
xml_object_properties_1 ::= ((basic_array) | (basic_object))
xml_object_properties_2 ::= ((xml_string) | ([ \n\r\t]* xml_object_properties_1 [ \n\r\t]*))
root_prop_1_1 ::= ("" | ("-"))
root ::= ((root_0))
""",
    )
]
qwen_parameter_xml_instance_is_accepted = [
    ("<parameter=name>Bob</parameter><parameter=age>\t100\n</parameter>", True),
    ("<parameter=name>Bob</parameter><parameter=age>\t100\n</parameter>", True),
    ("<parameter=name>Bob</parameter><parameter=age>100</parameter>", True),
    ("\n\t<parameter=name>Bob</parameter><parameter=age>100</parameter>", True),
    ('<parameter=name>"Bob&lt;"</parameter><parameter=age>100</parameter>', True),
    (
        """<parameter=name><!DOCTYPE html>
<html lang="en">
  <body><h1>Hello</h1></body>
</html></parameter><parameter=age>100</parameter>""",
        True,
    ),
]


@pytest.mark.parametrize("stag_format, expected_grammar", qwen_parameter_xml_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", qwen_parameter_xml_instance_is_accepted)
def test_qwen_parameter_xml_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


# JSONSchemaFormat with style="qwen_xml" (same behavior as qwen_xml_parameter)
json_schema_style_qwen_xml_stag_grammar = [
    (
        {
            "type": "json_schema",
            "json_schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            },
            "style": "qwen_xml",
        },
        qwen_parameter_xml_stag_grammar[0][1],  # same expected grammar as qwen_xml_parameter
    )
]


@pytest.mark.parametrize("stag_format, expected_grammar", json_schema_style_qwen_xml_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", qwen_parameter_xml_instance_is_accepted)
def test_json_schema_style_qwen_xml_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    """Test JSONSchemaFormat with style='qwen_xml' produces same grammar and acceptance."""
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


# JSONSchemaFormat with style="minimax_xml" (<parameter name="key">value</parameter>)
minimax_xml_instance_is_accepted = [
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
]
json_schema_style_minimax_xml_stag_grammar = [
    (
        {
            "type": "json_schema",
            "json_schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            },
            "style": "minimax_xml",
        },
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
xml_string ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("</parameter>")
)
xml_any ::= ((xml_string) | (basic_array) | (basic_object))
xml_object ::= (([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>" xml_object_properties{0, -1} [ \n\r\t]*) | ([ \n\r\t]*))
xml_variable_name ::= (([a-zA-Z_] [a-zA-Z0-9_]*))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
xml_object_properties ::= (([ \n\r\t]* "<parameter name=\"" xml_variable_name "\">" [ \n\r\t]* xml_any [ \n\r\t]* "</parameter>"))
root_0 ::= (([ \n\r\t]* "<parameter name=\"name" "\">" xml_string "</parameter>" root_part_0 [ \n\r\t]*))
root_prop_1 ::= (("0") | (root_prop_1_1 [1-9] [0-9]*))
root_part_0 ::= (([ \n\r\t]* "<parameter name=\"age" "\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</parameter>"))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
root_prop_1_1 ::= ("" | ("-"))
root ::= ((root_0))
""",
    )
]


@pytest.mark.parametrize(
    "stag_format, expected_grammar", json_schema_style_minimax_xml_stag_grammar
)
@pytest.mark.parametrize("instance, is_accepted", minimax_xml_instance_is_accepted)
def test_json_schema_style_minimax_xml_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    """Test JSONSchemaFormat with style='minimax_xml' (<parameter name=\"key\">value</parameter>)."""
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


# JSONSchemaFormat with style="deepseek_xml" (<｜DSML｜parameter name="key" string="true|false">value</｜DSML｜parameter>)
deepseek_xml_instance_is_accepted = [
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
]
json_schema_style_deepseek_xml_stag_grammar = [
    (
        {
            "type": "json_schema",
            "json_schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            },
            "style": "deepseek_xml",
        },
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
xml_string ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("</\uff5cDSML\uff5cparameter>")
)
xml_any ::= ((xml_string) | (basic_array) | (basic_object))
xml_object ::= (([ \n\r\t]* "<\uff5cDSML\uff5cparameter name=\"" xml_variable_name xml_object_2 xml_object_properties{0, -1} [ \n\r\t]*) | ([ \n\r\t]*))
xml_variable_name ::= (([a-zA-Z_] [a-zA-Z0-9_]*))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
xml_object_properties ::= (([ \n\r\t]* "<\uff5cDSML\uff5cparameter name=\"" xml_variable_name xml_object_properties_2))
root_0 ::= (([ \n\r\t]* "<\uff5cDSML\uff5cparameter name=\"name" "\" string=\"true\">" xml_string "</\uff5cDSML\uff5cparameter>" root_part_0 [ \n\r\t]*))
root_prop_1 ::= (("0") | (root_prop_1_1 [1-9] [0-9]*))
root_part_0 ::= (([ \n\r\t]* "<\uff5cDSML\uff5cparameter name=\"age" "\" string=\"false\">" [ \n\r\t]* root_prop_1 [ \n\r\t]* "</\uff5cDSML\uff5cparameter>"))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
xml_object_1 ::= ((basic_number) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
xml_object_2 ::= (("\" string=\"true\">" xml_string "</\uff5cDSML\uff5cparameter>") | ("\" string=\"false\">" [ \n\r\t]* xml_object_1 [ \n\r\t]* "</\uff5cDSML\uff5cparameter>"))
xml_object_properties_1 ::= ((basic_number) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
xml_object_properties_2 ::= (("\" string=\"true\">" xml_string "</\uff5cDSML\uff5cparameter>") | ("\" string=\"false\">" [ \n\r\t]* xml_object_properties_1 [ \n\r\t]* "</\uff5cDSML\uff5cparameter>"))
root_prop_1_1 ::= ("" | ("-"))
root ::= ((root_0))
""",
    )
]


@pytest.mark.parametrize(
    "stag_format, expected_grammar", json_schema_style_deepseek_xml_stag_grammar
)
@pytest.mark.parametrize("instance, is_accepted", deepseek_xml_instance_is_accepted)
def test_json_schema_style_deepseek_xml_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    """Test JSONSchemaFormat with style='deepseek_xml' (<｜DSML｜parameter name=\"key\" string=\"true|false\">value</｜DSML｜parameter>)."""
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


glm_xml_instance_is_accepted = [
    (
        "<arg_key>name</arg_key><arg_value>Bob</arg_value><arg_key>age</arg_key><arg_value>100</arg_value>",
        True,
    ),
    ("<arg_key>name</arg_key><arg_value>Bob</arg_value>", False),
    ("<parameter=name>Bob</parameter><parameter=age>100</parameter>", False),
    ('<parameter name="name">Bob</parameter><parameter name="age">100</parameter>', False),
]


@pytest.mark.parametrize("instance, is_accepted", glm_xml_instance_is_accepted)
def test_json_schema_style_glm_xml_format(instance: str, is_accepted: bool):
    """Test JSONSchemaFormat with style='glm_xml' (<arg_key>k</arg_key><arg_value>v</arg_value>)."""
    stag_format = {
        "type": "json_schema",
        "json_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
        },
        "style": "glm_xml",
    }
    structural_tag = {"type": "structural_tag", "format": stag_format}
    stag_grammar = xgr.Grammar.from_structural_tag(structural_tag)
    grammar_str = str(stag_grammar)
    assert "<arg_key>" in grammar_str
    assert "<arg_value>" in grammar_str

    check_stag_with_instance(stag_format, instance, is_accepted)


cohere_xml_instance_is_accepted = [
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
]


@pytest.mark.parametrize("instance, is_accepted", cohere_xml_instance_is_accepted)
def test_json_schema_style_cohere_xml_format(instance: str, is_accepted: bool):
    """Test JSONSchemaFormat with style='cohere_xml'."""
    stag_format = {
        "type": "json_schema",
        "json_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
        },
        "style": "cohere_xml",
    }
    structural_tag = {"type": "structural_tag", "format": stag_format}
    stag_grammar = xgr.Grammar.from_structural_tag(structural_tag)
    grammar_str = str(stag_grammar)
    assert "<cofl:value" in grammar_str
    assert ' name=\\"' in grammar_str
    assert ' type=\\"' in grammar_str
    assert "</cofl:value>" in grammar_str

    check_stag_with_instance(stag_format, instance, is_accepted)


def test_json_schema_style_cohere_xml_nested_values():
    """Test nested dict and list values through JSONSchemaFormat(style='cohere_xml')."""
    stag_format = {
        "type": "json_schema",
        "json_schema": {
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "properties": {"mode": {"type": "string"}, "enabled": {"type": "boolean"}},
                    "required": ["mode", "enabled"],
                },
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 2,
                },
            },
            "required": ["config", "items"],
        },
        "style": "cohere_xml",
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
    )
    named_list_item = accepted.replace(
        '<cofl:value type="raw">first</cofl:value>',
        '<cofl:value name="0" type="raw">first</cofl:value>',
    )

    check_stag_with_instance(stag_format, accepted, True)
    check_stag_with_instance(stag_format, named_list_item, False)


@pytest.mark.parametrize(
    "json_schema, instance, is_accepted",
    [
        # Referenced schemas use the resolved target's Cohere wrapper type.
        pytest.param(
            {"$ref": "#/$defs/Text"}, '<cofl:value name="value" type="raw">hello</cofl:value>', True
        ),
        pytest.param(
            {"$ref": "#/$defs/Text"},
            '<cofl:value name="value" type="json">hello</cofl:value>',
            False,
        ),
        # Mixed enum accepts the raw string branch and JSON scalar branch, but not mismatched tags.
        pytest.param(
            {"enum": ["ready", 7]}, '<cofl:value name="value" type="raw">ready</cofl:value>', True
        ),
        pytest.param(
            {"enum": ["ready", 7]}, '<cofl:value name="value" type="json">7</cofl:value>', True
        ),
        pytest.param(
            {"enum": ["ready", 7]}, '<cofl:value name="value" type="json">ready</cofl:value>', False
        ),
        # anyOf accepts the string branch's raw tag and rejects unrelated container tags.
        pytest.param(
            {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            '<cofl:value name="value" type="raw">hello</cofl:value>',
            True,
        ),
        pytest.param(
            {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            '<cofl:value name="value" type="dict">123</cofl:value>',
            False,
        ),
        # oneOf keeps object bodies paired with dict tags, not list tags.
        pytest.param(
            {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                        "required": ["id"],
                        "additionalProperties": False,
                    },
                    {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 1},
                ]
            },
            '<cofl:value name="value" type="dict">'
            '<cofl:value name="id" type="json">1</cofl:value>'
            "</cofl:value>",
            True,
        ),
        pytest.param(
            {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                        "required": ["id"],
                        "additionalProperties": False,
                    },
                    {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 1},
                ]
            },
            '<cofl:value name="value" type="list">'
            '<cofl:value name="id" type="json">1</cofl:value>'
            "</cofl:value>",
            False,
        ),
        # JSON Schema type arrays accept the integer json branch and reject unrelated dict tags.
        pytest.param(
            {"type": ["string", "integer"]},
            '<cofl:value name="value" type="json">123</cofl:value>',
            True,
        ),
        pytest.param(
            {"type": ["string", "integer"]},
            '<cofl:value name="value" type="dict">123</cofl:value>',
            False,
        ),
        # Single-schema allOf is transparent and uses its child schema's type handling.
        pytest.param(
            {"allOf": [{"type": "string"}]},
            '<cofl:value name="value" type="raw">hello</cofl:value>',
            True,
        ),
        pytest.param(
            {"allOf": [{"type": "string"}]},
            '<cofl:value name="value" type="json">hello</cofl:value>',
            False,
        ),
    ],
)
def test_json_schema_style_cohere_xml_type_correlation(
    json_schema: dict, instance: str, is_accepted: bool
):
    """Smoke-test Cohere type/body correlation through JSONSchemaFormat(style='cohere_xml')."""
    stag_format = {
        "type": "json_schema",
        "json_schema": {
            "type": "object",
            "$defs": {"Text": {"type": "string"}},
            "properties": {"value": json_schema},
            "required": ["value"],
            "additionalProperties": False,
        },
        "style": "cohere_xml",
    }

    check_stag_with_instance(stag_format, instance, is_accepted)


# JSONSchemaFormat with style="kimi_k3_xml"
# (<|open|>argument key="key" type="type"<|sep|>value<|close|>argument<|sep|>)
#
# The type attribute is pinned to each declared property's schema type, because the Kimi-K3
# tool-call parser reads it as a decoding switch: type="string" keeps the value as raw text,
# any other type JSON-decodes it. A mismatched attribute would therefore change the decoded
# argument's type.
kimi_k3_xml_instance_is_accepted = [
    (
        '<|open|>argument key="name" type="string"<|sep|>Bob<|close|>argument<|sep|>'
        '<|open|>argument key="age" type="number"<|sep|>100<|close|>argument<|sep|>',
        True,
    ),
    # Whitespace between argument tags is tolerated.
    (
        '<|open|>argument key="name" type="string"<|sep|>Bob<|close|>argument<|sep|>\n'
        '<|open|>argument key="age" type="number"<|sep|>\t100\n<|close|>argument<|sep|>',
        True,
    ),
    # Raw string values may span lines and contain markup-ish text.
    (
        '<|open|>argument key="name" type="string"<|sep|><!DOCTYPE html>\n'
        "<h1>Hello</h1><|close|>argument<|sep|>"
        '<|open|>argument key="age" type="number"<|sep|>100<|close|>argument<|sep|>',
        True,
    ),
    # An integer property renders as type="number"; the renderer never emits "integer".
    (
        '<|open|>argument key="name" type="string"<|sep|>Bob<|close|>argument<|sep|>'
        '<|open|>argument key="age" type="integer"<|sep|>100<|close|>argument<|sep|>',
        False,
    ),
    # A string property may not claim a non-string type: the parser would JSON-decode the
    # body and return a number instead of a string.
    (
        '<|open|>argument key="name" type="number"<|sep|>123<|close|>argument<|sep|>'
        '<|open|>argument key="age" type="number"<|sep|>100<|close|>argument<|sep|>',
        False,
    ),
    # Nor may the integer property claim to be a string.
    (
        '<|open|>argument key="name" type="string"<|sep|>Bob<|close|>argument<|sep|>'
        '<|open|>argument key="age" type="string"<|sep|>100<|close|>argument<|sep|>',
        False,
    ),
    # Missing required property.
    ('<|open|>argument key="name" type="string"<|sep|>Bob<|close|>argument<|sep|>', False),
    # Other XML parameter styles are rejected.
    ('<parameter name="name">Bob</parameter><parameter name="age">100</parameter>', False),
]


@pytest.mark.parametrize("instance, is_accepted", kimi_k3_xml_instance_is_accepted)
def test_json_schema_style_kimi_k3_xml_format(instance: str, is_accepted: bool):
    """Test JSONSchemaFormat with style='kimi_k3_xml'."""
    stag_format = {
        "type": "json_schema",
        "json_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
        },
        "style": "kimi_k3_xml",
    }
    structural_tag = {"type": "structural_tag", "format": stag_format}
    stag_grammar = xgr.Grammar.from_structural_tag(structural_tag)
    grammar_str = str(stag_grammar)
    assert '<|open|>argument key=\\"' in grammar_str
    assert "<|close|>argument<|sep|>" in grammar_str

    check_stag_with_instance(stag_format, instance, is_accepted)


def test_json_schema_style_kimi_k3_xml_empty_object():
    """style='kimi_k3_xml' with no properties accepts an empty argument list."""
    stag_format = {
        "type": "json_schema",
        "json_schema": {"type": "object", "properties": {}},
        "style": "kimi_k3_xml",
    }
    check_stag_with_instance(stag_format, "", True)
    check_stag_with_instance(stag_format, "\n", True)


def test_json_schema_style_kimi_k3_xml_object_argument_uses_json():
    """An object-valued argument uses a JSON body rather than nested XTML arguments."""
    stag_format = {
        "type": "json_schema",
        "json_schema": {
            "type": "object",
            "properties": {"value": {"type": "object"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        "style": "kimi_k3_xml",
    }
    argument_prefix = '<|open|>argument key="value" type="object"<|sep|>'
    argument_suffix = "<|close|>argument<|sep|>"

    check_stag_with_instance(stag_format, argument_prefix + "{}" + argument_suffix, True)
    check_stag_with_instance(stag_format, argument_prefix + '{"nested":1}' + argument_suffix, True)
    check_stag_with_instance(stag_format, argument_prefix + argument_suffix, False)
    check_stag_with_instance(
        stag_format,
        argument_prefix
        + '<|open|>argument key="nested" type="number"<|sep|>'
        + "1<|close|>argument<|sep|>"
        + argument_suffix,
        False,
    )


@pytest.mark.parametrize(
    "type_attr, value",
    [
        ("string", "x"),
        ("number", "1.5"),
        ("integer", "1"),
        ("boolean", "true"),
        ("object", '{"k": 1}'),
        ("array", "[1]"),
        ("null", "null"),
    ],
)
def test_json_schema_style_kimi_k3_xml_free_form_keys_allow_any_type(type_attr: str, value: str):
    """style='kimi_k3_xml' keeps every type attribute for keys with no declared schema.

    Only declared properties pin the attribute to their schema type. A free-form key (here
    from an unconstrained schema) may hold any value, so every type name stays legal.
    """
    stag_format = {"type": "json_schema", "json_schema": True, "style": "kimi_k3_xml"}
    check_stag_with_instance(
        stag_format,
        f'<|open|>argument key="k" type="{type_attr}"<|sep|>{value}<|close|>argument<|sep|>',
        True,
    )


def test_json_schema_style_kimi_k3_xml_escapes_key_attribute():
    r"""style='kimi_k3_xml' escapes & and " in the key attribute like the K3 renderer.

    The parser matches attribute values as [^"]* and then reverses `&quot;` / `&amp;`, so a
    raw quote in a key would truncate the attribute, and a key that literally contains
    `&amp;` would be decoded back into `&`.
    """
    stag_format = {
        "type": "json_schema",
        "json_schema": {
            "type": "object",
            "properties": {'we"ird&key': {"type": "string"}},
            "required": ['we"ird&key'],
        },
        "style": "kimi_k3_xml",
    }
    check_stag_with_instance(
        stag_format,
        '<|open|>argument key="we&quot;ird&amp;key" type="string"<|sep|>v<|close|>argument<|sep|>',
        True,
    )
    check_stag_with_instance(
        stag_format,
        '<|open|>argument key="we"ird&key" type="string"<|sep|>v<|close|>argument<|sep|>',
        False,
    )


def _kimi_k3_argument(key: str, type_attr: str, value: str) -> str:
    return (
        f'<|open|>argument key="{key}" type="{type_attr}"<|sep|>' f"{value}<|close|>argument<|sep|>"
    )


def _kimi_k3_schema_grammar(schema: Dict[str, Any], *, any_order: bool = False) -> xgr.Grammar:
    structural_tag = {
        "type": "structural_tag",
        "format": {
            "type": "json_schema",
            "json_schema": schema,
            "style": "kimi_k3_xml",
            "any_order": any_order,
        },
    }
    return xgr.Grammar.from_structural_tag(structural_tag)


def test_json_schema_style_kimi_k3_xml_all_value_types_and_nested_json():
    """K3 uses one XTML tag per outer argument and JSON inside arrays/objects."""

    schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "minLength": 2},
            "integer": {"type": "integer", "minimum": 1},
            "number": {"type": "number"},
            "flag": {"type": "boolean"},
            "empty": {"type": "null"},
            "labels": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
            "config": {
                "type": "object",
                "properties": {
                    "mode": {"enum": ["fast", "safe"]},
                    "retries": {"type": "integer"},
                    "nested": {
                        "type": "object",
                        "properties": {"enabled": {"type": "boolean"}},
                        "required": ["enabled"],
                        "additionalProperties": False,
                    },
                },
                "required": ["mode", "nested"],
                "additionalProperties": False,
            },
            "note": {"type": "string"},
        },
        "required": ["text", "integer", "number", "flag", "empty", "labels", "config"],
        "additionalProperties": False,
    }
    labels = json.dumps(["北京", "SF"], ensure_ascii=False)
    config = json.dumps(
        {"mode": "fast", "retries": 3, "nested": {"enabled": True}}, ensure_ascii=False
    )
    instance = (
        _kimi_k3_argument("text", "string", "ok")
        + _kimi_k3_argument("integer", "number", "2")
        + _kimi_k3_argument("number", "number", "1.5")
        + _kimi_k3_argument("flag", "boolean", "true")
        + _kimi_k3_argument("empty", "null", "null")
        + _kimi_k3_argument("labels", "array", labels)
        + _kimi_k3_argument("config", "object", config)
    )
    grammar = _kimi_k3_schema_grammar(schema)

    assert _is_grammar_accept_string(grammar, instance)
    # The optional outer `note` and optional nested `retries` may both be omitted.
    config_without_optional = json.dumps(
        {"mode": "fast", "nested": {"enabled": True}}, ensure_ascii=False
    )
    assert _is_grammar_accept_string(grammar, instance.replace(config, config_without_optional))

    # Every concrete outer schema type is tied to the type name emitted by _xtml_type.
    for key, expected_type, wrong_type in (
        ("text", "string", "number"),
        ("integer", "number", "string"),
        ("number", "number", "integer"),
        ("flag", "boolean", "string"),
        ("empty", "null", "string"),
        ("labels", "array", "object"),
        ("config", "object", "array"),
    ):
        assert not _is_grammar_accept_string(
            grammar,
            instance.replace(
                f'key="{key}" type="{expected_type}"', f'key="{key}" type="{wrong_type}"'
            ),
        )

    assert not _is_grammar_accept_string(
        grammar, instance.replace("<|sep|>ok<|close|>", "<|sep|>x<|close|>")
    )
    assert not _is_grammar_accept_string(
        grammar,
        instance.replace(
            'key="integer" type="number"<|sep|>2', 'key="integer" type="number"<|sep|>0'
        ),
    )
    assert not _is_grammar_accept_string(
        grammar, instance.replace(labels, json.dumps(["北京"], ensure_ascii=False))
    )
    assert not _is_grammar_accept_string(
        grammar, instance.replace(labels, json.dumps(["北京", "SF", "NY"], ensure_ascii=False))
    )
    assert not _is_grammar_accept_string(
        grammar, instance.replace(labels, json.dumps(["北京", 1], ensure_ascii=False))
    )
    assert not _is_grammar_accept_string(
        grammar, instance.replace(config, config.replace('"fast"', '"slow"'))
    )
    assert not _is_grammar_accept_string(
        grammar,
        instance.replace(config, json.dumps({"mode": "fast", "nested": {}}, ensure_ascii=False)),
    )
    assert not _is_grammar_accept_string(
        grammar,
        instance.replace(
            config,
            json.dumps(
                {"mode": "fast", "nested": {"enabled": True, "extra": 1}}, ensure_ascii=False
            ),
        ),
    )
    # A nested object is JSON, not another sequence of K3 argument tags.
    assert not _is_grammar_accept_string(
        grammar, instance.replace(config, _kimi_k3_argument("mode", "string", "fast"))
    )
    assert not _is_grammar_accept_string(
        grammar, instance + _kimi_k3_argument("extra", "string", "x")
    )


def test_json_schema_style_kimi_k3_xml_nested_refs_and_arrays_of_objects():
    entry_schema = {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "label": {"type": "string"}},
        "required": ["id", "label"],
        "additionalProperties": False,
    }
    schema = {
        "$defs": {"entry": entry_schema},
        "type": "object",
        "properties": {
            "entry": {"$ref": "#/$defs/entry"},
            "entries": {"type": "array", "items": {"$ref": "#/$defs/entry"}},
        },
        "required": ["entry", "entries"],
        "additionalProperties": False,
    }
    entry = json.dumps({"id": 1, "label": "主"}, ensure_ascii=False)
    entries = json.dumps([{"id": 2, "label": "备"}], ensure_ascii=False)
    instance = _kimi_k3_argument("entry", "object", entry) + _kimi_k3_argument(
        "entries", "array", entries
    )
    grammar = _kimi_k3_schema_grammar(schema)

    assert _is_grammar_accept_string(grammar, instance)
    assert not _is_grammar_accept_string(
        grammar, instance.replace(entry, json.dumps({"id": 1}, ensure_ascii=False))
    )
    assert not _is_grammar_accept_string(
        grammar,
        instance.replace(entries, json.dumps([{"id": "2", "label": "备"}], ensure_ascii=False)),
    )


def test_json_schema_style_kimi_k3_xml_pattern_properties_pin_each_value_type():
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "patternProperties": {
            "^metric_[a-z]+$": {"type": "number"},
            "^flag_[a-z]+$": {"type": "boolean"},
        },
        "additionalProperties": False,
    }
    instance = (
        _kimi_k3_argument("name", "string", "worker")
        + _kimi_k3_argument("metric_cpu", "number", "0.5")
        + _kimi_k3_argument("flag_hot", "boolean", "true")
    )
    grammar = _kimi_k3_schema_grammar(schema)

    assert _is_grammar_accept_string(grammar, instance)
    assert not _is_grammar_accept_string(
        grammar,
        instance.replace('key="metric_cpu" type="number"', 'key="metric_cpu" type="string"'),
    )
    assert not _is_grammar_accept_string(
        grammar, instance.replace('key="flag_hot" type="boolean"', 'key="flag_hot" type="string"')
    )
    assert not _is_grammar_accept_string(grammar, instance.replace("metric_cpu", "other"))


def test_json_schema_style_kimi_k3_xml_nested_pattern_properties_stay_json():
    schema = {
        "type": "object",
        "properties": {
            "payload": {
                "type": "object",
                "patternProperties": {"^x_[a-z]+$": {"type": "integer"}},
                "additionalProperties": False,
            }
        },
        "required": ["payload"],
        "additionalProperties": False,
    }
    prefix = '<|open|>argument key="payload" type="object"<|sep|>'
    suffix = "<|close|>argument<|sep|>"
    grammar = _kimi_k3_schema_grammar(schema)

    assert _is_grammar_accept_string(grammar, prefix + '{"x_count": 2}' + suffix)
    assert not _is_grammar_accept_string(grammar, prefix + '{"x_count": "2"}' + suffix)
    assert not _is_grammar_accept_string(grammar, prefix + '{"bad": 2}' + suffix)
    assert not _is_grammar_accept_string(
        grammar, prefix + _kimi_k3_argument("x_count", "number", "2") + suffix
    )


def test_json_schema_style_kimi_k3_xml_any_order_applies_outer_and_nested_objects():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "settings": {
                "type": "object",
                "properties": {"first": {"type": "integer"}, "second": {"type": "boolean"}},
                "required": ["first", "second"],
                "additionalProperties": False,
            },
        },
        "required": ["name", "settings"],
        "additionalProperties": False,
    }
    ordered = _kimi_k3_argument("name", "string", "n") + _kimi_k3_argument(
        "settings", "object", '{"first": 1, "second": true}'
    )
    reordered = _kimi_k3_argument(
        "settings", "object", '{"second": true, "first": 1}'
    ) + _kimi_k3_argument("name", "string", "n")

    ordered_grammar = _kimi_k3_schema_grammar(schema)
    any_order_grammar = _kimi_k3_schema_grammar(schema, any_order=True)
    assert _is_grammar_accept_string(ordered_grammar, ordered)
    assert not _is_grammar_accept_string(ordered_grammar, reordered)
    assert _is_grammar_accept_string(any_order_grammar, ordered)
    assert _is_grammar_accept_string(any_order_grammar, reordered)


def test_json_schema_style_kimi_k3_xml_const_enum_and_nullable_values():
    schema = {
        "type": "object",
        "properties": {
            "mode": {"enum": ["fast", "safe"]},
            "version": {"const": 3},
            "target": {"type": ["string", "null"]},
        },
        "required": ["mode", "version", "target"],
        "additionalProperties": False,
    }

    def instance(target_type: str, target_value: str) -> str:
        return (
            _kimi_k3_argument("mode", "string", "fast")
            + _kimi_k3_argument("version", "number", "3")
            + _kimi_k3_argument("target", target_type, target_value)
        )

    grammar = _kimi_k3_schema_grammar(schema)
    string_target = instance("string", "primary")
    assert _is_grammar_accept_string(grammar, string_target)
    assert _is_grammar_accept_string(grammar, instance("null", "null"))
    assert not _is_grammar_accept_string(grammar, string_target.replace("fast", "slow"))
    assert not _is_grammar_accept_string(
        grammar, string_target.replace("<|sep|>3<|close|>", "<|sep|>4<|close|>")
    )
    assert not _is_grammar_accept_string(
        grammar, string_target.replace('key="mode" type="string"', 'key="mode" type="number"')
    )
    assert not _is_grammar_accept_string(
        grammar, string_target.replace('key="version" type="number"', 'key="version" type="string"')
    )


def test_json_schema_style_minimax_m3_xml_fixed_nested_values():
    namespace = "]<]minimax[>["

    def element(name: str, value: str) -> str:
        return f"{namespace}<{name}>{value}{namespace}</{name}>"

    structural_tag = StructuralTag(
        format=JSONSchemaFormat(
            json_schema={
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["city", "days"],
                "additionalProperties": False,
            },
            style="minimax_m3_xml",
        )
    )
    valid = element("city", "Paris") + element("days", element("item", "1") + element("item", "2"))
    check_stag_with_instance(structural_tag, valid, True)
    check_stag_with_instance(structural_tag, valid.replace("</days>", "</wrong>"), False)


ebnf_grammar_stag_grammar = [
    (
        {
            "type": "grammar",
            "grammar": r"""root ::= "Hello!" number
            number ::= [0-9] | [0-9] number""",
        },
        r"""root_0 ::= (("Hello!" number))
number ::= (([0-9]) | ([0-9] number))
root ::= ((root_0))
""",
    )
]
ebnf_grammar_instance_is_accepted = [
    ("Hello!12345", True),
    ("Hello!0", True),
    ("Hello!", False),
    ("Hello!123a", False),
    ("Hi!123", False),
]


@pytest.mark.parametrize("stag_format, expected_grammar", ebnf_grammar_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", ebnf_grammar_instance_is_accepted)
def test_ebnf_grammar_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


lark_grammar_stag_grammar = [
    (
        {
            "type": "grammar",
            "grammar": 'start: "Hello!" number\nnumber: /[0-9]+/',
            "syntax": "lark",
        },
        r"""root_3 ::= (("Hello!" number))
number ::= ((root_0))
root_0 ::= ((root_1))
root_1 ::= (([0-9] root_1) | ([0-9]))
root ::= ((root_3))
""",
    )
]


@pytest.mark.parametrize("stag_format, expected_grammar", lark_grammar_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", ebnf_grammar_instance_is_accepted)
def test_lark_grammar_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


def test_lark_grammar_format_resolves_special_tokens_with_compiler_tokenizer():
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(["a", "<|tool|>", "b"]))
    structural_tag = {
        "type": "structural_tag",
        "format": {"type": "grammar", "grammar": 'start: <|tool|> "a"', "syntax": "lark"},
    }
    compiled = compiler.compile_structural_tag(json.dumps(structural_tag))

    matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    assert matcher.accept_token(1) and matcher.accept_token(0) and matcher.is_terminated()
    assert not xgr.GrammarMatcher(compiled).accept_token(0)


regex_stag_grammar = [
    (
        {"type": "regex", "pattern": "Hello![0-9]+"},
        r"""root_0 ::= (("H" "e" "l" "l" "o" "!" root_1))
root_1 ::= (([0-9] root_1) | ([0-9]))
root ::= ((root_0))
""",
    )
]
regex_instance_is_accepted = [
    ("Hello!12345", True),
    ("Hello!0", True),
    ("Hello!", False),
    ("Hello!123a", False),
    ("Hi!123", False),
]


@pytest.mark.parametrize("stag_format, expected_grammar", regex_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", regex_instance_is_accepted)
def test_regex_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


sequence_stag_grammar = [
    (
        {
            "type": "sequence",
            "elements": [
                {"type": "const_string", "value": "Hello!"},
                {"type": "json_schema", "json_schema": {"type": "number"}},
                {"type": "grammar", "grammar": 'root ::= "" | [-+*/]'},
                {"type": "regex", "pattern": "[simple]?"},
            ],
        },
        r"""const_string ::= (("Hello!"))
basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
root_0 ::= ((basic_number))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
root_1 ::= ("" | ([\-+*/]))
root_2 ::= ((root_1_1))
root_1_1 ::= ("" | ([simple]))
sequence ::= ((const_string root_0 root_1 root_2))
root ::= ((sequence))
""",
    )
]


sequence_instance_is_accepted = [
    ("Hello!123", True),
    ("Hello!Hello!", False),
    ("Hello!", False),
    ("123Hello!", False),
    ("???", False),
    ("Hello!123+", True),
    ("Hello!123-", True),
    ("Hello!123!", False),
    ("Hello!123s", True),
    ("Hello!123+s", True),
    ("Hello!123q", False),
]


@pytest.mark.parametrize("stag_format, expected_grammar", sequence_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", sequence_instance_is_accepted)
def test_sequence_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


or_stag_grammar = [
    (
        {
            "type": "or",
            "elements": [
                {"type": "const_string", "value": "Hello!"},
                {"type": "json_schema", "json_schema": {"type": "number"}},
            ],
        },
        r"""const_string ::= (("Hello!"))
basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
root_0 ::= ((basic_number))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
or ::= ((const_string) | (root_0))
root ::= ((or))
""",
    )
]


or_instance_is_accepted = [
    ("Hello!", True),
    ("123", True),
    ("Hello!Hello!", False),
    ("123Hello!", False),
    ("???", False),
]


@pytest.mark.parametrize("stag_format, expected_grammar", or_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", or_instance_is_accepted)
def test_or_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


tag_stag_grammar = [
    (
        {
            "type": "tag",
            "begin": "BEG",
            "content": {"type": "json_schema", "json_schema": {"type": "number"}},
            "end": "END",
        },
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
root_0 ::= ((basic_number))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
tag ::= (("BEG" root_0 "END"))
root ::= ((tag))
""",
    ),
    (
        {
            "type": "tag",
            "begin": "BEG",
            "content": {"type": "grammar", "grammar": "root ::= [+\\-]?[1-9][0-9]*"},
            "end": "END",
        },
        r"""root_0 ::= ((root_1 [1-9] [0-9]*))
root_1 ::= ("" | ([+\-]))
tag ::= (("BEG" root_0 "END"))
root ::= ((tag))
""",
    ),
    (
        {
            "type": "tag",
            "begin": "BEG",
            "content": {"type": "regex", "pattern": "[+\\-]?[1-9][0-9]*"},
            "end": "END",
        },
        r"""root_0 ::= ((root_1 [1-9] [0-9]*))
root_1 ::= ("" | ([+\-]))
tag ::= (("BEG" root_0 "END"))
root ::= ((tag))
""",
    ),
]


tag_instance_is_accepted = [
    ("BEG12345END", True),
    ("BEG123456END", True),
    ("BEG1234567END", True),
    ("BEG???END", False),
    ("BEG12345ENDEND", False),
]


@pytest.mark.parametrize("stag_format, expected_grammar", tag_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", tag_instance_is_accepted)
def test_tag_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


any_text_stag_grammar = [
    (
        {"type": "tag", "begin": "BEG", "content": {"type": "any_text"}, "end": "END"},
        r"""any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("END")
)
tag ::= (("BEG" any_text "END"))
root ::= ((tag))
""",
    )
]


any_text_instance_is_accepted = [
    ("BEGHello!END", True),
    ("BEGENENNDENEND", True),
    ("BEGENENDEN", False),
    ("BEGBEGENDEND", False),
]


@pytest.mark.parametrize("stag_format, expected_grammar", any_text_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", any_text_instance_is_accepted)
def test_any_text_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


any_text_only_stag_grammar = [
    (
        {"type": "any_text"},
        r"""any_text ::= (([\0-\U0010ffff]*))
root ::= ((any_text))
""",
    )
]


any_text_only_instance_is_accepted = [("ABCDEF", True), ("123456", True), ("", True)]


@pytest.mark.parametrize("stag_format, expected_grammar", any_text_only_stag_grammar)
@pytest.mark.parametrize("instance, is_accepted", any_text_only_instance_is_accepted)
def test_any_text_only_format(
    stag_format: Dict[str, Any], expected_grammar: str, instance: str, is_accepted: bool
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


def test_any_text_length_budgets():
    check_stag_with_grammar(
        {
            "type": "tag",
            "begin": "<think>",
            "content": {"type": "any_text", "max_tokens": 2, "max_chars": 4},
            "end": "</think>",
        },
        r"""any_text[max_tokens=2, max_chars=4] ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("</think>")
)
tag ::= (("<think>" any_text "</think>"))
root ::= ((tag))
""",
    )


def test_any_text_zero_token_budget_is_empty():
    check_stag_with_grammar(
        {"type": "any_text", "max_tokens": 0},
        r"""any_text[max_tokens=0] ::= ("")
root ::= ((any_text))
""",
    )


test_no_end_anytext_format_with_excludes_instance_is_accepted = [
    ("<TOOL>hello world", True),
    ("<TOOL>hello world<END>", True),
    ("<TOOL>", True),
]


@pytest.mark.parametrize(
    "instance, is_accepted", test_no_end_anytext_format_with_excludes_instance_is_accepted
)
def test_no_end_anytext_format_with_excludes(instance: str, is_accepted: bool):

    stag_format = {
        "type": "triggered_tags",
        "triggers": ["<TOOL>"],
        "tags": [
            {"begin": "<TOOL>", "content": {"type": "any_text", "excludes": ["<END>"]}, "end": ""}
        ],
        "at_least_one": True,
    }
    expected_grammar = r"""any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("<END>")
)
triggered_tags_group ::= (("" any_text))
triggered_tags_first ::= (("<TOOL>" any_text))
triggered_tags_sub ::= TagDispatch(
  ("<TOOL>", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=()
)
triggered_tags ::= ((triggered_tags_first triggered_tags_sub))
root ::= ((triggered_tags))
"""

    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


def _get_triggered_tag_format(at_least_one: bool, stop_after_first: bool):
    return {
        "type": "triggered_tags",
        "triggers": ["A"],
        "tags": [
            {"begin": "A1", "content": {"type": "const_string", "value": "L1"}, "end": "A"},
            {"begin": "A2", "content": {"type": "const_string", "value": "L2"}, "end": "A"},
        ],
        "at_least_one": at_least_one,
        "stop_after_first": stop_after_first,
    }


triggered_tag_stag_grammar = [
    (
        0,
        _get_triggered_tag_format(at_least_one=False, stop_after_first=False),
        r"""const_string ::= (("L1"))
const_string_1 ::= (("L2"))
triggered_tags_group ::= (("1" const_string "A") | ("2" const_string_1 "A"))
triggered_tags ::= TagDispatch(
  ("A", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=()
)
root ::= ((triggered_tags))
""",
    ),
    (
        1,
        _get_triggered_tag_format(at_least_one=True, stop_after_first=False),
        r"""const_string ::= (("L1"))
const_string_1 ::= (("L2"))
triggered_tags_group ::= (("1" const_string "A") | ("2" const_string_1 "A"))
triggered_tags_first ::= (("A1" const_string "A") | ("A2" const_string_1 "A"))
triggered_tags_sub ::= TagDispatch(
  ("A", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=()
)
triggered_tags ::= ((triggered_tags_first triggered_tags_sub))
root ::= ((triggered_tags))
""",
    ),
    (
        2,
        _get_triggered_tag_format(at_least_one=False, stop_after_first=True),
        r"""const_string ::= (("L1"))
const_string_1 ::= (("L2"))
triggered_tags_group ::= (("1" const_string "A") | ("2" const_string_1 "A"))
triggered_tags ::= TagDispatch(
  ("A", triggered_tags_group),
  loop_after_dispatch=false,
  excludes=()
)
root ::= ((triggered_tags))
""",
    ),
    (
        3,
        _get_triggered_tag_format(at_least_one=True, stop_after_first=True),
        r"""const_string ::= (("L1"))
const_string_1 ::= (("L2"))
triggered_tags ::= (("A1" const_string "A") | ("A2" const_string_1 "A"))
root ::= ((triggered_tags))
""",
    ),
]


triggered_tag_instance_accepted_results = [
    ("textA1L1AtextA2L2AText", [True, False, False, False]),
    ("textA1L1AtextA2L2A", [True, False, False, False]),
    ("A1L1Atext", [True, True, False, False]),
    ("A1L1AtextA2L2A", [True, True, False, False]),
    ("A1L1A", [True, True, True, True]),
    ("text", [True, False, True, False]),
    ("", [True, False, True, False]),
    ("AA", [False, False, False, False]),
    ("A1L2A", [False, False, False, False]),
    ("A1L1A2L2A", [False, False, False, False]),
]


@pytest.mark.parametrize("stag_id, stag_format, expected_grammar", triggered_tag_stag_grammar)
@pytest.mark.parametrize("instance, accepted_results", triggered_tag_instance_accepted_results)
def test_triggered_tag_format(
    stag_id: int,
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance: str,
    accepted_results: List[bool],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, accepted_results[stag_id])


test_triggered_tags_corner_case_data = [
    (
        {
            "type": "triggered_tags",
            "triggers": ["<start>"],
            "tags": [
                {
                    "begin": "<start>",
                    "content": {"type": "const_string", "value": "[TEXT]"},
                    "end": "<end>",
                }
            ],
        },
        r"""const_string ::= (("[TEXT]"))
triggered_tags_group ::= (("" const_string "<end>"))
triggered_tags ::= TagDispatch(
  ("<start>", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=()
)
root ::= ((triggered_tags))
""",
        [("<start>[TEXT]<end>[TEXT]<start>[TEXT]<end>[TEXT]", True)],
    )
]


@pytest.mark.parametrize(
    "stag_format, expected_grammar, instance_is_accepted_tuples",
    test_triggered_tags_corner_case_data,
)
def test_triggered_tags_corner_case(
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance_is_accepted_tuples: List[Tuple[str, bool]],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    for instance, is_accepted in instance_is_accepted_tuples:
        check_stag_with_instance(stag_format, instance, is_accepted)


triggered_tag_format = {
    "type": "triggered_tags",
    "triggers": ["A"],
    "tags": [
        {"begin": "A1", "content": {"type": "const_string", "value": "L1"}, "end": "A"},
        {"begin": "A2", "content": {"type": "const_string", "value": "L2"}, "end": "A"},
    ],
}


def _get_triggered_tag_with_outside_tag(at_least_one: bool, stop_after_first: bool):
    return {
        "type": "tag",
        "begin": "begin",
        "content": {
            "type": "triggered_tags",
            "triggers": ["A"],
            "tags": [
                {"begin": "A1", "content": {"type": "const_string", "value": "L1"}, "end": "A"},
                {"begin": "A2", "content": {"type": "const_string", "value": "L2"}, "end": "A"},
            ],
            "at_least_one": at_least_one,
            "stop_after_first": stop_after_first,
        },
        "end": "end",
    }


triggered_tag_with_outside_tag_stag_grammar = [
    (
        0,
        _get_triggered_tag_with_outside_tag(at_least_one=False, stop_after_first=False),
        r"""const_string ::= (("L1"))
const_string_1 ::= (("L2"))
triggered_tags_group ::= (("1" const_string "A") | ("2" const_string_1 "A"))
triggered_tags ::= TagDispatch(
  ("A", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=("end")
)
tag ::= (("begin" triggered_tags "end"))
root ::= ((tag))
""",
    ),
    (
        1,
        _get_triggered_tag_with_outside_tag(at_least_one=True, stop_after_first=False),
        r"""const_string ::= (("L1"))
const_string_1 ::= (("L2"))
triggered_tags_group ::= (("1" const_string "A") | ("2" const_string_1 "A"))
triggered_tags_first ::= (("A1" const_string "A") | ("A2" const_string_1 "A"))
triggered_tags_sub ::= TagDispatch(
  ("A", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=("end")
)
triggered_tags ::= ((triggered_tags_first triggered_tags_sub))
tag ::= (("begin" triggered_tags "end"))
root ::= ((tag))
""",
    ),
    (
        2,
        _get_triggered_tag_with_outside_tag(at_least_one=False, stop_after_first=True),
        r"""const_string ::= (("L1"))
const_string_1 ::= (("L2"))
triggered_tags_group ::= (("1" const_string "A") | ("2" const_string_1 "A"))
triggered_tags ::= TagDispatch(
  ("A", triggered_tags_group),
  loop_after_dispatch=false,
  excludes=("end")
)
tag ::= (("begin" triggered_tags "end"))
root ::= ((tag))
""",
    ),
    (
        3,
        _get_triggered_tag_with_outside_tag(at_least_one=True, stop_after_first=True),
        r"""const_string ::= (("L1"))
const_string_1 ::= (("L2"))
triggered_tags ::= (("A1" const_string "A") | ("A2" const_string_1 "A"))
tag ::= (("begin" triggered_tags "end"))
root ::= ((tag))
""",
    ),
]


triggered_tag_with_outside_tag_instance_accepted_results = [
    ("beginabcA1L1Atextend", [True, False, False, False]),
    ("beginA1L1AtextA2L2Aend", [True, True, False, False]),
    ("beginA1L1Aend", [True, True, True, True]),
    ("beginend", [True, False, True, False]),
    ("beginA1L1Aendabc", [False, False, False, False]),
    ("beginA1L2end", [False, False, False, False]),
]


@pytest.mark.parametrize(
    "stag_id, stag_format, expected_grammar", triggered_tag_with_outside_tag_stag_grammar
)
@pytest.mark.parametrize(
    "instance, accepted_results", triggered_tag_with_outside_tag_instance_accepted_results
)
def test_triggered_tag_with_outside_tag(
    stag_id: int,
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance: str,
    accepted_results: List[bool],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, accepted_results[stag_id])


def _get_tags_with_separator_format(at_least_one: bool, stop_after_first: bool):
    return {
        "type": "tags_with_separator",
        "tags": [
            {"begin": "A1", "content": {"type": "const_string", "value": "L1"}, "end": "A"},
            {"begin": "A2", "content": {"type": "const_string", "value": "L2"}, "end": "A"},
        ],
        "separator": "AA",
        "at_least_one": at_least_one,
        "stop_after_first": stop_after_first,
    }


tags_with_separator_stag_grammar = [
    (
        0,
        _get_tags_with_separator_format(at_least_one=False, stop_after_first=False),
        r"""const_string ::= (("L1"))
tag ::= (("1" const_string "A"))
const_string_1 ::= (("L2"))
tag_1 ::= (("2" const_string_1 "A"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("A" tags_with_separator_suffixes))
tags_with_separator_sub ::= ("" | ("AA" tags_with_separator_tags tags_with_separator_sub))
tags_with_separator ::= ("" | (tags_with_separator_tags tags_with_separator_sub))
root ::= ((tags_with_separator))
""",
    ),
    (
        1,
        _get_tags_with_separator_format(at_least_one=True, stop_after_first=False),
        r"""const_string ::= (("L1"))
tag ::= (("1" const_string "A"))
const_string_1 ::= (("L2"))
tag_1 ::= (("2" const_string_1 "A"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("A" tags_with_separator_suffixes))
tags_with_separator_sub ::= ("" | ("AA" tags_with_separator_tags tags_with_separator_sub))
tags_with_separator ::= ((tags_with_separator_tags tags_with_separator_sub))
root ::= ((tags_with_separator))
""",
    ),
    (
        2,
        _get_tags_with_separator_format(at_least_one=False, stop_after_first=True),
        r"""const_string ::= (("L1"))
tag ::= (("1" const_string "A"))
const_string_1 ::= (("L2"))
tag_1 ::= (("2" const_string_1 "A"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("A" tags_with_separator_suffixes))
tags_with_separator ::= ("" | (tags_with_separator_tags))
root ::= ((tags_with_separator))
""",
    ),
    (
        3,
        _get_tags_with_separator_format(at_least_one=True, stop_after_first=True),
        r"""const_string ::= (("L1"))
tag ::= (("1" const_string "A"))
const_string_1 ::= (("L2"))
tag_1 ::= (("2" const_string_1 "A"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("A" tags_with_separator_suffixes))
tags_with_separator ::= ((tags_with_separator_tags))
root ::= ((tags_with_separator))
""",
    ),
]


tags_with_separator_instance_accepted_results = [
    ("", [True, False, True, False]),
    ("A1L1A", [True, True, True, True]),
    ("A1L1AAAA2L2A", [True, True, False, False]),
    ("A1L1AA2L2A", [False, False, False, False]),
]


@pytest.mark.parametrize("stag_id, stag_format, expected_grammar", tags_with_separator_stag_grammar)
@pytest.mark.parametrize(
    "instance, accepted_results", tags_with_separator_instance_accepted_results
)
def test_tags_with_separator_format(
    stag_id: int,
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance: str,
    accepted_results: List[bool],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, accepted_results[stag_id])


def _get_tags_with_separator_format_with_outside_tag(at_least_one: bool, stop_after_first: bool):
    return {
        "type": "tag",
        "begin": "begin",
        "content": {
            "type": "tags_with_separator",
            "tags": [
                {"begin": "A1", "content": {"type": "const_string", "value": "L1"}, "end": "A"},
                {"begin": "A2", "content": {"type": "const_string", "value": "L2"}, "end": "A"},
            ],
            "separator": "AA",
            "at_least_one": at_least_one,
            "stop_after_first": stop_after_first,
        },
        "end": "end",
    }


tags_with_separator_with_outside_tag_stag_grammar = [
    (
        0,
        _get_tags_with_separator_format_with_outside_tag(
            at_least_one=False, stop_after_first=False
        ),
        r"""const_string ::= (("L1"))
tag ::= (("1" const_string "A"))
const_string_1 ::= (("L2"))
tag_1 ::= (("2" const_string_1 "A"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("A" tags_with_separator_suffixes))
tags_with_separator_sub ::= ("" | ("AA" tags_with_separator_tags tags_with_separator_sub))
tags_with_separator ::= ("" | (tags_with_separator_tags tags_with_separator_sub))
tag_2 ::= (("begin" tags_with_separator "end"))
root ::= ((tag_2))
""",
    ),
    (
        1,
        _get_tags_with_separator_format_with_outside_tag(at_least_one=True, stop_after_first=False),
        r"""const_string ::= (("L1"))
tag ::= (("1" const_string "A"))
const_string_1 ::= (("L2"))
tag_1 ::= (("2" const_string_1 "A"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("A" tags_with_separator_suffixes))
tags_with_separator_sub ::= ("" | ("AA" tags_with_separator_tags tags_with_separator_sub))
tags_with_separator ::= ((tags_with_separator_tags tags_with_separator_sub))
tag_2 ::= (("begin" tags_with_separator "end"))
root ::= ((tag_2))
""",
    ),
    (
        2,
        _get_tags_with_separator_format_with_outside_tag(at_least_one=False, stop_after_first=True),
        r"""const_string ::= (("L1"))
tag ::= (("1" const_string "A"))
const_string_1 ::= (("L2"))
tag_1 ::= (("2" const_string_1 "A"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("A" tags_with_separator_suffixes))
tags_with_separator ::= ("" | (tags_with_separator_tags))
tag_2 ::= (("begin" tags_with_separator "end"))
root ::= ((tag_2))
""",
    ),
    (
        3,
        _get_tags_with_separator_format_with_outside_tag(at_least_one=True, stop_after_first=True),
        r"""const_string ::= (("L1"))
tag ::= (("1" const_string "A"))
const_string_1 ::= (("L2"))
tag_1 ::= (("2" const_string_1 "A"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("A" tags_with_separator_suffixes))
tags_with_separator ::= ((tags_with_separator_tags))
tag_2 ::= (("begin" tags_with_separator "end"))
root ::= ((tag_2))
""",
    ),
]


tags_with_separator_with_outside_tag_instance_accepted_results = [
    ("beginend", [True, False, True, False]),
    ("beginA1L1Aend", [True, True, True, True]),
    ("beginA1L1AAAA2L2Aend", [True, True, False, False]),
    ("beginA1L1A", [False, False, False, False]),
    ("beginA1L1AA2L2Aend", [False, False, False, False]),
]


@pytest.mark.parametrize(
    "stag_id, stag_format, expected_grammar", tags_with_separator_with_outside_tag_stag_grammar
)
@pytest.mark.parametrize(
    "instance, accepted_results", tags_with_separator_with_outside_tag_instance_accepted_results
)
def test_tags_with_separator_format_with_outside_tag(
    stag_id: int,
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance: str,
    accepted_results: List[bool],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, accepted_results[stag_id])


# Test for empty separator in tags_with_separator
def _get_tags_with_empty_separator_format(at_least_one: bool, stop_after_first: bool):
    return {
        "type": "tags_with_separator",
        "tags": [
            {"begin": "<a>", "content": {"type": "const_string", "value": "X"}, "end": "</a>"},
            {"begin": "<b>", "content": {"type": "const_string", "value": "Y"}, "end": "</b>"},
        ],
        "separator": "",
        "at_least_one": at_least_one,
        "stop_after_first": stop_after_first,
    }


tags_with_empty_separator_stag_grammar = [
    (
        0,
        _get_tags_with_empty_separator_format(at_least_one=False, stop_after_first=False),
        r"""const_string ::= (("X"))
tag ::= (("a>" const_string "</a>"))
const_string_1 ::= (("Y"))
tag_1 ::= (("b>" const_string_1 "</b>"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("<" tags_with_separator_suffixes))
tags_with_separator_sub ::= ("" | (tags_with_separator_tags tags_with_separator_sub))
tags_with_separator ::= ("" | (tags_with_separator_tags tags_with_separator_sub))
root ::= ((tags_with_separator))
""",
    ),
    (
        1,
        _get_tags_with_empty_separator_format(at_least_one=True, stop_after_first=False),
        r"""const_string ::= (("X"))
tag ::= (("a>" const_string "</a>"))
const_string_1 ::= (("Y"))
tag_1 ::= (("b>" const_string_1 "</b>"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("<" tags_with_separator_suffixes))
tags_with_separator_sub ::= ("" | (tags_with_separator_tags tags_with_separator_sub))
tags_with_separator ::= ((tags_with_separator_tags tags_with_separator_sub))
root ::= ((tags_with_separator))
""",
    ),
    (
        2,
        _get_tags_with_empty_separator_format(at_least_one=False, stop_after_first=True),
        r"""const_string ::= (("X"))
tag ::= (("a>" const_string "</a>"))
const_string_1 ::= (("Y"))
tag_1 ::= (("b>" const_string_1 "</b>"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("<" tags_with_separator_suffixes))
tags_with_separator ::= ("" | (tags_with_separator_tags))
root ::= ((tags_with_separator))
""",
    ),
    (
        3,
        _get_tags_with_empty_separator_format(at_least_one=True, stop_after_first=True),
        r"""const_string ::= (("X"))
tag ::= (("a>" const_string "</a>"))
const_string_1 ::= (("Y"))
tag_1 ::= (("b>" const_string_1 "</b>"))
tags_with_separator_suffixes ::= ((tag) | (tag_1))
tags_with_separator_tags ::= (("<" tags_with_separator_suffixes))
tags_with_separator ::= ((tags_with_separator_tags))
root ::= ((tags_with_separator))
""",
    ),
]


tags_with_empty_separator_instance_accepted_results = [
    ("", [True, False, True, False]),
    ("<a>X</a>", [True, True, True, True]),
    ("<a>X</a><b>Y</b>", [True, True, False, False]),
    ("<b>Y</b><a>X</a><b>Y</b>", [True, True, False, False]),
    ("<a>X</a><a>X</a><a>X</a>", [True, True, False, False]),
    # Invalid cases
    ("<a>X</a>,<b>Y</b>", [False, False, False, False]),  # Has separator when none expected
    ("<c>Z</c>", [False, False, False, False]),  # Unknown tag
]


@pytest.mark.parametrize(
    "stag_id, stag_format, expected_grammar", tags_with_empty_separator_stag_grammar
)
@pytest.mark.parametrize(
    "instance, accepted_results", tags_with_empty_separator_instance_accepted_results
)
def test_tags_with_empty_separator_format(
    stag_id: int,
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance: str,
    accepted_results: List[bool],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, accepted_results[stag_id])


# ---------- OptionalFormat (0 or 1 occurrence) ----------

optional_stag_grammar = [
    (
        0,
        {"type": "optional", "content": {"type": "const_string", "value": "x"}},
        r"""const_string ::= (("x"))
optional ::= ("" | (const_string))
root ::= ((optional))
""",
    ),
    (
        1,
        {
            "type": "optional",
            "content": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "a"},
                    {"type": "const_string", "value": "b"},
                ],
            },
        },
        r"""const_string ::= (("a"))
const_string_1 ::= (("b"))
sequence ::= ((const_string const_string_1))
optional ::= ("" | (sequence))
root ::= ((optional))
""",
    ),
    (
        2,
        {
            "type": "optional",
            "content": {
                "type": "or",
                "elements": [
                    {"type": "const_string", "value": "A"},
                    {"type": "const_string", "value": "B"},
                ],
            },
        },
        r"""const_string ::= (("A"))
const_string_1 ::= (("B"))
or ::= ((const_string) | (const_string_1))
optional ::= ("" | (or))
root ::= ((optional))
""",
    ),
    (
        3,
        {
            "type": "optional",
            "content": {
                "type": "tag",
                "begin": "BEG",
                "content": {"type": "json_schema", "json_schema": {"type": "number"}},
                "end": "END",
            },
        },
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
root_0 ::= ((basic_number))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
tag ::= (("BEG" root_0 "END"))
optional ::= ("" | (tag))
root ::= ((optional))
""",
    ),
    (
        4,
        {"type": "optional", "content": {"type": "json_schema", "json_schema": {"type": "number"}}},
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
root_0 ::= ((basic_number))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
optional ::= ("" | (root_0))
root ::= ((optional))
""",
    ),
]

optional_instance_accepted_results = [
    ("", [True, True, True, True, True]),
    ("x", [True, False, False, False, False]),
    ("ab", [False, True, False, False, False]),
    ("A", [False, False, True, False, False]),
    ("B", [False, False, True, False, False]),
    ("BEG42END", [False, False, False, True, False]),
    ("42", [False, False, False, False, True]),
    ("-3.14", [False, False, False, False, True]),
    ("xx", [False, False, False, False, False]),
    ("abab", [False, False, False, False, False]),
    ("AB", [False, False, False, False, False]),
    ("BEG1ENDBEG2END", [False, False, False, False, False]),
    ("invalid", [False, False, False, False, False]),
]


@pytest.mark.parametrize("stag_id, stag_format, expected_grammar", optional_stag_grammar)
@pytest.mark.parametrize("instance, accepted_results", optional_instance_accepted_results)
def test_optional_format(
    stag_id: int,
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance: str,
    accepted_results: List[bool],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, accepted_results[stag_id])


# ---------- PlusFormat (1 or more occurrences) ----------

plus_stag_grammar = [
    (
        0,
        {"type": "plus", "content": {"type": "const_string", "value": "x"}},
        r"""const_string ::= (("x"))
plus_star ::= ("" | (const_string plus_star))
plus ::= ((const_string plus_star))
root ::= ((plus))
""",
    ),
    (
        1,
        {
            "type": "plus",
            "content": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "a"},
                    {"type": "const_string", "value": "b"},
                ],
            },
        },
        r"""const_string ::= (("a"))
const_string_1 ::= (("b"))
sequence ::= ((const_string const_string_1))
plus_star ::= ("" | (sequence plus_star))
plus ::= ((sequence plus_star))
root ::= ((plus))
""",
    ),
    (
        2,
        {
            "type": "plus",
            "content": {
                "type": "or",
                "elements": [
                    {"type": "const_string", "value": "A"},
                    {"type": "const_string", "value": "B"},
                ],
            },
        },
        r"""const_string ::= (("A"))
const_string_1 ::= (("B"))
or ::= ((const_string) | (const_string_1))
plus_star ::= ("" | (or plus_star))
plus ::= ((or plus_star))
root ::= ((plus))
""",
    ),
    (
        3,
        {
            "type": "plus",
            "content": {
                "type": "tag",
                "begin": "BEG",
                "content": {"type": "json_schema", "json_schema": {"type": "number"}},
                "end": "END",
            },
        },
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
root_0 ::= ((basic_number))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
tag ::= (("BEG" root_0 "END"))
plus_star ::= ("" | (tag plus_star))
plus ::= ((tag plus_star))
root ::= ((plus))
""",
    ),
    (
        4,
        {
            "type": "plus",
            "content": {"type": "optional", "content": {"type": "const_string", "value": "y"}},
        },
        r"""const_string ::= (("y"))
optional ::= ("" | (const_string))
plus_star ::= ("" | (optional plus_star))
plus ::= ((optional plus_star))
root ::= ((plus))
""",
    ),
]

plus_instance_accepted_results = [
    ("", [False, False, False, False, True]),
    ("x", [True, False, False, False, False]),
    ("xx", [True, False, False, False, False]),
    ("xxx", [True, False, False, False, False]),
    ("ab", [False, True, False, False, False]),
    ("abab", [False, True, False, False, False]),
    ("ababab", [False, True, False, False, False]),
    ("A", [False, False, True, False, False]),
    ("AB", [False, False, True, False, False]),
    ("BAB", [False, False, True, False, False]),
    ("BEG1END", [False, False, False, True, False]),
    ("BEG1ENDBEG2END", [False, False, False, True, False]),
    ("y", [False, False, False, False, True]),
    ("yy", [False, False, False, False, True]),
    ("yyy", [False, False, False, False, True]),
    ("invalid", [False, False, False, False, False]),
]


@pytest.mark.parametrize("stag_id, stag_format, expected_grammar", plus_stag_grammar)
@pytest.mark.parametrize("instance, accepted_results", plus_instance_accepted_results)
def test_plus_format(
    stag_id: int,
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance: str,
    accepted_results: List[bool],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, accepted_results[stag_id])


# ---------- StarFormat (0 or more occurrences) ----------

star_stag_grammar = [
    (
        0,
        {"type": "star", "content": {"type": "const_string", "value": "x"}},
        r"""const_string ::= (("x"))
star ::= ("" | (const_string star))
star_1 ::= ((star))
root ::= ((star_1))
""",
    ),
    (
        1,
        {
            "type": "star",
            "content": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "a"},
                    {"type": "const_string", "value": "b"},
                ],
            },
        },
        r"""const_string ::= (("a"))
const_string_1 ::= (("b"))
sequence ::= ((const_string const_string_1))
star ::= ("" | (sequence star))
star_1 ::= ((star))
root ::= ((star_1))
""",
    ),
    (
        2,
        {
            "type": "star",
            "content": {
                "type": "or",
                "elements": [
                    {"type": "const_string", "value": "A"},
                    {"type": "const_string", "value": "B"},
                ],
            },
        },
        r"""const_string ::= (("A"))
const_string_1 ::= (("B"))
or ::= ((const_string) | (const_string_1))
star ::= ("" | (or star))
star_1 ::= ((star))
root ::= ((star_1))
""",
    ),
    (
        3,
        {
            "type": "star",
            "content": {
                "type": "tag",
                "begin": "BEG",
                "content": {"type": "json_schema", "json_schema": {"type": "number"}},
                "end": "END",
            },
        },
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
root_0 ::= ((basic_number))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
tag ::= (("BEG" root_0 "END"))
star ::= ("" | (tag star))
star_1 ::= ((star))
root ::= ((star_1))
""",
    ),
    (
        4,
        {
            "type": "star",
            "content": {"type": "optional", "content": {"type": "const_string", "value": "z"}},
        },
        r"""const_string ::= (("z"))
optional ::= ("" | (const_string))
star ::= ("" | (optional star))
star_1 ::= ((star))
root ::= ((star_1))
""",
    ),
]

star_instance_accepted_results = [
    ("", [True, True, True, True, True]),
    ("x", [True, False, False, False, False]),
    ("xx", [True, False, False, False, False]),
    ("xxx", [True, False, False, False, False]),
    ("ab", [False, True, False, False, False]),
    ("abab", [False, True, False, False, False]),
    ("A", [False, False, True, False, False]),
    ("BAB", [False, False, True, False, False]),
    ("BEG1END", [False, False, False, True, False]),
    ("BEG1ENDBEG2END", [False, False, False, True, False]),
    ("z", [False, False, False, False, True]),
    ("zz", [False, False, False, False, True]),
    ("zzz", [False, False, False, False, True]),
    ("xz", [False, False, False, False, False]),
    ("invalid", [False, False, False, False, False]),
]


@pytest.mark.parametrize("stag_id, stag_format, expected_grammar", star_stag_grammar)
@pytest.mark.parametrize("instance, accepted_results", star_instance_accepted_results)
def test_star_format(
    stag_id: int,
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance: str,
    accepted_results: List[bool],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, accepted_results[stag_id])


# ---------- RepeatFormat (min to max occurrences) ----------

repeat_stag_grammar = [
    # const_string, unbounded (like star)
    (
        0,
        {"type": "repeat", "min": 0, "max": -1, "content": {"type": "const_string", "value": "x"}},
        r"""const_string ::= (("x"))
repeat ::= ((const_string{0, -1}))
root ::= ((repeat))
""",
    ),
    # const_string, 1+ (like plus)
    (
        1,
        {"type": "repeat", "min": 1, "max": -1, "content": {"type": "const_string", "value": "x"}},
        r"""const_string ::= (("x"))
repeat ::= ((const_string{1, -1}))
root ::= ((repeat))
""",
    ),
    # const_string, bounded [2, 3]
    (
        2,
        {"type": "repeat", "min": 2, "max": 3, "content": {"type": "const_string", "value": "a"}},
        r"""const_string ::= (("a"))
repeat ::= ((const_string{2, 3}))
root ::= ((repeat))
""",
    ),
    # const_string, [0, 2]
    (
        3,
        {"type": "repeat", "min": 0, "max": 2, "content": {"type": "const_string", "value": "b"}},
        r"""const_string ::= (("b"))
repeat ::= ((const_string{0, 2}))
root ::= ((repeat))
""",
    ),
    # sequence content, 1+ unbounded
    (
        4,
        {
            "type": "repeat",
            "min": 1,
            "max": -1,
            "content": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "a"},
                    {"type": "const_string", "value": "b"},
                ],
            },
        },
        r"""const_string ::= (("a"))
const_string_1 ::= (("b"))
sequence ::= ((const_string const_string_1))
repeat ::= ((sequence{1, -1}))
root ::= ((repeat))
""",
    ),
    # or content, [0, 3]
    (
        5,
        {
            "type": "repeat",
            "min": 0,
            "max": 3,
            "content": {
                "type": "or",
                "elements": [
                    {"type": "const_string", "value": "A"},
                    {"type": "const_string", "value": "B"},
                ],
            },
        },
        r"""const_string ::= (("A"))
const_string_1 ::= (("B"))
or ::= ((const_string) | (const_string_1))
repeat ::= ((or{0, 3}))
root ::= ((repeat))
""",
    ),
    # tag + json_schema content, 0+ unbounded
    (
        6,
        {
            "type": "repeat",
            "min": 0,
            "max": -1,
            "content": {
                "type": "tag",
                "begin": "BEG",
                "content": {"type": "json_schema", "json_schema": {"type": "number"}},
                "end": "END",
            },
        },
        r"""basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" [ \n\r\t]* basic_any basic_array_items{0, -1} [ \n\r\t]* "]") | ("[" [ \n\r\t]* "]"))
basic_object ::= (("{" [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any basic_object_properties{0, -1} [ \n\r\t]* "}") | ("{" [ \n\r\t]* "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= (([ \n\r\t]* "," [ \n\r\t]* basic_any))
basic_object_properties ::= (([ \n\r\t]* "," [ \n\r\t]* basic_string [ \n\r\t]* ":" [ \n\r\t]* basic_any))
root_0 ::= ((basic_number))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))
tag ::= (("BEG" root_0 "END"))
repeat ::= ((tag{0, -1}))
root ::= ((repeat))
""",
    ),
    # optional content, [0, 2]
    (
        7,
        {
            "type": "repeat",
            "min": 0,
            "max": 2,
            "content": {"type": "optional", "content": {"type": "const_string", "value": "y"}},
        },
        r"""const_string ::= (("y"))
optional ::= ("" | (const_string))
repeat ::= ((optional{0, 2}))
root ::= ((repeat))
""",
    ),
    # const_string, max > 256 (unbounded; -1 already covers “no small cap”)
    (
        8,
        {"type": "repeat", "min": 0, "max": -1, "content": {"type": "const_string", "value": "z"}},
        r"""const_string ::= (("z"))
repeat ::= ((const_string{0, -1}))
root ::= ((repeat))
""",
    ),
    # const_string, max = 300 (> 128) bounded
    (
        9,
        {"type": "repeat", "min": 0, "max": 300, "content": {"type": "const_string", "value": "z"}},
        r"""const_string ::= (("z"))
repeat ::= ((const_string{0, 300}))
root ::= ((repeat))
""",
    ),
    # const_string, min=1 max=400 (> 128)
    (
        10,
        {"type": "repeat", "min": 1, "max": 400, "content": {"type": "const_string", "value": "w"}},
        r"""const_string ::= (("w"))
repeat ::= ((const_string{1, 400}))
root ::= ((repeat))
""",
    ),
]

repeat_instance_accepted_results = [
    # instance -> [accepted for stag 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    ("", [True, False, False, True, False, True, True, True, True, True, False]),
    ("x", [True, True, False, False, False, False, False, False, False, False, False]),
    ("xx", [True, True, False, False, False, False, False, False, False, False, False]),
    ("xxx", [True, True, False, False, False, False, False, False, False, False, False]),
    ("a", [False, False, False, False, False, False, False, False, False, False, False]),
    ("aa", [False, False, True, False, False, False, False, False, False, False, False]),
    ("aaa", [False, False, True, False, False, False, False, False, False, False, False]),
    ("aaaa", [False, False, False, False, False, False, False, False, False, False, False]),
    ("b", [False, False, False, True, False, False, False, False, False, False, False]),
    ("bb", [False, False, False, True, False, False, False, False, False, False, False]),
    ("bbb", [False, False, False, False, False, False, False, False, False, False, False]),
    ("ab", [False, False, False, False, True, False, False, False, False, False, False]),
    ("abab", [False, False, False, False, True, False, False, False, False, False, False]),
    ("A", [False, False, False, False, False, True, False, False, False, False, False]),
    ("B", [False, False, False, False, False, True, False, False, False, False, False]),
    ("AB", [False, False, False, False, False, True, False, False, False, False, False]),
    ("AAB", [False, False, False, False, False, True, False, False, False, False, False]),
    ("AABA", [False, False, False, False, False, False, False, False, False, False, False]),
    ("AAAB", [False, False, False, False, False, False, False, False, False, False, False]),
    ("BEG1END", [False, False, False, False, False, False, True, False, False, False, False]),
    (
        "BEG1ENDBEG2END",
        [False, False, False, False, False, False, True, False, False, False, False],
    ),
    ("y", [False, False, False, False, False, False, False, True, False, False, False]),
    ("yy", [False, False, False, False, False, False, False, True, False, False, False]),
    ("yyy", [False, False, False, False, False, False, False, False, False, False, False]),
    ("z", [False, False, False, False, False, False, False, False, True, True, False]),
    ("zz", [False, False, False, False, False, False, False, False, True, True, False]),
    ("z" * 100, [False, False, False, False, False, False, False, False, True, True, False]),
    ("z" * 350, [False, False, False, False, False, False, False, False, True, False, False]),
    ("w", [False, False, False, False, False, False, False, False, False, False, True]),
    ("ww", [False, False, False, False, False, False, False, False, False, False, True]),
    ("w" * 100, [False, False, False, False, False, False, False, False, False, False, True]),
    ("w" * 450, [False, False, False, False, False, False, False, False, False, False, False]),
    ("invalid", [False, False, False, False, False, False, False, False, False, False, False]),
]


@pytest.mark.parametrize("stag_id, stag_format, expected_grammar", repeat_stag_grammar)
@pytest.mark.parametrize("instance, accepted_results", repeat_instance_accepted_results)
def test_repeat_format(
    stag_id: int,
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance: str,
    accepted_results: List[bool],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, accepted_results[stag_id])


compound_stag_instance_is_accepted = [
    # Llama JSON-based tool calling
    (
        {
            "type": "triggered_tags",
            "triggers": ['{"name":'],
            "tags": [
                {
                    "begin": '{"name": "func1", "parameters": ',
                    "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                    "end": "}",
                },
                {
                    "begin": '{"name": "func2", "parameters": ',
                    "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                    "end": "}",
                },
            ],
        },
        [
            (
                '<text>{"name": "func2", "parameters": {"arg": 10}}<text>{"name": "func1", "parameters": {"arg": "123"}}<text>',
                True,
            ),
            ('<text>{"name": "func3", "parameters": {"arg": 10}}', False),
        ],
    ),
    # Force think
    (
        {
            "type": "sequence",
            "elements": [
                {
                    "type": "tag",
                    "begin": "<think>",
                    "content": {"type": "any_text"},
                    "end": "</think>",
                },
                {
                    "type": "triggered_tags",
                    "triggers": ["<function="],
                    "tags": [
                        {
                            "begin": "<function=func1>",
                            "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                            "end": "</function>",
                        },
                        {
                            "begin": "<function=func2>",
                            "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                            "end": "</function>",
                        },
                    ],
                },
            ],
        },
        [
            (
                '<think>[any_text]</think>[any_text]<function=func2>{"arg": 10}</function>[any_text]<function=func1>{"arg": 10}</function>[any_text]',
                True,
            ),
            (
                '[any_text]<function=func2>{"arg": 10}</function>[any_text]<function=func1>{"arg": 10}</function>[any_text]',
                False,
            ),
            ('<think>[any_text]</think>[any_text]<function=func3>{"arg": 10}', False),
        ],
    ),
    # Think & Force tool calling (Llama style)
    (
        {
            "type": "sequence",
            "elements": [
                {
                    "type": "tag",
                    "begin": "<think>",
                    "content": {"type": "any_text"},
                    "end": "</think>",
                },
                {
                    "type": "triggered_tags",
                    "triggers": ["<function="],
                    "tags": [
                        {
                            "begin": "<function=func1>",
                            "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                            "end": "</function>",
                        },
                        {
                            "begin": "<function=func2>",
                            "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                            "end": "</function>",
                        },
                    ],
                    "stop_after_first": True,
                    "at_least_one": True,
                },
            ],
        },
        [
            ('<think>[any_text]</think><function=func2>{"arg": 10}</function>', True),
            ('<think>[any_text]</think>[any_text]<function=func2>{"arg": 10}</function>', False),
            ('<think>[any_text]</think><function=func2>{"arg": 10}</function>[any_text]', False),
        ],
    ),
    # Think & force tool calling (DeepSeek style)
    (
        {
            "type": "sequence",
            "elements": [
                {
                    "type": "tag",
                    "begin": "<think>",
                    "content": {"type": "any_text"},
                    "end": "</think>",
                },
                {
                    "type": "triggered_tags",
                    "triggers": ["<｜tool▁calls▁begin｜>"],
                    "tags": [
                        {
                            "begin": "<｜tool▁calls▁begin｜>",
                            "end": "<｜tool▁calls▁end｜>",
                            "content": {
                                "type": "tags_with_separator",
                                "separator": "\n",
                                "tags": [
                                    {
                                        "begin": "<｜tool▁call▁begin｜>function<｜tool▁sep｜>function_name_1\n```json\n",
                                        "content": {
                                            "type": "json_schema",
                                            "json_schema": {"type": "object"},
                                        },
                                        "end": "\n```<｜tool▁call▁end｜>",
                                    },
                                    {
                                        "begin": "<｜tool▁call▁begin｜>function<｜tool▁sep｜>function_name_2\n```json\n",
                                        "content": {
                                            "type": "json_schema",
                                            "json_schema": {"type": "object"},
                                        },
                                        "end": "\n```<｜tool▁call▁end｜>",
                                    },
                                ],
                            },
                        }
                    ],
                    "stop_after_first": True,
                },
            ],
        },
        [
            ("<think>[any_text]</think>[any_text]", True),
            ("<think>[any_text]</think>[any_text]<｜tool▁calls▁begin｜><｜tool▁calls▁end｜>", True),
            (
                """<think>[any_text]</think>[any_text]<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>function_name_1
```json
{"arg": 10}
```<｜tool▁call▁end｜>
<｜tool▁call▁begin｜>function<｜tool▁sep｜>function_name_2
```json
{"arg": 10}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>""",
                True,
            ),
            (
                """<think>[any_text]</think>[any_text]<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>function_name_3
```json
{"arg": 10}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>""",
                False,
            ),
            (
                """<think>[any_text]</think>[any_text]<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>function_name_2
```json
{"arg": 10}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>[any_text]""",
                False,
            ),
        ],
    ),
    # Force non-think mode
    (
        {
            "type": "sequence",
            "elements": [
                {"type": "const_string", "value": "<think></think>"},
                {
                    "type": "triggered_tags",
                    "triggers": ["<tool_call>"],
                    "tags": [
                        {
                            "begin": '<tool_call>\n{"name": "func1", "arguments": ',
                            "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                            "end": "}\n</tool_call>",
                        },
                        {
                            "begin": '<tool_call>\n{"name": "func2", "arguments": ',
                            "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                            "end": "}\n</tool_call>",
                        },
                    ],
                },
            ],
        },
        [
            (
                '<think></think>[any_text]<tool_call>\n{"name": "func1", "arguments": {"arg": 10}}\n</tool_call>[any_text]',
                True,
            ),
            (
                '<think>abcd</think>[any_text]<tool_call>\n{"name": "func1", "arguments": {"arg": 10}}\n</tool_call>[any_text]',
                False,
            ),
        ],
    ),
]


@pytest.mark.parametrize(
    "stag_format, instance_is_accepted_tuples", compound_stag_instance_is_accepted
)
def test_compound_format(
    stag_format: Dict[str, Any], instance_is_accepted_tuples: List[Tuple[str, bool]]
):
    for instance, is_accepted in instance_is_accepted_tuples:
        check_stag_with_instance(stag_format, instance, is_accepted)


end_string_detector_test_data = [
    (
        {
            "type": "tag",
            "begin": "<start>",
            "content": {
                "type": "sequence",
                "elements": [{"type": "const_string", "value": "[TEXT]"}, {"type": "any_text"}],
            },
            "end": "<end>",
        },
        r"""const_string ::= (("[TEXT]"))
any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("<end>")
)
sequence ::= ((const_string any_text))
tag ::= (("<start>" sequence "<end>"))
root ::= ((tag))
""",
        [
            ("<start>[TEXT]<end>", True),
            ("<start>[TEXT]abcde<end>", True),
            ("<start>[TEXT]abcde", False),
            ("<start><end>", False),
        ],
    ),
    (
        # Detect the end string for nested structures
        {
            "type": "tag",
            "begin": "<start>",
            "content": {
                "type": "or",
                "elements": [
                    {
                        "type": "triggered_tags",
                        "triggers": ["<start2"],
                        "tags": [
                            {"begin": "<start2>", "content": {"type": "any_text"}, "end": "<end2>"}
                        ],
                        "at_least_one": True,
                    },
                    {
                        "type": "sequence",
                        "elements": [
                            {"type": "const_string", "value": "[TEXT2]"},
                            {"type": "any_text"},
                        ],
                    },
                    {
                        "type": "tags_with_separator",
                        "tags": [
                            {"begin": "<start3>", "content": {"type": "any_text"}, "end": "<end3>"}
                        ],
                        "separator": "<sep>",
                    },
                ],
            },
            "end": "<end>",
        },
        r"""any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("<end2>")
)
triggered_tags_group ::= ((">" any_text "<end2>"))
triggered_tags_first ::= (("<start2>" any_text "<end2>"))
triggered_tags_sub ::= TagDispatch(
  ("<start2", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=("<end>")
)
triggered_tags ::= ((triggered_tags_first triggered_tags_sub))
const_string ::= (("[TEXT2]"))
any_text_1 ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("<end>")
)
sequence ::= ((const_string any_text_1))
any_text_2 ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("<end3>")
)
tag ::= (("<start3>" any_text_2 "<end3>"))
tags_with_separator_tags ::= ((tag))
tags_with_separator_sub ::= ("" | ("<sep>" tags_with_separator_tags tags_with_separator_sub))
tags_with_separator ::= ("" | (tags_with_separator_tags tags_with_separator_sub))
or ::= ((triggered_tags) | (sequence) | (tags_with_separator))
tag_1 ::= (("<start>" or "<end>"))
root ::= ((tag_1))
""",
        [
            ("<start><start2>[TEXT]<end2><end>", True),
            ("<start><start2><end2><end>", True),
            ("<start>[TEXT2]abc<end>", True),
            ("<start><start3>abc<end3><end>", True),
            ("<start><start3><end3><end>", True),
            ("<start><end>", True),
            ("<start>[TEXT2]", False),
        ],
    ),
    (
        # Also in nested structures, but none end string can be detected
        {
            "type": "or",
            "elements": [
                {
                    "type": "triggered_tags",
                    "triggers": ["<start2"],
                    "tags": [
                        {"begin": "<start2>", "content": {"type": "any_text"}, "end": "<end2>"}
                    ],
                    "at_least_one": True,
                },
                {
                    "type": "sequence",
                    "elements": [{"type": "const_string", "value": "[TEXT]"}, {"type": "any_text"}],
                },
                {
                    "type": "or",
                    "elements": [
                        {
                            "type": "tags_with_separator",
                            "tags": [
                                {
                                    "begin": "<start3>",
                                    "content": {"type": "any_text"},
                                    "end": "<end3>",
                                }
                            ],
                            "separator": "<sep>",
                            "at_least_one": True,
                        },
                        {
                            "type": "sequence",
                            "elements": [
                                {"type": "const_string", "value": "[TEXT2]"},
                                {"type": "any_text"},
                            ],
                        },
                    ],
                },
            ],
        },
        r"""any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("<end2>")
)
triggered_tags_group ::= ((">" any_text "<end2>"))
triggered_tags_first ::= (("<start2>" any_text "<end2>"))
triggered_tags_sub ::= TagDispatch(
  ("<start2", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=()
)
triggered_tags ::= ((triggered_tags_first triggered_tags_sub))
const_string ::= (("[TEXT]"))
any_text_1 ::= (([\0-\U0010ffff]*))
sequence ::= ((const_string any_text_1))
any_text_2 ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("<end3>")
)
tag ::= (("<start3>" any_text_2 "<end3>"))
tags_with_separator_tags ::= ((tag))
tags_with_separator_sub ::= ("" | ("<sep>" tags_with_separator_tags tags_with_separator_sub))
tags_with_separator ::= ((tags_with_separator_tags tags_with_separator_sub))
const_string_1 ::= (("[TEXT2]"))
sequence_1 ::= ((const_string_1 any_text_1))
or ::= ((tags_with_separator) | (sequence_1))
or_1 ::= ((triggered_tags) | (sequence) | (or))
root ::= ((or_1))
""",
        [
            ("<start2>abc<end2>abcdef", True),
            ("[TEXT]abc", True),
            ("[TEXT]", True),
            ("<start3>abc<end3>", True),
            ("<start3>abc<end3><sep><start3>def<end3>", True),
            ("[TEXT2]def", True),
            ("[TEXT2]", True),
            ("<start>abc<end>", False),
            ("<start2>abc", False),
            ("abc<end2>", False),
            ("<start3>abc", False),
            ("<start3>abc<end3><start3>def<end3>", False),
            ("random text", False),
        ],
    ),
]


@pytest.mark.parametrize(
    "stag_format, expected_grammar, instance_is_accepted_tuples", end_string_detector_test_data
)
def test_end_string_detector(
    stag_format: Dict[str, Any],
    expected_grammar: str,
    instance_is_accepted_tuples: List[Tuple[str, bool]],
):
    check_stag_with_grammar(stag_format, expected_grammar)
    for instance, is_accepted in instance_is_accepted_tuples:
        check_stag_with_instance(stag_format, instance, is_accepted)


# Test cases for JSON format and parsing errors (need string input)
json_format_error_test_data = [
    # JSON Parsing Errors
    (
        '{"type": "structural_tag", "format": {"type": "const_string", "value": "hello"',
        "Failed to parse JSON",
    ),
    ('"not_an_object"', "Structural tag must be an object"),
    (
        '{"type": "wrong_type", "format": {"type": "const_string", "value": "hello"}}',
        'Structural tag\'s type must be a string "structural_tag"',
    ),
    ('{"type": "structural_tag"}', "Structural tag must have a format field"),
    # Format Parsing Errors
    ('{"type": "structural_tag", "format": "not_an_object"}', "Format must be an object"),
    (
        '{"type": "structural_tag", "format": {"type": 123, "value": "hello"}}',
        "Format's type must be a string",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "unknown_format"}}',
        "Format type not recognized: unknown_format",
    ),
    ('{"type": "structural_tag", "format": {"invalid_field": "value"}}', "Invalid format"),
    # ConstStringFormat Errors
    (
        '{"type": "structural_tag", "format": {"type": "const_string"}}',
        "ConstString format must have a value field with a string",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "const_string", "value": 123}}',
        "ConstString format must have a value field with a string",
    ),
    # JSONSchemaFormat Errors
    (
        '{"type": "structural_tag", "format": {"type": "json_schema"}}',
        "JSON schema format must have a json_schema field with a object or boolean value",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "json_schema", "json_schema": "invalid"}}',
        "JSON schema format must have a json_schema field with a object or boolean value",
    ),
    # SequenceFormat Errors
    (
        '{"type": "structural_tag", "format": {"type": "sequence"}}',
        "Sequence format must have an elements field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "sequence", "elements": "not_array"}}',
        "Sequence format must have an elements field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "sequence", "elements": []}}',
        "Sequence format must have at least one element",
    ),
    # OrFormat Errors
    (
        '{"type": "structural_tag", "format": {"type": "or"}}',
        "Or format must have an elements field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "or", "elements": "not_array"}}',
        "Or format must have an elements field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "or", "elements": []}}',
        "Or format must have at least one element",
    ),
    # TagFormat Errors
    (
        '{"type": "structural_tag", "format": {"type": "tag", "content": {"type": "const_string", "value": "hello"}, "end": "end"}}',
        "Tag format's begin field must be a string",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "tag", "begin": 123, "content": {"type": "const_string", "value": "hello"}, "end": "end"}}',
        "Tag format's begin field must be a string",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "tag", "begin": "start", "end": "end"}}',
        "Tag format must have a content field",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "tag", "begin": "start", "content": {"type": "const_string", "value": "hello"}}}',
        "Tag format must have an end field",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "tag", "begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": 123}}',
        "Tag format's end field must be a string or array of strings",
    ),
    # TriggeredTagsFormat Errors
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}]}}',
        "Triggered tags format must have a triggers field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": "not_array", "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}]}}',
        "Triggered tags format must have a triggers field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": [], "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}]}}',
        "Triggered tags format's triggers must be non-empty",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": [123], "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}]}}',
        "Triggered tags format's triggers must be non-empty strings",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": [""], "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}]}}',
        "Triggered tags format's triggers must be non-empty strings",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["trigger"]}}',
        "Triggered tags format must have a tags field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["trigger"], "tags": "not_array"}}',
        "Triggered tags format must have a tags field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["trigger"], "tags": []}}',
        "Triggered tags format's tags must be non-empty",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["trigger"], "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}], "at_least_one": "not_boolean"}}',
        "at_least_one must be a boolean",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["trigger"], "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}], "stop_after_first": "not_boolean"}}',
        "stop_after_first must be a boolean",
    ),
    # TagsWithSeparatorFormat Errors
    (
        '{"type": "structural_tag", "format": {"type": "tags_with_separator", "separator": "sep"}}',
        "Tags with separator format must have a tags field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "tags_with_separator", "tags": "not_array", "separator": "sep"}}',
        "Tags with separator format must have a tags field with an array",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "tags_with_separator", "tags": [], "separator": "sep"}}',
        "Tags with separator format's tags must be non-empty",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "tags_with_separator", "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}]}}',
        "Tags with separator format's separator field must be a string",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "tags_with_separator", "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}], "separator": 123}}',
        "Tags with separator format's separator field must be a string",
    ),
    # Note: empty separator is now valid, so no error test for it
    (
        '{"type": "structural_tag", "format": {"type": "tags_with_separator", "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}], "separator": "sep", "at_least_one": "not_boolean"}}',
        "at_least_one must be a boolean",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "tags_with_separator", "tags": [{"begin": "start", "content": {"type": "const_string", "value": "hello"}, "end": "end"}], "separator": "sep", "stop_after_first": "not_boolean"}}',
        "stop_after_first must be a boolean",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "json_schema", "json_schema": {"type": "string"}, "style": "not_string"}}',
        'style must be "json", "qwen_xml", "minimax_xml", "minimax_m3_xml", "deepseek_xml", "glm_xml", "cohere_xml", "kimi_k3_xml", "deepseek_v4_1_xml", "gemma", or "muse_xml"',
    ),
    (
        '{"type": "structural_tag", "format": {"type": "grammar", "grammar": "start: \\"a\\"", "syntax": "regex"}}',
        'Grammar format\'s syntax must be "ebnf" or "lark"',
    ),
    # RepeatFormat Errors - illegal min/max
    (
        '{"type": "structural_tag", "format": {"type": "repeat", "min": -1, "max": 5, "content": {"type": "const_string", "value": "x"}}}',
        "Repeat min must be >= 0",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "repeat", "min": 5, "max": 3, "content": {"type": "const_string", "value": "x"}}}',
        "Repeat min must be <= max",
    ),
    (
        '{"type": "structural_tag", "format": {"type": "repeat", "min": 0, "max": -2, "content": {"type": "const_string", "value": "x"}}}',
        "Repeat max must be -1 (unbounded) or >= 0",
    ),
]


@pytest.mark.parametrize("json_input, expected_error", json_format_error_test_data)
def test_structural_tag_json_format_errors(json_input: str, expected_error: str):
    """Test JSON format and parsing errors that occur during JSON parsing phase"""
    with pytest.raises(Exception) as exc_info:
        xgr.Grammar.from_structural_tag(json_input)
    assert expected_error in str(exc_info.value)


structural_tag_error_test_data = [
    # Analyzer Errors - Tag format with unlimited content but empty end
    {
        "type": "tag",
        "begin": "start",
        "content": {"type": "any_text"},  # Unlimited content
        "end": "",  # Empty end with unlimited content causes error
    },
    # Converter Errors - Tag matches multiple triggers
    {
        "type": "triggered_tags",
        "triggers": ["A", "AB"],  # Both will match tag beginning with "ABC"
        "tags": [
            {"begin": "ABC", "content": {"type": "const_string", "value": "hello"}, "end": "end"}
        ],
    },
    # Converter Errors - Tag matches no trigger
    {
        "type": "triggered_tags",
        "triggers": ["X", "Y"],  # Neither matches "ABC" begin
        "tags": [
            {"begin": "ABC", "content": {"type": "const_string", "value": "hello"}, "end": "end"}
        ],
    },
    # Original test cases - Detected end string of tags_with_separator is empty
    {
        "type": "tag",
        "begin": "<start>",
        "content": {
            "type": "tags_with_separator",
            "tags": [
                {
                    "begin": "<start2>",
                    "content": {"type": "const_string", "value": "[TEXT]"},
                    "end": "<end2>",
                }
            ],
            "separator": "<sep>",
        },
        "end": "",
    },
]


@pytest.mark.parametrize("stag_format", structural_tag_error_test_data)
def test_structural_tag_error(stag_format: Dict[str, Any]):
    """Test analyzer and converter errors that occur after successful parsing"""
    structural_tag = {"type": "structural_tag", "format": stag_format}
    with pytest.raises(Exception, match="Invalid structural tag error"):
        xgr.Grammar.from_structural_tag(structural_tag)


utf8_stag_format_and_instance_accepted = [
    ({"type": "const_string", "value": "你好"}, "你好", True),
    ({"type": "const_string", "value": "你好"}, "hello", False),
    ({"type": "any_text"}, "😊", True),
    (
        {
            "type": "sequence",
            "elements": [
                {"type": "const_string", "value": "开始"},
                {"type": "json_schema", "json_schema": {"type": "string"}},
                {"type": "const_string", "value": "结束"},
            ],
        },
        '开始"中间"结束',
        True,
    ),
    (
        {
            "type": "sequence",
            "elements": [
                {"type": "const_string", "value": "开始"},
                {"type": "json_schema", "json_schema": {"type": "string"}},
                {"type": "const_string", "value": "结束"},
            ],
        },
        "开始中间内容",
        False,
    ),
    (
        {"type": "tag", "begin": "标签开始", "content": {"type": "any_text"}, "end": "标签结束"},
        "标签开始一些内容标签结束",
        True,
    ),
    (
        {"type": "tag", "begin": "标签开始", "content": {"type": "any_text"}, "end": "标签结束"},
        "标签开始一些内容",
        False,
    ),
    (
        {
            "type": "or",
            "elements": [
                {"type": "const_string", "value": "选项一"},
                {"type": "const_string", "value": "选项二"},
            ],
        },
        "选项一",
        True,
    ),
    (
        {
            "type": "or",
            "elements": [
                {"type": "const_string", "value": "选项一"},
                {"type": "const_string", "value": "选项二"},
            ],
        },
        "选项三",
        False,
    ),
    (
        {
            "type": "tags_with_separator",
            "tags": [{"begin": "项开始", "content": {"type": "any_text"}, "end": "项结束"}],
            "separator": "分隔符",
        },
        "项开始内容1项结束分隔符项开始内容2项结束",
        True,
    ),
    (
        {
            "type": "tags_with_separator",
            "tags": [{"begin": "项开始", "content": {"type": "any_text"}, "end": "项结束"}],
            "separator": "分隔符",
        },
        "项开始内容1项结束项开始内容2项结束",
        False,
    ),
    (
        {
            "type": "json_schema",
            "json_schema": {
                "type": "object",
                "properties": {"字段": {"type": "string"}},
                "required": ["字段"],
                "additionalProperties": False,
            },
        },
        '{"字段": "值"}',
        True,
    ),
    (
        {
            "type": "qwen_xml_parameter",
            "json_schema": {
                "type": "object",
                "properties": {"参数": {"type": "string"}},
                "required": ["参数"],
                "additionalProperties": False,
            },
        },
        "<parameter=参数>值</parameter>",
        True,
    ),
]


@pytest.mark.parametrize(
    "stag_format, instance, is_accepted", utf8_stag_format_and_instance_accepted
)
def test_basic_structural_tag_utf8(stag_format: Dict[str, Any], instance: str, is_accepted: bool):
    """Test structural tag with UTF-8 characters"""
    check_stag_with_instance(stag_format, instance, is_accepted)


basic_structural_tags_instance_is_accepted = [
    # ConstStringFormat
    (xgr.structural_tag.ConstStringFormat(value="hello"), "hello", True),
    (xgr.structural_tag.ConstStringFormat(value="hello"), "hello world", False),
    # JSONSchemaFormat
    (xgr.structural_tag.JSONSchemaFormat(json_schema={"type": "object"}), '{"key": "value"}', True),
    (xgr.structural_tag.JSONSchemaFormat(json_schema={"type": "string"}), '"abc"', True),
    (xgr.structural_tag.JSONSchemaFormat(json_schema={"type": "integer"}), "123", True),
    (xgr.structural_tag.JSONSchemaFormat(json_schema={"type": "integer"}), "abc", False),
    # JSONSchemaFormat with style="qwen_xml"
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="qwen_xml",
        ),
        "<parameter=name>value</parameter>",
        True,
    ),
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="qwen_xml",
        ),
        "<parameter=name>value</param>",
        False,
    ),
    # JSONSchemaFormat with style="minimax_xml"
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="minimax_xml",
        ),
        '<parameter name="name">value</parameter>',
        True,
    ),
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="minimax_xml",
        ),
        '<parameter name="name">value</param>',
        False,
    ),
    # JSONSchemaFormat with style="deepseek_xml"
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="deepseek_xml",
        ),
        '<｜DSML｜parameter name="name" string="true">value</｜DSML｜parameter>',
        True,
    ),
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="deepseek_xml",
        ),
        '<｜DSML｜parameter name="name" string="true">value</param>',
        False,
    ),
    # JSONSchemaFormat with style="glm_xml"
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="glm_xml",
        ),
        "<arg_key>name</arg_key><arg_value>value</arg_value>",
        True,
    ),
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="glm_xml",
        ),
        "<arg_key>name</arg_key><arg_value>value</arg_key>",
        False,
    ),
    # JSONSchemaFormat with style="cohere_xml"
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="cohere_xml",
        ),
        '<cofl:value name="name" type="raw">value</cofl:value>',
        True,
    ),
    (
        xgr.structural_tag.JSONSchemaFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            style="cohere_xml",
        ),
        '<cofl:value name="name" type="raw">value</cofl:value_extra>',
        False,
    ),
    # AnyTextFormat
    (xgr.structural_tag.AnyTextFormat(), "", True),
    (xgr.structural_tag.AnyTextFormat(), "any text here", True),
    # SequenceFormat
    (
        xgr.structural_tag.SequenceFormat(
            elements=[
                xgr.structural_tag.ConstStringFormat(value="A"),
                xgr.structural_tag.ConstStringFormat(value="B"),
            ]
        ),
        "AB",
        True,
    ),
    (
        xgr.structural_tag.SequenceFormat(
            elements=[
                xgr.structural_tag.ConstStringFormat(value="A"),
                xgr.structural_tag.ConstStringFormat(value="B"),
            ]
        ),
        "A",
        False,
    ),
    # OrFormat
    (
        xgr.structural_tag.OrFormat(
            elements=[
                xgr.structural_tag.ConstStringFormat(value="A"),
                xgr.structural_tag.ConstStringFormat(value="B"),
            ]
        ),
        "A",
        True,
    ),
    (
        xgr.structural_tag.OrFormat(
            elements=[
                xgr.structural_tag.ConstStringFormat(value="A"),
                xgr.structural_tag.ConstStringFormat(value="B"),
            ]
        ),
        "B",
        True,
    ),
    (
        xgr.structural_tag.OrFormat(
            elements=[
                xgr.structural_tag.ConstStringFormat(value="A"),
                xgr.structural_tag.ConstStringFormat(value="B"),
            ]
        ),
        "C",
        False,
    ),
    # TagFormat
    (
        xgr.structural_tag.TagFormat(
            begin="<b>", content=xgr.structural_tag.AnyTextFormat(), end="</b>"
        ),
        "<b>text</b>",
        True,
    ),
    (
        xgr.structural_tag.TagFormat(
            begin="<b>", content=xgr.structural_tag.AnyTextFormat(), end="</b>"
        ),
        "<b>text</b",
        False,
    ),
    # TagsWithSeparatorFormat
    (
        xgr.structural_tag.TagsWithSeparatorFormat(
            tags=[
                xgr.structural_tag.TagFormat(
                    begin="<b>", content=xgr.structural_tag.AnyTextFormat(), end="</b>"
                )
            ],
            separator=",",
        ),
        '<b>"1"</b>,<b>"2"</b>',
        True,
    ),
    (
        xgr.structural_tag.TagsWithSeparatorFormat(
            tags=[
                xgr.structural_tag.TagFormat(
                    begin="<b>", content=xgr.structural_tag.AnyTextFormat(), end="</b>"
                )
            ],
            separator=",",
        ),
        '<b>"1"</b><b>"2"</b>',
        False,
    ),
    # QwenXMLParameterFormat
    (
        xgr.structural_tag.QwenXMLParameterFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}}
        ),
        "<parameter=name>value</parameter>",
        True,
    ),
    (
        xgr.structural_tag.QwenXMLParameterFormat(
            json_schema={"type": "object", "properties": {"name": {"type": "string"}}}
        ),
        "<parameter=name>value</param>",
        False,
    ),
]


@pytest.mark.parametrize(
    "stag_format, instance, is_accepted", basic_structural_tags_instance_is_accepted
)
def test_from_structural_tag_with_structural_tag_instance(
    stag_format: xgr.structural_tag.Format, instance: str, is_accepted: bool
):
    stag = xgr.StructuralTag(format=stag_format)
    check_stag_with_instance(stag, instance, is_accepted)


# ---------- Multiple End Tokens Tests ----------


multiple_end_tokens_tag_stag_grammar = [
    # Test tag with multiple end tokens (limited content)
    (
        {
            "type": "tag",
            "begin": "BEG",
            "content": {"type": "const_string", "value": "CONTENT"},
            "end": ["END1", "END2"],
        },
        r"""const_string ::= (("CONTENT"))
tag_end ::= (("END1") | ("END2"))
tag ::= (("BEG" const_string tag_end))
root ::= ((tag))
""",
    ),
    # Test tag with single end token in array (should work the same as string)
    (
        {
            "type": "tag",
            "begin": "<start>",
            "content": {"type": "const_string", "value": "X"},
            "end": ["</end>"],
        },
        r"""const_string ::= (("X"))
tag ::= (("<start>" const_string "</end>"))
root ::= ((tag))
""",
    ),
]


multiple_end_tokens_instance_is_accepted = [
    ("BEGCONTENTEND1", True),
    ("BEGCONTENTEND2", True),
    ("BEGCONTENTEND3", False),
    ("BEGCONTENTEND", False),
]


@pytest.mark.parametrize("stag_format, expected_grammar", multiple_end_tokens_tag_stag_grammar)
def test_multiple_end_tokens_tag_grammar(stag_format: Dict[str, Any], expected_grammar: str):
    check_stag_with_grammar(stag_format, expected_grammar)


@pytest.mark.parametrize("instance, is_accepted", multiple_end_tokens_instance_is_accepted)
def test_multiple_end_tokens_tag_instance(instance: str, is_accepted: bool):
    stag_format = {
        "type": "tag",
        "begin": "BEG",
        "content": {"type": "const_string", "value": "CONTENT"},
        "end": ["END1", "END2"],
    }
    check_stag_with_instance(stag_format, instance, is_accepted)


# Test multiple end tokens with any_text (unlimited content)
multiple_end_tokens_any_text_stag_grammar = [
    (
        {"type": "tag", "begin": "BEG", "content": {"type": "any_text"}, "end": ["END1", "END2"]},
        r"""any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("END1", "END2")
)
tag_end ::= (("END1") | ("END2"))
tag ::= (("BEG" any_text tag_end))
root ::= ((tag))
""",
    )
]


multiple_end_tokens_any_text_instance_is_accepted = [
    ("BEGHello!END1", True),
    ("BEGHello!END2", True),
    ("BEGEND1", True),
    ("BEGEND2", True),
    ("BEGsome text hereEND1", True),
    ("BEGsome text hereEND2", True),
    ("BEGHello!END3", False),
    ("BEGHello!END", False),
]


@pytest.mark.parametrize("stag_format, expected_grammar", multiple_end_tokens_any_text_stag_grammar)
def test_multiple_end_tokens_any_text_grammar(stag_format: Dict[str, Any], expected_grammar: str):
    check_stag_with_grammar(stag_format, expected_grammar)


@pytest.mark.parametrize("instance, is_accepted", multiple_end_tokens_any_text_instance_is_accepted)
def test_multiple_end_tokens_any_text_instance(instance: str, is_accepted: bool):
    stag_format = {
        "type": "tag",
        "begin": "BEG",
        "content": {"type": "any_text"},
        "end": ["END1", "END2"],
    }
    check_stag_with_instance(stag_format, instance, is_accepted)


# Test multiple end tokens with one empty string
multiple_end_tokens_with_empty_stag_grammar = [
    # Test tag with one actual end token and one empty string
    (
        {
            "type": "tag",
            "begin": "BEG",
            "content": {"type": "const_string", "value": "CONTENT"},
            "end": ["END1", ""],
        },
        r"""const_string ::= (("CONTENT"))
tag_end ::= ("" | ("END1"))
tag ::= (("BEG" const_string tag_end))
root ::= ((tag))
""",
    ),
    # Test with empty string first
    (
        {
            "type": "tag",
            "begin": "<start>",
            "content": {"type": "const_string", "value": "X"},
            "end": ["", "</end>"],
        },
        r"""const_string ::= (("X"))
tag_end ::= ("" | ("</end>"))
tag ::= (("<start>" const_string tag_end))
root ::= ((tag))
""",
    ),
]


multiple_end_tokens_with_empty_instance_is_accepted = [
    ("BEGCONTENTEND1", True),  # Ends with END1
    ("BEGCONTENT", True),  # Ends with empty string
    ("BEGCONTENTEND2", False),  # Wrong end token
    ("BEGCONTENTEND", False),  # Partial match of END1
]


@pytest.mark.parametrize(
    "stag_format, expected_grammar", multiple_end_tokens_with_empty_stag_grammar
)
def test_multiple_end_tokens_with_empty_grammar(stag_format: Dict[str, Any], expected_grammar: str):
    check_stag_with_grammar(stag_format, expected_grammar)


@pytest.mark.parametrize(
    "instance, is_accepted", multiple_end_tokens_with_empty_instance_is_accepted
)
def test_multiple_end_tokens_with_empty_instance(instance: str, is_accepted: bool):
    stag_format = {
        "type": "tag",
        "begin": "BEG",
        "content": {"type": "const_string", "value": "CONTENT"},
        "end": ["END1", ""],
    }
    check_stag_with_instance(stag_format, instance, is_accepted)


# Test multiple end tokens with Python API
def test_multiple_end_tokens_python_api():
    """Test that TagFormat accepts both str and List[str] for end field"""
    # Test with single string (backward compatible)
    tag1 = xgr.structural_tag.TagFormat(
        begin="<start>", content=xgr.structural_tag.ConstStringFormat(value="content"), end="</end>"
    )
    assert tag1.end == "</end>"

    # Test with list of strings
    tag2 = xgr.structural_tag.TagFormat(
        begin="<start>",
        content=xgr.structural_tag.ConstStringFormat(value="content"),
        end=["</end1>", "</end2>"],
    )
    assert tag2.end == ["</end1>", "</end2>"]

    # Test that both work in StructuralTag
    stag1 = xgr.StructuralTag(format=tag1)
    stag2 = xgr.StructuralTag(format=tag2)

    # Test that the grammars can be created
    grammar1 = xgr.Grammar.from_structural_tag(stag1)
    grammar2 = xgr.Grammar.from_structural_tag(stag2)

    assert grammar1 is not None
    assert grammar2 is not None


# Test error case: empty end array
def test_multiple_end_tokens_empty_array_error():
    """Test that empty end array raises an error"""
    stag_format = {
        "type": "structural_tag",
        "format": {
            "type": "tag",
            "begin": "BEG",
            "content": {"type": "const_string", "value": "X"},
            "end": [],
        },
    }
    with pytest.raises(Exception) as exc_info:
        xgr.Grammar.from_structural_tag(stag_format)
    assert "empty" in str(exc_info.value).lower()


# Test error case: unlimited content with all empty end strings
def test_multiple_end_tokens_unlimited_empty_error():
    """Test that unlimited content with all empty end strings raises an error"""
    stag_format = {
        "type": "structural_tag",
        "format": {"type": "tag", "begin": "BEG", "content": {"type": "any_text"}, "end": ["", ""]},
    }
    with pytest.raises(Exception) as exc_info:
        xgr.Grammar.from_structural_tag(stag_format)
    assert "non-empty" in str(exc_info.value).lower() or "empty" in str(exc_info.value).lower()


# ---------- Excludes Tests ----------


test_strings_is_accepted_any_text_excludes = [
    ("This is a test string.", True),
    ("This string contains <end> which is excluded.", False),
    ("Another string with </tag> inside.", False),
    ("A clean string without excluded substrings.", True),
    ("<end> at the beginning.", False),
    ("At the end </tag>.", False),
]


@pytest.mark.parametrize("instance, is_accepted", test_strings_is_accepted_any_text_excludes)
def test_excluded_strings_in_any_text(instance: str, is_accepted: bool):

    stag_format = {
        "type": "tag",
        "content": {"type": "any_text", "excludes": ["<end>", "</tag>"]},
        "begin": "",
        "end": ".",
    }

    expected_grammar = r"""any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("<end>", "</tag>", ".")
)
tag ::= (("" any_text "."))
root ::= ((tag))
"""

    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


test_strings_is_accepted_triggered_excludes = [
    ("A", False),
    ("A1", False),
    ("A1L1AB", True),
    ("A1L2A", False),
    ("L1A1L1A", False),
    ("L2A2L2A", False),
    ("A1L1AL1", False),
    ("A1L1AA2L2A", True),
]


@pytest.mark.parametrize("instance, is_accepted", test_strings_is_accepted_triggered_excludes)
def test_excluded_strings_in_triggered_format(instance: str, is_accepted: bool):

    stag_format = {
        "type": "triggered_tags",
        "triggers": ["A"],
        "tags": [
            {"begin": "A1", "content": {"type": "const_string", "value": "L1"}, "end": "A"},
            {"begin": "A2", "content": {"type": "const_string", "value": "L2"}, "end": "A"},
        ],
        "at_least_one": True,
        "stop_after_first": False,
        "excludes": ["L1", "L2"],
    }

    expected_grammar = r"""const_string ::= (("L1"))
const_string_1 ::= (("L2"))
triggered_tags_group ::= (("1" const_string "A") | ("2" const_string_1 "A"))
triggered_tags_first ::= (("A1" const_string "A") | ("A2" const_string_1 "A"))
triggered_tags_sub ::= TagDispatch(
  ("A", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=("L1", "L2")
)
triggered_tags ::= ((triggered_tags_first triggered_tags_sub))
root ::= ((triggered_tags))
"""

    check_stag_with_grammar(stag_format, expected_grammar)
    check_stag_with_instance(stag_format, instance, is_accepted)


test_strings_is_accepted_single_excludes = [
    ("XYZ", True),
    ("Hello World", True),
    ("ABC", False),
    ("123ABC456", False),
    ("A quick brown fox", True),
    ("", True),
]


@pytest.mark.parametrize("instance, is_accepted", test_strings_is_accepted_single_excludes)
def test_excluded_strings_in_single_any_text(instance: str, is_accepted: bool):

    format = {"type": "any_text", "excludes": ["ABC"]}

    expected_grammar = r"""any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("ABC")
)
root ::= ((any_text))
"""

    check_stag_with_grammar(format, expected_grammar)
    check_stag_with_instance(format, instance, is_accepted)


test_strings_is_accepted_excluded_any_text_within_sequence = [
    ("HelloABC", True),
    ("WorldABC", True),
    ("NoExclusionHere", False),
    ("JustSomeText", False),
    ("ABC", True),
    ("SomeTextBeforeABC", True),
]


@pytest.mark.parametrize(
    "instance, is_accepted", test_strings_is_accepted_excluded_any_text_within_sequence
)
def test_excluded_any_text_within_sequence(instance: str, is_accepted: bool):

    format = {
        "type": "sequence",
        "elements": [
            {"type": "any_text", "excludes": ["ABC"]},
            {"type": "const_string", "value": "ABC"},
        ],
    }

    expected_grammar = r"""any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("ABC")
)
const_string ::= (("ABC"))
sequence ::= ((any_text const_string))
root ::= ((sequence))
"""

    check_stag_with_grammar(format, expected_grammar)
    check_stag_with_instance(format, instance, is_accepted)


test_strings_is_accepted_excluded_triggered_tags_without_end = [
    ("1ABC", False),
    ("11ABC", True),
    ("1HelloWorld", False),
    ("1ABC123", False),
    ("2ABC", True),
]


@pytest.mark.parametrize(
    "instance, is_accepted", test_strings_is_accepted_excluded_triggered_tags_without_end
)
def test_excludes_triggered_tags_without_end(instance: str, is_accepted: bool):

    stag = {
        "type": "sequence",
        "elements": [
            {
                "type": "triggered_tags",
                "triggers": ["1"],
                "tags": [{"begin": "1", "content": {"type": "any_text"}, "end": ["1"]}],
                "excludes": ["ABC"],
            },
            {"type": "const_string", "value": "ABC"},
        ],
    }

    expected_grammar = r"""any_text ::= TagDispatch(
  loop_after_dispatch=false,
  excludes=("1")
)
triggered_tags_group ::= (("" any_text "1"))
triggered_tags ::= TagDispatch(
  ("1", triggered_tags_group),
  loop_after_dispatch=true,
  excludes=("ABC")
)
const_string ::= (("ABC"))
sequence ::= ((triggered_tags const_string))
root ::= ((sequence))
"""

    check_stag_with_grammar(stag, expected_grammar)
    check_stag_with_instance(stag, instance, is_accepted)


# ==================== XML const/enum/anyOf string value tests ====================


def _make_xml_property_format(prop_schema, style="qwen_xml"):
    return {
        "type": "json_schema",
        "json_schema": {"type": "object", "properties": {"v": prop_schema}, "required": ["v"]},
        "style": style,
    }


xml_const_enum_instances = [
    # String const: unquoted
    (_make_xml_property_format({"const": "hello"}), "<parameter=v>hello</parameter>", True),
    (_make_xml_property_format({"const": "hello"}), '<parameter=v>"hello"</parameter>', False),
    # Integer const: unchanged
    (_make_xml_property_format({"const": 42}), "<parameter=v>42</parameter>", True),
    (_make_xml_property_format({"const": 42}), "<parameter=v>43</parameter>", False),
    # Boolean const
    (_make_xml_property_format({"const": True}), "<parameter=v>true</parameter>", True),
    # Null const
    (_make_xml_property_format({"const": None}), "<parameter=v>null</parameter>", True),
    (_make_xml_property_format({"const": '"\\'}), '<parameter=v>"\\</parameter>', True),
    # String enum: unquoted
    (_make_xml_property_format({"enum": ["red", "green"]}), "<parameter=v>red</parameter>", True),
    (
        _make_xml_property_format({"enum": ["red", "green"]}),
        '<parameter=v>"red"</parameter>',
        False,
    ),
    (_make_xml_property_format({"enum": ["red", "green"]}), "<parameter=v>blue</parameter>", False),
    # Mixed enum: string unquoted, integer raw
    (
        _make_xml_property_format({"enum": ["hello", 42, '"\\']}),
        "<parameter=v>hello</parameter>",
        True,
    ),
    (
        _make_xml_property_format({"enum": ["hello", 42, '"\\']}),
        "<parameter=v>42</parameter>",
        True,
    ),
    (
        _make_xml_property_format({"enum": ["hello", 42, '"\\']}),
        '<parameter=v>"\\</parameter>',
        True,
    ),
    # anyOf with string const branches
    (
        _make_xml_property_format({"anyOf": [{"const": "a"}, {"const": "b"}]}),
        "<parameter=v>a</parameter>",
        True,
    ),
    (
        _make_xml_property_format({"anyOf": [{"const": "a"}, {"const": "b"}]}),
        "<parameter=v>c</parameter>",
        False,
    ),
    # anyOf with string + integer branches
    (
        _make_xml_property_format({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
        "<parameter=v>hello world</parameter>",
        True,
    ),
    (
        _make_xml_property_format({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
        "<parameter=v>123</parameter>",
        True,
    ),
]


@pytest.mark.parametrize("stag_format, instance, is_accepted", xml_const_enum_instances)
def test_xml_const_enum_values(stag_format: Dict[str, Any], instance: str, is_accepted: bool):
    check_stag_with_instance(stag_format, instance, is_accepted)


# ==================== Token-level Format Tests ====================


# ---------- TokenFormat Tests ----------


def test_token_format_basic():
    check_stag_with_grammar(
        {"type": "token", "token": 42},
        r"""token ::= ((Token(42)))
root ::= ((token))
""",
    )


def test_token_format_in_tag_begin_end():
    check_stag_with_grammar(
        {
            "type": "tag",
            "begin": {"type": "token", "token": 10},
            "content": {"type": "const_string", "value": "X"},
            "end": {"type": "token", "token": 20},
        },
        r"""const_string ::= (("X"))
tag ::= ((Token(10) const_string Token(20)))
root ::= ((tag))
""",
    )


def test_token_format_in_tag_begin_string_end():
    check_stag_with_grammar(
        {
            "type": "tag",
            "begin": {"type": "token", "token": 10},
            "content": {"type": "const_string", "value": "Y"},
            "end": "</end>",
        },
        r"""const_string ::= (("Y"))
tag ::= ((Token(10) const_string "</end>"))
root ::= ((tag))
""",
    )


# ---------- ExcludeTokenFormat Tests ----------


def test_exclude_token_format_no_excludes():
    check_stag_with_grammar(
        {"type": "exclude_token"},
        r"""exclude_token ::= ((ExcludeToken()))
root ::= ((exclude_token))
""",
    )


def test_exclude_token_format_with_excludes():
    check_stag_with_grammar(
        {"type": "exclude_token", "exclude_tokens": [5, 10]},
        r"""exclude_token ::= ((ExcludeToken(5, 10)))
root ::= ((exclude_token))
""",
    )


def test_exclude_token_detects_end_from_parent_tag():
    """ExcludeTokenFormat inside a tag with token end should auto-detect end token IDs."""
    check_stag_with_grammar(
        {
            "type": "tag",
            "begin": {"type": "token", "token": 1},
            "content": {"type": "exclude_token", "exclude_tokens": [5]},
            "end": {"type": "token", "token": 99},
        },
        r"""exclude_token ::= ((ExcludeToken(5, 99)))
tag ::= ((Token(1) exclude_token Token(99)))
root ::= ((tag))
""",
    )


# ---------- AnyTokensFormat Tests ----------


def test_any_tokens_format_no_excludes():
    check_stag_with_grammar(
        {"type": "any_tokens"},
        r"""any_tokens_inner ::= ((ExcludeToken()))
any_tokens ::= ("" | (any_tokens_inner any_tokens))
root ::= ((any_tokens))
""",
    )


def test_any_tokens_format_with_excludes():
    check_stag_with_grammar(
        {"type": "any_tokens", "exclude_tokens": [5, 10]},
        r"""any_tokens_inner ::= ((ExcludeToken(5, 10)))
any_tokens ::= ("" | (any_tokens_inner any_tokens))
root ::= ((any_tokens))
""",
    )


def test_any_tokens_format_max_tokens():
    check_stag_with_grammar(
        {"type": "any_tokens", "exclude_tokens": [5, 10], "max_tokens": 3},
        r"""any_tokens_inner ::= ((ExcludeToken(5, 10)))
any_tokens[max_tokens=3] ::= ("" | (any_tokens_inner any_tokens))
root ::= ((any_tokens))
""",
    )


def test_any_tokens_format_zero_token_budget_is_empty():
    check_stag_with_grammar(
        {"type": "any_tokens", "exclude_tokens": [5], "max_tokens": 0},
        r"""any_tokens_inner ::= ((ExcludeToken(5)))
any_tokens[max_tokens=0] ::= ("")
root ::= ((any_tokens))
""",
    )


def test_any_tokens_detects_end_from_parent_tag():
    """AnyTokensFormat inside a tag with token end should auto-detect end token IDs."""
    check_stag_with_grammar(
        {
            "type": "tag",
            "begin": {"type": "token", "token": 1},
            "content": {"type": "any_tokens", "exclude_tokens": [5]},
            "end": {"type": "token", "token": 99},
        },
        r"""any_tokens_inner ::= ((ExcludeToken(5, 99)))
any_tokens ::= ("" | (any_tokens_inner any_tokens))
tag ::= ((Token(1) any_tokens Token(99)))
root ::= ((tag))
""",
    )


# ---------- TokenTriggeredTagsFormat Tests ----------


def test_token_triggered_tags_stop_after_first():
    check_stag_with_grammar(
        {
            "type": "token_triggered_tags",
            "trigger_tokens": [10, 20],
            "tags": [
                {
                    "type": "tag",
                    "begin": {"type": "token", "token": 10},
                    "content": {"type": "const_string", "value": "A"},
                    "end": {"type": "token", "token": 99},
                },
                {
                    "type": "tag",
                    "begin": {"type": "token", "token": 20},
                    "content": {"type": "const_string", "value": "B"},
                    "end": {"type": "token", "token": 99},
                },
            ],
            "stop_after_first": True,
        },
        r"""const_string ::= (("A"))
const_string_1 ::= (("B"))
token_triggered_tags_group ::= ((const_string Token(99)))
token_triggered_tags_group_1 ::= ((const_string_1 Token(99)))
token_triggered_tags ::= ((token_triggered_tags_1))
root ::= ((token_triggered_tags))
token_triggered_tags_1 ::= TokenTagDispatch(
  (10, token_triggered_tags_group),
  (20, token_triggered_tags_group_1),
  loop_after_dispatch=false,
  excludes=()
)
""",
    )


def test_token_triggered_tags_at_least_one_stop_after_first():
    check_stag_with_grammar(
        {
            "type": "token_triggered_tags",
            "trigger_tokens": [10],
            "tags": [
                {
                    "type": "tag",
                    "begin": {"type": "token", "token": 10},
                    "content": {"type": "const_string", "value": "A"},
                    "end": {"type": "token", "token": 99},
                }
            ],
            "at_least_one": True,
            "stop_after_first": True,
        },
        r"""const_string ::= (("A"))
token_triggered_tags ::= ((Token(10) const_string Token(99)))
root ::= ((token_triggered_tags))
""",
    )


def test_token_triggered_tags_with_excludes():
    check_stag_with_grammar(
        {
            "type": "token_triggered_tags",
            "trigger_tokens": [10],
            "tags": [
                {
                    "type": "tag",
                    "begin": {"type": "token", "token": 10},
                    "content": {"type": "const_string", "value": "C"},
                    "end": {"type": "token", "token": 99},
                }
            ],
            "exclude_tokens": [50],
            "stop_after_first": True,
        },
        r"""const_string ::= (("C"))
token_triggered_tags_group ::= ((const_string Token(99)))
token_triggered_tags ::= ((token_triggered_tags_1))
root ::= ((token_triggered_tags))
token_triggered_tags_1 ::= TokenTagDispatch(
  (10, token_triggered_tags_group),
  loop_after_dispatch=false,
  excludes=(50)
)
""",
    )


def test_token_triggered_tags_looping():
    check_stag_with_grammar(
        {
            "type": "token_triggered_tags",
            "trigger_tokens": [10],
            "tags": [
                {
                    "type": "tag",
                    "begin": {"type": "token", "token": 10},
                    "content": {"type": "const_string", "value": "D"},
                    "end": {"type": "token", "token": 99},
                }
            ],
        },
        r"""const_string ::= (("D"))
token_triggered_tags_group ::= ((const_string Token(99)))
token_triggered_tags ::= ((token_triggered_tags_1))
root ::= ((token_triggered_tags))
token_triggered_tags_1 ::= TokenTagDispatch(
  (10, token_triggered_tags_group),
  loop_after_dispatch=true,
  excludes=()
)
""",
    )


def test_token_triggered_tags_detects_end_from_parent():
    """TokenTriggeredTagsFormat inside a tag should auto-detect end token IDs."""
    check_stag_with_grammar(
        {
            "type": "tag",
            "begin": {"type": "token", "token": 1},
            "content": {
                "type": "token_triggered_tags",
                "trigger_tokens": [10],
                "tags": [
                    {
                        "type": "tag",
                        "begin": {"type": "token", "token": 10},
                        "content": {"type": "const_string", "value": "E"},
                        "end": {"type": "token", "token": 99},
                    }
                ],
                "stop_after_first": True,
            },
            "end": {"type": "token", "token": 88},
        },
        r"""const_string ::= (("E"))
token_triggered_tags_group ::= ((const_string Token(99)))
token_triggered_tags ::= ((token_triggered_tags_1))
tag ::= ((Token(1) token_triggered_tags Token(88)))
root ::= ((tag))
token_triggered_tags_1 ::= TokenTagDispatch(
  (10, token_triggered_tags_group),
  loop_after_dispatch=false,
  excludes=(88)
)
""",
    )


# ---------- Token Format Parsing Error Tests ----------


def test_token_format_missing_token_field():
    stag = {"type": "structural_tag", "format": {"type": "token"}}
    with pytest.raises(Exception, match="Invalid structural tag error"):
        xgr.Grammar.from_structural_tag(stag)


def test_exclude_token_format_invalid_exclude_tokens_type():
    stag = {"type": "structural_tag", "format": {"type": "exclude_token", "exclude_tokens": "bad"}}
    with pytest.raises(Exception, match="Invalid structural tag error"):
        xgr.Grammar.from_structural_tag(stag)


def test_any_tokens_format_invalid_exclude_type():
    stag = {"type": "structural_tag", "format": {"type": "any_tokens", "exclude_tokens": "bad"}}
    with pytest.raises(Exception, match="Invalid structural tag error"):
        xgr.Grammar.from_structural_tag(stag)


@pytest.mark.parametrize("format_type", ["any_text", "any_tokens"])
@pytest.mark.parametrize("bad_value", [-1, 1.5, "invalid", 2**31])
def test_length_budget_invalid(format_type: str, bad_value: Any):
    field = "max_tokens"
    stag = {"type": "structural_tag", "format": {"type": format_type, field: bad_value}}
    with pytest.raises(Exception, match="non-negative 32-bit integer"):
        xgr.Grammar.from_structural_tag(stag)


@pytest.mark.parametrize("bad_value", [-1, 1.5, "invalid", 2**31])
def test_any_text_max_chars_invalid(bad_value: Any):
    stag = {"type": "structural_tag", "format": {"type": "any_text", "max_chars": bad_value}}
    with pytest.raises(Exception, match="non-negative 32-bit integer"):
        xgr.Grammar.from_structural_tag(stag)


def test_length_budget_pydantic_roundtrip():
    from xgrammar.structural_tag import AnyTextFormat, AnyTokensFormat

    any_text = AnyTextFormat(excludes=["END"], max_tokens=3, max_chars=7)
    any_text_roundtrip = AnyTextFormat.model_validate_json(any_text.model_dump_json())
    assert any_text_roundtrip == any_text
    assert AnyTextFormat().max_tokens is None
    assert AnyTextFormat().max_chars is None
    assert "any_text[max_tokens=3, max_chars=7]" in str(
        xgr.Grammar.from_structural_tag(StructuralTag(format=any_text))
    )

    any_tokens = AnyTokensFormat(exclude_tokens=[5, "END"], max_tokens=3)
    any_tokens_roundtrip = AnyTokensFormat.model_validate_json(any_tokens.model_dump_json())
    assert any_tokens_roundtrip == any_tokens
    assert AnyTokensFormat().max_tokens is None
    assert "any_tokens[max_tokens=3]" in str(
        xgr.Grammar.from_structural_tag(
            StructuralTag(format=AnyTokensFormat(exclude_tokens=[5], max_tokens=3))
        )
    )
    assert "any_tokens[max_tokens=" not in str(
        xgr.Grammar.from_structural_tag(StructuralTag(format=AnyTokensFormat(exclude_tokens=[5])))
    )

    with pytest.raises(Exception):
        AnyTextFormat(max_tokens=-1)
    with pytest.raises(Exception):
        AnyTextFormat(max_chars=-1)
    with pytest.raises(Exception):
        AnyTokensFormat(max_tokens=-1)
    with pytest.raises(Exception):
        AnyTextFormat(max_tokens=2**31)
    with pytest.raises(Exception):
        AnyTextFormat(max_chars=2**31)
    with pytest.raises(Exception):
        AnyTokensFormat(max_tokens=2**31)


def test_token_triggered_tags_missing_triggers():
    stag = {"type": "structural_tag", "format": {"type": "token_triggered_tags", "tags": []}}
    with pytest.raises(Exception, match="Invalid structural tag error"):
        xgr.Grammar.from_structural_tag(stag)


def test_token_triggered_tags_missing_tags():
    stag = {
        "type": "structural_tag",
        "format": {"type": "token_triggered_tags", "trigger_tokens": [1]},
    }
    with pytest.raises(Exception, match="Invalid structural tag error"):
        xgr.Grammar.from_structural_tag(stag)


def test_token_string_requires_tokenizer():
    """String tokens without tokenizer should error."""
    stag = {"type": "structural_tag", "format": {"type": "token", "token": "<|special|>"}}
    with pytest.raises(Exception, match="Invalid structural tag error"):
        xgr.Grammar.from_structural_tag(stag)


def test_triggered_tags_rejects_token_begin():
    stag = {
        "type": "structural_tag",
        "format": {
            "type": "triggered_tags",
            "triggers": ["<func>"],
            "tags": [
                {
                    "type": "tag",
                    "begin": {"type": "token", "token": 10},
                    "content": {"type": "const_string", "value": "X"},
                    "end": "</func>",
                }
            ],
        },
    }
    with pytest.raises(Exception, match="string begin"):
        xgr.Grammar.from_structural_tag(stag)


def test_token_triggered_tags_rejects_string_begin():
    stag = {
        "type": "structural_tag",
        "format": {
            "type": "token_triggered_tags",
            "trigger_tokens": [10],
            "tags": [
                {
                    "type": "tag",
                    "begin": "<func>",
                    "content": {"type": "const_string", "value": "X"},
                    "end": {"type": "token", "token": 99},
                }
            ],
        },
    }
    with pytest.raises(Exception, match="token format begin"):
        xgr.Grammar.from_structural_tag(stag)


# ---------- DispatchFormat ----------


tag_dispatch_format_stag = {
    "type": "dispatch",
    "rules": [
        ["tag1", {"type": "const_string", "value": "abcd"}],
        ["tag2", {"type": "const_string", "value": "efg"}],
    ],
    "loop": True,
}

tag_dispatch_format_expected_grammar = ""

tag_dispatch_format_instance_accepted = [
    ("tag1abcd", True),
    ("tag1abcdtag2efg", True),
    ("tag1abcdqqqqtag2efg", True),
]
tag_dispatch_format_instance_rejected = [
    ("tag1abc", False),
    ("tag1abce", False),
    ("ttag1abd", False),
]


@pytest.mark.parametrize(
    "instance, is_accepted",
    tag_dispatch_format_instance_accepted + tag_dispatch_format_instance_rejected,
)
def test_tag_dispatch_format_simple(instance: str, is_accepted: bool):
    """DispatchFormat: positive/negative instances (cf. test_grammar_matcher_macro.test_simple)."""
    if tag_dispatch_format_expected_grammar:
        check_stag_with_grammar(tag_dispatch_format_stag, tag_dispatch_format_expected_grammar)
    check_stag_with_instance(tag_dispatch_format_stag, instance, is_accepted)


tag_dispatch_format_no_loop_stag = {
    "type": "dispatch",
    "rules": [
        ["tag1", {"type": "const_string", "value": "abcd"}],
        ["tag2", {"type": "const_string", "value": "efg"}],
    ],
    "loop": False,
}

tag_dispatch_format_no_loop_expected_grammar = r"""const_string ::= (("abcd"))
const_string_1 ::= (("efg"))
tag_dispatch ::= TagDispatch(
  ("tag1", const_string),
  ("tag2", const_string_1),
  loop_after_dispatch=false,
  excludes=()
)
root ::= ((tag_dispatch))
"""

tag_dispatch_format_no_loop_instance_accepted = [("tag1abcd", True), ("tag2efg", True)]
tag_dispatch_format_no_loop_instance_rejected = [
    ("tag1abcdtag2efg", False),
    ("tag2efgtag1abcd", False),
]


@pytest.mark.parametrize(
    "instance, is_accepted",
    tag_dispatch_format_no_loop_instance_accepted + tag_dispatch_format_no_loop_instance_rejected,
)
def test_tag_dispatch_format_no_loop(instance: str, is_accepted: bool):
    """DispatchFormat with loop=false (cf. test_grammar_matcher_macro.test_no_loop_after_dispatch)."""
    check_stag_with_grammar(
        tag_dispatch_format_no_loop_stag, tag_dispatch_format_no_loop_expected_grammar
    )
    check_stag_with_instance(tag_dispatch_format_no_loop_stag, instance, is_accepted)


tag_dispatch_format_with_excludes_stag = {
    "type": "dispatch",
    "rules": [
        ["tag1", {"type": "const_string", "value": "abcd"}],
        ["tag2", {"type": "const_string", "value": "efg"}],
    ],
    "loop": True,
    "excludes": ["tag3", "ll"],
}

tag_dispatch_format_with_excludes_expected_grammar = r"""const_string ::= (("abcd"))
const_string_1 ::= (("efg"))
tag_dispatch ::= TagDispatch(
  ("tag1", const_string),
  ("tag2", const_string_1),
  loop_after_dispatch=true,
  excludes=("tag3", "ll")
)
root ::= ((tag_dispatch))
"""

tag_dispatch_format_with_excludes_instance_accepted = [
    ("tag1abcd123", True),
    ("tag1abcdqqqtag2efg12W3", True),
]


tag_dispatch_format_with_excludes_instance_rejected = [
    ("tag1abcdll", False),
    ("tag1abcdlltag3", False),
]


@pytest.mark.parametrize(
    "instance, is_accepted",
    tag_dispatch_format_with_excludes_instance_accepted
    + tag_dispatch_format_with_excludes_instance_rejected,
)
def test_tag_dispatch_format_with_excludes(instance: str, is_accepted: bool):
    """DispatchFormat with excludes (cf. test_grammar_matcher_macro.test_stop_str)."""
    check_stag_with_grammar(
        tag_dispatch_format_with_excludes_stag, tag_dispatch_format_with_excludes_expected_grammar
    )
    check_stag_with_instance(tag_dispatch_format_with_excludes_stag, instance, is_accepted)


# ---------- TokenDispatchFormat ----------


def test_token_tag_dispatch_format_simple():
    """TokenDispatchFormat: two trigger tokens, each with const_string content."""
    stag_format = {
        "type": "token_dispatch",
        "rules": [
            [10, {"type": "const_string", "value": "A"}],
            [20, {"type": "const_string", "value": "B"}],
        ],
        "loop": False,
    }
    expected_grammar = r"""const_string ::= (("A"))
const_string_1 ::= (("B"))
token_tag_dispatch ::= ((token_tag_dispatch_1))
root ::= ((token_tag_dispatch))
token_tag_dispatch_1 ::= TokenTagDispatch(
  (10, const_string),
  (20, const_string_1),
  loop_after_dispatch=false,
  excludes=()
)
"""
    check_stag_with_grammar(stag_format, expected_grammar)


def test_token_tag_dispatch_format_with_excludes():
    """TokenDispatchFormat with exclude_tokens."""
    stag_format = {
        "type": "token_dispatch",
        "rules": [[10, {"type": "const_string", "value": "C"}]],
        "loop": False,
        "exclude_tokens": [50],
    }
    expected_grammar = r"""const_string ::= (("C"))
token_tag_dispatch ::= ((token_tag_dispatch_1))
root ::= ((token_tag_dispatch))
token_tag_dispatch_1 ::= TokenTagDispatch(
  (10, const_string),
  loop_after_dispatch=false,
  excludes=(50)
)
"""
    check_stag_with_grammar(stag_format, expected_grammar)


def test_token_tag_dispatch_format_looping():
    """TokenDispatchFormat with loop=true."""
    stag_format = {
        "type": "token_dispatch",
        "rules": [[10, {"type": "const_string", "value": "D"}]],
        "loop": True,
    }
    expected_grammar = r"""const_string ::= (("D"))
token_tag_dispatch ::= ((token_tag_dispatch_1))
root ::= ((token_tag_dispatch))
token_tag_dispatch_1 ::= TokenTagDispatch(
  (10, const_string),
  loop_after_dispatch=true,
  excludes=()
)
"""
    check_stag_with_grammar(stag_format, expected_grammar)


def test_token_format_rejects_float():
    stag = {"type": "structural_tag", "format": {"type": "token", "token": 3.5}}
    with pytest.raises(Exception, match="must be an integer"):
        xgr.Grammar.from_structural_tag(stag)


def test_token_tag_dispatch_need_tokenizer_info():
    stag = {
        "type": "structural_tag",
        "format": {
            "type": "token_dispatch",
            "rules": [["<|tag|>", {"type": "const_string", "value": "abcd"}]],
        },
    }
    with pytest.raises(Exception, match="Invalid structural tag error"):
        xgr.Grammar.from_structural_tag(stag)


# ---------- JSONSchemaFormat with any_order ----------

any_order_schema = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "boolean"}},
    "required": ["a", "b"],
    "additionalProperties": False,
}

# The full acceptance matrix is covered at the converter level (test_any_order_acceptance); here we
# just confirm any_order is parsed from the structural tag and threaded through to the grammar.
any_order_json_instance_is_accepted = [
    ('{"c": true, "a": 1, "b": "x"}', True),  # reordered/interleaved -> any_order is applied
    ('{"a": 1, "b": "x", "c": true, "c": false}', True),  # other entries are not count-limited
    ('{"a": 1}', False),  # fewer entries than #required
    ('{"a": 1, "b": "x", "d": 5}', False),  # additionalProperties false
]


@pytest.mark.parametrize("instance, is_accepted", any_order_json_instance_is_accepted)
def test_json_schema_format_any_order(instance: str, is_accepted: bool):
    stag_format = {"type": "json_schema", "json_schema": any_order_schema, "any_order": True}
    check_stag_with_instance(stag_format, instance, is_accepted)


def test_json_schema_format_any_order_default_is_ordered():
    # Without any_order (the default), the JSON schema keeps the fixed declared order.
    stag_format = {"type": "json_schema", "json_schema": any_order_schema}
    check_stag_with_instance(stag_format, '{"a": 1, "b": "x"}', True)
    check_stag_with_instance(stag_format, '{"b": "x", "a": 1}', False)


any_order_additional_schema = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
    "required": ["a"],
    "additionalProperties": True,
}

any_order_additional_instance_is_accepted = [
    ('{"a": 1}', True),
    ('{"a": 1, "b": "x"}', True),
    ('{"a": 1, "z": 5, "y": "q", "w": true}', True),  # additional keys, unbounded, any order
    ('{"z": 5, "a": 1}', True),  # additional before required (interleaved freely)
    ("{}", False),  # 0 entries < n = max(minProperties, #required) = 1
]


@pytest.mark.parametrize("instance, is_accepted", any_order_additional_instance_is_accepted)
def test_json_schema_format_any_order_additional_properties(instance: str, is_accepted: bool):
    stag_format = {
        "type": "json_schema",
        "json_schema": any_order_additional_schema,
        "any_order": True,
    }
    check_stag_with_instance(stag_format, instance, is_accepted)


any_order_xml_schema = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "boolean"}},
    "required": ["a", "b"],
    "additionalProperties": False,
}

any_order_xml_instance_is_accepted = [
    ("<parameter=a>1</parameter><parameter=b>hello</parameter>", True),  # declared order
    ("<parameter=b>hello</parameter><parameter=a>1</parameter>", True),  # reordered required
    # optional field after the required group, exercised through the XML tail
    ("<parameter=a>1</parameter><parameter=b>hello</parameter><parameter=c>true</parameter>", True),
    ("<parameter=a>1</parameter>", False),  # 1 entry < n = #required = 2
    # rejected because <parameter=d> is not a declared key (additionalProperties: false), via XML
    (
        "<parameter=a>1</parameter><parameter=b>hello</parameter>"
        "<parameter=c>true</parameter><parameter=d>false</parameter>",
        False,
    ),
]


@pytest.mark.parametrize("instance, is_accepted", any_order_xml_instance_is_accepted)
def test_json_schema_format_any_order_qwen_xml(instance: str, is_accepted: bool):
    stag_format = {
        "type": "json_schema",
        "json_schema": any_order_xml_schema,
        "style": "qwen_xml",
        "any_order": True,
    }
    check_stag_with_instance(stag_format, instance, is_accepted)


def test_json_schema_format_any_order_via_pydantic():
    # any_order also works when constructing the structural tag through the pydantic models, and
    # round-trips through serialization (JSONSchemaFormat.ToJSON / ParseJSONSchemaFormat).
    from xgrammar.structural_tag import JSONSchemaFormat

    st_any = StructuralTag(format=JSONSchemaFormat(json_schema=any_order_schema, any_order=True))
    check_stag_with_instance(st_any, '{"b": "x", "a": 1}', True)

    st_ordered = StructuralTag(
        format=JSONSchemaFormat(json_schema=any_order_schema, any_order=False)
    )
    check_stag_with_instance(st_ordered, '{"b": "x", "a": 1}', False)


# ---------- Per-tag whitespace control (JSONSchemaFormat.max_whitespace_cnt) ----------

_WS_SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def _ws_stag(*, max_whitespace_cnt: Optional[int] = None) -> StructuralTag:
    return StructuralTag(
        format=TagFormat(
            begin="<call>",
            content=JSONSchemaFormat(
                json_schema=_WS_SCHEMA, style="json", max_whitespace_cnt=max_whitespace_cnt
            ),
            end="</call>",
        )
    )


def _ws_instance(num_spaces: int) -> str:
    return '<call>{"a":' + " " * num_spaces + "1}</call>"


def test_structural_tag_max_whitespace_cnt():
    g_unbounded = xgr.Grammar.from_structural_tag(_ws_stag())
    g_bounded = xgr.Grammar.from_structural_tag(_ws_stag(max_whitespace_cnt=2))
    # Within the bound: accepted by both.
    for n in (1, 2):
        assert _is_grammar_accept_string(g_unbounded, _ws_instance(n))
        assert _is_grammar_accept_string(g_bounded, _ws_instance(n))
    # Beyond the bound: accepted only without the limit.
    assert _is_grammar_accept_string(g_unbounded, _ws_instance(5))
    assert not _is_grammar_accept_string(g_bounded, _ws_instance(5))


def test_structural_tag_per_tag_whitespace_independent():
    # Two JSONSchemaFormat nodes can carry different whitespace controls: <a> bounded, <b> not.
    stag = StructuralTag(
        format=SequenceFormat(
            elements=[
                TagFormat(
                    begin="<a>",
                    content=JSONSchemaFormat(
                        json_schema=_WS_SCHEMA, style="json", max_whitespace_cnt=2
                    ),
                    end="</a>",
                ),
                TagFormat(
                    begin="<b>",
                    content=JSONSchemaFormat(json_schema=_WS_SCHEMA, style="json"),
                    end="</b>",
                ),
            ]
        )
    )
    g = xgr.Grammar.from_structural_tag(stag)
    a = lambda n: '<a>{"a":' + " " * n + "1}</a>"
    b = lambda n: '<b>{"a":' + " " * n + "1}</b>"
    assert _is_grammar_accept_string(g, a(2) + b(5))
    # The first tag rejects 5 consecutive whitespaces even though the second one allows them.
    assert not _is_grammar_accept_string(g, a(5) + b(5))


def test_structural_tag_max_whitespace_cnt_compile_cache():
    # The per-tag setting is part of the serialized tag JSON (the cache key), so no collision.
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo([]), cache_enabled=True)
    g_unbounded = compiler.compile_structural_tag(_ws_stag()).grammar
    g_bounded = compiler.compile_structural_tag(_ws_stag(max_whitespace_cnt=2)).grammar
    assert _is_grammar_accept_string(g_unbounded, _ws_instance(5))
    assert not _is_grammar_accept_string(g_bounded, _ws_instance(5))


def test_deeply_nested_formats_rejected():
    # Formats are walked by several recursive passes; the nesting depth must be bounded instead of
    # overflowing the stack. The JSON is built as a string so that Python's own recursion limit is
    # not the thing under test.
    def nested(depth: int) -> str:
        fmt = '{"type": "sequence", "elements": [' * depth
        fmt += '{"type": "const_string", "value": "a"}' + "]}" * depth
        return '{"type": "structural_tag", "format": ' + fmt + "}"

    xgr.Grammar.from_structural_tag(nested(50))
    with pytest.raises(Exception, match="nested deeper than"):
        xgr.Grammar.from_structural_tag(nested(300))


@pytest.mark.parametrize("cache_enabled", [False, True])
@pytest.mark.parametrize("prefix", ["", "<tool>", "<工具>"])
@pytest.mark.parametrize("names", [("é", "ê"), ("工", "巧"), ("😀", "😁")])
def test_tags_with_separator_unicode_prefix_roundtrip(cache_enabled, prefix, names):
    tags = [
        {"begin": prefix + name, "content": {"type": "const_string", "value": "x"}, "end": "!"}
        for name in names
    ]
    grammar = xgr.Grammar.from_structural_tag(
        {
            "type": "structural_tag",
            "format": {
                "type": "tags_with_separator",
                "tags": tags,
                "separator": "",
                "at_least_one": True,
                "stop_after_first": True,
            },
        }
    )
    # compile_grammar's cache also uses the EBNF printer/parser path on upstream main.
    restored = xgr.Grammar.from_ebnf(str(grammar))
    tokenizer = xgr.TokenizerInfo([bytes([i]) for i in range(256)], stop_token_ids=[])
    compiler = xgr.GrammarCompiler(tokenizer, max_threads=1, cache_enabled=cache_enabled)
    for candidate in [grammar, restored]:
        compiled = compiler.compile_grammar(candidate)
        for name in names:
            matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
            for byte in (prefix + name + "x!").encode():
                assert matcher.accept_token(byte)
            assert matcher.is_terminated()
        invalid = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
        assert not invalid.accept_string(prefix + "wrongx!")


@pytest.mark.parametrize(
    "style, template",
    [
        ("json", '{{"labels":{value}}}'),
        ("qwen_xml", "<parameter=labels>{value}</parameter>"),
        ("minimax_xml", '<parameter name="labels">{value}</parameter>'),
        ("glm_xml", "<arg_key>labels</arg_key><arg_value>{value}</arg_value>"),
        (
            "deepseek_xml",
            '<｜DSML｜parameter name="labels" string="false">{value}</｜DSML｜parameter>',
        ),
        (
            "deepseek_v4_1_xml",
            '<｜DSML｜ parameter name="labels" string="false">{value}</｜DSML｜ parameter>',
        ),
        (
            "kimi_k3_xml",
            '<|open|>argument key="labels" type="array"<|sep|>{value}<|close|>argument<|sep|>',
        ),
        ("muse_xml", '<atem:parameter name="labels">{value}</atem:parameter>'),
    ],
)
@pytest.mark.parametrize(
    "items", [None, {}, {"type": "integer"}, False], ids=["bare", "any", "integer", "empty"]
)
def test_json_schema_style_array_argument(style: str, template: str, items):
    array_schema = {"type": "array"}
    if items is not None:
        array_schema["items"] = items
    schema = {"type": "object", "properties": {"labels": array_schema}, "required": ["labels"]}
    grammar = xgr.Grammar.from_structural_tag(
        StructuralTag(format=JSONSchemaFormat(json_schema=schema, style=style))
    )
    for value, expected in [
        ("[]", True),
        ("[1,2]", items is not False),
        ('["a",1,true,null,{"key":[2]}]', items is None or items == {}),
    ]:
        assert _is_grammar_accept_string(grammar, template.format(value=value)) is expected
    for value in ['"a"', "{}", "[1,]"]:
        assert not _is_grammar_accept_string(grammar, template.format(value=value))


if __name__ == "__main__":
    pytest.main(sys.argv)
