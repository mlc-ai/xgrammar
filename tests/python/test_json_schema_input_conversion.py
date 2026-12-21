import json
import sys
from typing import Any, List

import pytest
from pydantic import BaseModel

import xgrammar as xgr
from xgrammar.testing import _is_grammar_accept_string, _json_schema_to_ebnf

_TEST_VOCAB: List[str] = [
    "true",
    "false",
    "null",
    "0",
    "1",
    "2",
    '"',
    "{",
    "}",
    "[",
    "]",
    ":",
    ",",
    " ",
    "a",
    "b",
    "name",
    "count",
]


@pytest.mark.parametrize(
    "instance, expected",
    [
        ("0", True),
        ("true", True),
        ("false", True),
        ("null", True),
        ('"a"', True),
        ("[1,true,null]", True),
        ('{"name":"a","count":1}', True),
        ("", False),
        ("{}{}", False),
        ("invalid", False),
    ],
)
def test_boolean_true_json_schema_grammar_and_compiler(instance: str, expected: bool) -> None:
    ebnf = _json_schema_to_ebnf(True)
    assert "root" in ebnf

    grammar = xgr.Grammar.from_json_schema(True)
    assert _is_grammar_accept_string(grammar, instance) is expected

    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(_TEST_VOCAB), max_threads=1)
    compiled = compiler.compile_json_schema(True)
    matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    matched = matcher.accept_string(instance) and matcher.is_terminated()
    assert matched is expected


def test_boolean_false_json_schema_rejected_by_converter() -> None:
    with pytest.raises(RuntimeError, match="Schema 'false' cannot accept any value"):
        xgr.Grammar.from_json_schema(False)

    with pytest.raises(RuntimeError, match="Schema 'false' cannot accept any value"):
        _json_schema_to_ebnf(False)

    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(_TEST_VOCAB), max_threads=1)
    with pytest.raises(RuntimeError, match="Schema 'false' cannot accept any value"):
        compiler.compile_json_schema(False)


def test_legacy_schema_json_method_not_double_encoded() -> None:
    base_meta: Any = type(BaseModel)

    class _LegacyMetaclass(base_meta):  # type: ignore[valid-type, misc]
        def __getattribute__(cls, name: str) -> Any:
            if name == "model_json_schema":
                raise AttributeError(name)
            return super().__getattribute__(name)

    class LegacyItem(BaseModel, metaclass=_LegacyMetaclass):
        @classmethod
        def schema_json(cls, **_kwargs: Any) -> str:
            return json.dumps(
                {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
                    "required": ["name", "count"],
                }
            )

    grammar = xgr.Grammar.from_json_schema(LegacyItem)
    assert _is_grammar_accept_string(grammar, '{"name":"ab","count":12}')
    assert not _is_grammar_accept_string(grammar, '{"name":12,"count":12}')


@pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason="pydantic.v1 compatibility shim is unavailable on Python 3.14+",
)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_pydantic_v1_basemodel_grammar_and_compiler() -> None:
    from pydantic.v1 import BaseModel as V1BaseModel

    class V1Item(V1BaseModel):
        name: str
        count: int

    ebnf = _json_schema_to_ebnf(V1Item)
    assert "root" in ebnf

    grammar = xgr.Grammar.from_json_schema(V1Item)
    assert _is_grammar_accept_string(grammar, '{"name":"ab","count":1}')
    assert not _is_grammar_accept_string(grammar, '{"name":"ab"}')

    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(_TEST_VOCAB), max_threads=1)
    compiled = compiler.compile_json_schema(V1Item)
    matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    assert matcher.accept_string('{"name":"a","count":1}') and matcher.is_terminated()


class _SampleModel(BaseModel):
    x: int = 1


@pytest.mark.parametrize(
    "invalid_schema", [0, 1, ["not", "a", "schema"], None, object, _SampleModel()]
)
def test_invalid_non_schema_inputs_raise_value_error(invalid_schema: Any) -> None:
    with pytest.raises(ValueError, match="The schema should be"):
        xgr.Grammar.from_json_schema(invalid_schema)
