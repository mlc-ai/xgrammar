"""Compile a call-array envelope with an independent reference root per argument schema."""

from ..._core.grammars.json.rtn_builder import _RTNBuilder
from .call_envelope import tool_branches


def build_calls_rtn(schema, profile):
    from xgrammar.dlm._schema_program import native_schema_rules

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
