"""Bind independently compiled XGrammar documents to the host's DLM stack."""

import json

from . import xgrammar_ext


def native_schema_rules(tools, profile, *, builder, wire="json", argument_count=0):
    documents = [
        (key, json.dumps(schema, ensure_ascii=True, separators=(",", ":"), allow_nan=False))
        for key, schema in tools
    ]
    return xgrammar_ext.compile_rules(
        documents, profile, builder, wire=wire, argument_count=argument_count
    )


def native_schema_rule(schema, profile, *, builder, wire="json"):
    return native_schema_rules(((0, schema),), profile, builder=builder, wire=wire)[0]
