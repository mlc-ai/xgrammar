"""Admission limits for JSON schemas sent to an any-order compiler."""


class AnyOrderFieldLimitError(ValueError):
    def __init__(self, path, field_count, limit):
        self.path, self.field_count, self.limit = path, field_count, limit
        super().__init__(
            f"any-order object at {path} declares {field_count} fields "
            f"(max_any_order_fields={limit})"
        )


def validate_any_order_limit(limit):
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("max_any_order_fields must be a nonnegative integer or None")


def check_any_order_fields(schema, limit):
    """Reject the first schema object whose declared or required names exceed limit."""
    validate_any_order_limit(limit)
    if limit is None:
        return
    if isinstance(schema, str):
        import json

        schema = json.loads(schema)
    if not isinstance(schema, (dict, bool)):
        raise TypeError("schema must be a JSON Schema object or boolean")

    def check(node, path):
        if not isinstance(node, dict):
            return
        width = len(set(node.get("properties", ())) | set(node.get("required", ())))
        if width > limit:
            raise AnyOrderFieldLimitError(path, width, limit)
        for keyword in (
            "properties",
            "patternProperties",
            "$defs",
            "definitions",
            "dependentSchemas",
            "dependencies",
        ):
            children = node.get(keyword, {})
            if not isinstance(children, dict):
                raise TypeError(f"{path}/{keyword} must be a schema mapping")
            for name, child in children.items():
                key = name.replace("~", "~0").replace("/", "~1")
                check(child, f"{path}/{keyword}/{key}")
        for keyword in (
            "items",
            "prefixItems",
            "additionalItems",
            "additionalProperties",
            "if",
            "then",
            "else",
            "not",
            "contains",
            "propertyNames",
            "unevaluatedProperties",
            "unevaluatedItems",
            "allOf",
            "anyOf",
            "oneOf",
            "contentSchema",
        ):
            child = node.get(keyword)
            if isinstance(child, list):
                for i, branch in enumerate(child):
                    check(branch, f"{path}/{keyword}/{i}")
            elif isinstance(child, dict):
                check(child, f"{path}/{keyword}")

    check(schema, "#")
