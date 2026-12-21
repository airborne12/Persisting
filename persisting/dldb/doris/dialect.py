from __future__ import annotations

import sqlglot
from sqlglot import exp


def _extract_array_elements(arr_expr: exp.Expression) -> list[exp.Expression]:
    if isinstance(arr_expr, (exp.Array, exp.Tuple)):
        return list(arr_expr.expressions)
    return [arr_expr]


def _chain_bool(op_cls: type[exp.Binary], items: list[exp.Expression]) -> exp.Expression:
    if not items:
        return exp.Boolean(this=op_cls is exp.And)
    cur = items[0]
    for nxt in items[1:]:
        cur = op_cls(this=cur, expression=nxt)
    return exp.Paren(this=cur) if len(items) > 1 else cur


def _rewrite_node(node: exp.Expression) -> exp.Expression:
    if isinstance(node, exp.Anonymous):
        fn_name = (node.name or "").lower()
        args = list(node.expressions)
        if fn_name in {"array_has_any", "array_has_all"} and len(args) == 2:
            col_expr, arr_expr = args[0], args[1]
            elems = _extract_array_elements(arr_expr)
            checks = [
                exp.Anonymous(this="array_contains", expressions=[col_expr.copy(), el.copy()])
                for el in elems
            ]
            return _chain_bool(exp.Or if fn_name == "array_has_any" else exp.And, checks)
        if fn_name == "array_has" and len(args) == 2:
            return exp.Anonymous(
                this="array_contains",
                expressions=[args[0].copy(), args[1].copy()],
            )

    if isinstance(node, exp.ArrayContainsAll):
        col_expr = node.this
        elems = _extract_array_elements(node.expression)
        checks = [
            exp.Anonymous(this="array_contains", expressions=[col_expr.copy(), el.copy()])
            for el in elems
        ]
        return _chain_bool(exp.And, checks)

    if isinstance(node, exp.ArrayOverlaps):
        col_expr = node.this
        elems = _extract_array_elements(node.expression)
        checks = [
            exp.Anonymous(this="array_contains", expressions=[col_expr.copy(), el.copy()])
            for el in elems
        ]
        return _chain_bool(exp.Or, checks)

    return node


def transpile_predicate_to_doris(predicate: str) -> str:
    if not isinstance(predicate, str) or not predicate.strip():
        raise ValueError("SQL predicate cannot be empty")
    parsed = sqlglot.parse_one(predicate)
    transformed = parsed.transform(_rewrite_node)
    return transformed.sql(dialect="doris", identify=True)


def build_doris_where_clause(query: str) -> str:
    base_sql = transpile_predicate_to_doris(query)
    return f"({base_sql})"
