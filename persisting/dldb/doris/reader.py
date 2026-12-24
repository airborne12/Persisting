from __future__ import annotations

import json
from typing import Any, List, Optional, Sequence, Tuple, Union

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import sqlglot
from dldb.doris.catalog import DorisCatalog, DorisSchemaRecord
from dldb.doris.client import DorisClient, quote_ident
from dldb.doris.dialect import build_doris_where_clause, transpile_predicate_to_doris
from dldb.doris.dml import ensure_partition_allowed
from dldb.doris.partitioning import validate_hash_partition_id
from dldb.doris.schema import HIDDEN_BUCKET_COL
from dldb.doris.snapshot import SessionSnapshotCache, SnapshotSignature
from dldb.utils import filter_values
from sqlglot import exp

STRONG_READ_WITH_TOPN_HINT = (
    "/*+ SET_VAR("
    "cloud_partition_version_cache_ttl_ms=0, "
    "cloud_table_version_cache_ttl_ms=0, "
    "enable_strong_consistency_read=true, "
    "topn_opt_limit_threshold=16384, "
    "topn_lazy_materialization_threshold=16384"
    ") */ "
)
MAX_SNAPSHOT_PREFETCH_ROWS = 50_000


def _projected_schema(full_schema: pa.Schema, columns: Optional[Sequence[str]]) -> pa.Schema:
    if not columns:
        return full_schema
    return pa.schema([full_schema.field(col) for col in columns])


def _align_arrow_table_to_schema(table: pa.Table, target_schema: pa.Schema) -> pa.Table:
    if table.num_rows == 0:
        empty_arrays = [pa.array([], type=f.type) for f in target_schema]
        return pa.Table.from_arrays(empty_arrays, schema=target_schema)

    arrays = []
    for field in target_schema:
        col_arr = table[field.name]
        if col_arr.type != field.type:
            col_arr = col_arr.cast(field.type)
        arrays.append(col_arr)
    return pa.Table.from_arrays(arrays, schema=target_schema)


def _mysql_tuples_to_arrow(
    rows: Sequence[tuple], col_names: Sequence[str], target_schema: pa.Schema
) -> pa.Table:
    if not rows:
        empty_arrays = [pa.array([], type=f.type) for f in target_schema]
        return pa.Table.from_arrays(empty_arrays, schema=target_schema)

    pos_by_name = {name: idx for idx, name in enumerate(col_names)}
    arrays = []
    for field in target_schema:
        col_idx = pos_by_name[field.name]
        raw_col = [row[col_idx] for row in rows]
        if pa.types.is_list(field.type) or pa.types.is_large_list(field.type):
            parsed_col = [json.loads(v) if isinstance(v, str) else v for v in raw_col]
            arrays.append(pa.array(parsed_col, type=field.type))
        elif pa.types.is_boolean(field.type):
            parsed_bool = [None if v is None else bool(v) for v in raw_col]
            arrays.append(pa.array(parsed_bool, type=field.type))
        else:
            arrays.append(pa.array(raw_col, type=field.type))
    return pa.Table.from_arrays(arrays, schema=target_schema)


def _run_select_arrow(
    client: DorisClient,
    sql: str,
    target_schema: pa.Schema,
) -> pa.Table:
    arrow_tbl = client.query_arrow(sql)
    if arrow_tbl is not None:
        return _align_arrow_table_to_schema(arrow_tbl, target_schema)
    rows, col_names = client.query_tuples(sql)
    return _mysql_tuples_to_arrow(rows, col_names, target_schema)


def normalize_order_spec(
    order_by: Optional[Union[str, Sequence[str]]],
    ascending: Union[bool, Sequence[bool]] = True,
) -> Tuple[Tuple[str, ...], Tuple[bool, ...]]:
    if order_by is None:
        return (), ()
    if isinstance(order_by, str):
        cleaned = order_by.strip()
        if not cleaned:
            raise ValueError("order_by cannot be empty")
        cols = (cleaned,)
    elif isinstance(order_by, Sequence):
        cols = tuple(str(c).strip() for c in order_by if str(c).strip())
        if not cols:
            raise ValueError("order_by sequence cannot be empty")
    else:
        raise TypeError(f"order_by must be str or sequence of str, got {type(order_by)}")

    if isinstance(ascending, bool):
        asc = (bool(ascending),) * len(cols)
    elif isinstance(ascending, Sequence) and not isinstance(ascending, (str, bytes)):
        if len(ascending) != len(cols):
            raise ValueError(
                f"ascending length ({len(ascending)}) must match order_by length ({len(cols)})"
            )
        asc = tuple(bool(a) for a in ascending)
    else:
        raise TypeError(f"ascending must be bool or sequence of bool, got {type(ascending)}")
    return cols, asc


def build_order_by_clause(
    order_cols: Sequence[str],
    asc_tuple: Sequence[bool],
) -> str:
    if not order_cols:
        return ""
    terms = []
    for col, is_asc in zip(order_cols, asc_tuple):
        col_sql = transpile_predicate_to_doris(col)
        terms.append(f"{col_sql} {'ASC' if is_asc else 'DESC'}")
    return " ORDER BY " + ", ".join(terms)


def _unwrap_parens(node: exp.Expression) -> exp.Expression:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def _extract_literal_value(node: exp.Expression) -> Tuple[bool, Any]:
    node = _unwrap_parens(node)
    if isinstance(node, exp.Boolean):
        return True, bool(node.this)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and not node.this.is_string:
        raw = str(node.this.this)
        val: Any = -int(raw) if raw.isdigit() else -float(raw)
        return True, val
    if isinstance(node, exp.Literal):
        if node.is_string:
            return True, str(node.this)
        raw = str(node.this)
        val = int(raw) if raw.lstrip("-").isdigit() else float(raw)
        return True, val
    return False, None


def _flatten_bool_chain(node: exp.Expression, op_cls: type[exp.Binary]) -> List[exp.Expression]:
    node = _unwrap_parens(node)
    if isinstance(node, op_cls):
        return _flatten_bool_chain(node.this, op_cls) + _flatten_bool_chain(
            node.expression, op_cls
        )
    return [node]


def _match_single_strict_cmp(
    node: exp.Expression, col_name: str, is_asc: bool
) -> Tuple[bool, Any]:
    node = _unwrap_parens(node)
    target_op = exp.GT if is_asc else exp.LT
    if isinstance(node, target_op) and isinstance(node.this, exp.Column) and node.this.name == col_name:
        return _extract_literal_value(node.expression)
    return False, None


def _match_single_eq_cmp(node: exp.Expression, col_name: str) -> Tuple[bool, Any]:
    node = _unwrap_parens(node)
    if isinstance(node, exp.EQ):
        for col_side, val_side in ((node.this, node.expression), (node.expression, node.this)):
            col_side = _unwrap_parens(col_side)
            if isinstance(col_side, exp.Column) and col_side.name == col_name:
                return _extract_literal_value(val_side)
    return False, None


def _match_lexicographic_cursor(
    node: exp.Expression,
    cols: Sequence[str],
    asc: Sequence[bool],
) -> Optional[Tuple[Any, ...]]:
    node = _unwrap_parens(node)
    k = len(cols)
    if k == 0:
        return None
    if k == 1:
        ok, val = _match_single_strict_cmp(node, cols[0], asc[0])
        return (val,) if ok else None

    # Form A: Tuple comparison `(c0, c1, ...) > (v0, v1, ...)` when directions are uniform.
    if all(asc) or not any(asc):
        target_op = exp.GT if asc[0] else exp.LT
        if (
            isinstance(node, target_op)
            and isinstance(node.this, exp.Tuple)
            and isinstance(node.expression, exp.Tuple)
            and len(node.this.expressions) == k
            and len(node.expression.expressions) == k
        ):
            lhs_cols = [_unwrap_parens(e) for e in node.this.expressions]
            if all(isinstance(c, exp.Column) and c.name == cols[i] for i, c in enumerate(lhs_cols)):
                vals: List[Any] = []
                for lit_expr in node.expression.expressions:
                    ok, val = _extract_literal_value(lit_expr)
                    if not ok:
                        break
                    vals.append(val)
                if len(vals) == k:
                    return tuple(vals)

    # Form B: Nested `c0 > v0 OR (c0 = v0 AND <rest>)`
    if isinstance(node, exp.Or):
        for head_side, tie_side in ((node.this, node.expression), (node.expression, node.this)):
            ok, v0 = _match_single_strict_cmp(head_side, cols[0], asc[0])
            if not ok:
                continue
            conjuncts = _flatten_bool_chain(tie_side, exp.And)
            eq_idx = None
            for idx, conj in enumerate(conjuncts):
                eq_ok, eq_val = _match_single_eq_cmp(conj, cols[0])
                if eq_ok and eq_val == v0:
                    eq_idx = idx
                    break
            if eq_idx is None:
                continue
            rem_conjuncts = [c for i, c in enumerate(conjuncts) if i != eq_idx]
            if not rem_conjuncts:
                continue
            rem_expr = rem_conjuncts[0]
            for nxt in rem_conjuncts[1:]:
                rem_expr = exp.And(this=rem_expr, expression=nxt)
            rest_vals = _match_lexicographic_cursor(rem_expr, cols[1:], asc[1:])
            if rest_vals is not None:
                return (v0,) + rest_vals

    # Form C: Flattened DNF `(c0 > v0) OR (c0 = v0 AND c1 > v1) OR ...`
    or_branches = _flatten_bool_chain(node, exp.Or)
    if len(or_branches) == k:
        extracted: List[Any] = [None] * k
        matched_depths: set[int] = set()
        valid_dnf = True
        for branch in or_branches:
            conjuncts = _flatten_bool_chain(branch, exp.And)
            depth = len(conjuncts) - 1
            if depth < 0 or depth >= k or depth in matched_depths:
                valid_dnf = False
                break
            ok_strict, strict_val = False, None
            eq_map: dict[int, Any] = {}
            for conj in conjuncts:
                ok_s, s_val = _match_single_strict_cmp(conj, cols[depth], asc[depth])
                if ok_s and not ok_strict:
                    ok_strict, strict_val = True, s_val
                    continue
                matched_eq = False
                for prefix_i in range(depth):
                    ok_e, e_val = _match_single_eq_cmp(conj, cols[prefix_i])
                    if ok_e and prefix_i not in eq_map:
                        eq_map[prefix_i] = e_val
                        matched_eq = True
                        break
                if not matched_eq:
                    valid_dnf = False
                    break
            if not valid_dnf or not ok_strict or len(eq_map) != depth:
                valid_dnf = False
                break
            for prefix_i, e_val in eq_map.items():
                if extracted[prefix_i] is not None and extracted[prefix_i] != e_val:
                    valid_dnf = False
                    break
                extracted[prefix_i] = e_val
            if not valid_dnf:
                break
            if extracted[depth] is not None and extracted[depth] != strict_val:
                valid_dnf = False
                break
            extracted[depth] = strict_val
            matched_depths.add(depth)
        if valid_dnf and len(matched_depths) == k:
            return tuple(extracted)

    return None


def _try_split_cursor_predicate(
    query: str,
    order_cols: Sequence[str],
    asc_tuple: Sequence[bool],
) -> Optional[Tuple[str, Tuple[Any, ...]]]:
    """Split `(<base_query>) AND (<lexicographic_cursor>)` into `(base_query_sql, cursor_tuple)`."""
    if not order_cols:
        return None
    try:
        parsed = _unwrap_parens(sqlglot.parse_one(query))
    except Exception:
        return None
    if not isinstance(parsed, exp.And):
        return None

    for cond_side, base_side in ((parsed.expression, parsed.this), (parsed.this, parsed.expression)):
        cursor_vals = _match_lexicographic_cursor(cond_side, order_cols, asc_tuple)
        if cursor_vals is not None:
            return _unwrap_parens(base_side).sql(), cursor_vals
    return None


def _filter_arrow_after_cursor(
    table: pa.Table,
    order_cols: Sequence[str],
    asc_tuple: Sequence[bool],
    cursor_vals: Sequence[Any],
) -> pa.Table:
    if table.num_rows == 0:
        return table
    mask = None
    for idx in range(len(order_cols) - 1, -1, -1):
        col_arr = table[order_cols[idx]]
        scalar_val = pa.scalar(cursor_vals[idx], type=col_arr.type)
        strict_cmp = (
            pc.greater(col_arr, scalar_val)
            if asc_tuple[idx]
            else pc.less(col_arr, scalar_val)
        )
        if mask is None:
            mask = strict_cmp
        else:
            eq_cmp = pc.equal(col_arr, scalar_val)
            mask = pc.or_kleene(strict_cmp, pc.and_kleene(eq_cmp, mask))
    assert mask is not None
    clean_mask = pc.fill_null(mask, False)
    return table.filter(clean_mask)


def resolve_partition_filter_clauses(
    *,
    client: DorisClient,
    rec: DorisSchemaRecord,
    partitions: Optional[Sequence[Any]],
    partition_cond: Optional[str],
    api: str,
    stream_loader: Any = None,
) -> Tuple[Optional[List[int]], Optional[str], Optional[List[Any]], Optional[str]]:
    if partitions is None and partition_cond is None:
        return None, None, None, None

    if not rec.is_partitioned:
        raise ValueError(
            f"Doris native table {rec.table_name!r} uses distribution pruning and does not accept "
            f"logical partitions or partition_cond in {api}()"
        )

    if partitions is not None and len(partitions) > 0 and partition_cond is not None:
        raise AssertionError("partition_cond is not supported with partitions")

    hash_buckets: Optional[List[int]] = None
    val_col: Optional[str] = None
    val_parts: Optional[List[Any]] = None
    resolved_part_cond: Optional[str] = None

    if partitions is not None:
        if rec.has_dldb_bucket:
            hash_buckets = [
                validate_hash_partition_id(int(p), rec.partitions, error_cls=ValueError)
                for p in partitions
            ]
        else:
            val_col = rec.partition_column
            val_parts = list(partitions)

    if partition_cond:
        if stream_loader is not None:
            stream_loader.flush_pending(rec.table_name)
        if rec.partition_column and not rec.has_dldb_bucket:
            if "partition" in partition_cond and rec.partition_column != "partition":
                all_vals = [
                    str(r[0])
                    for r in client.query_tuples(
                        f"SELECT {STRONG_READ_WITH_TOPN_HINT}DISTINCT {quote_ident(rec.partition_column)} "
                        f"FROM {quote_ident(rec.table_name)}"
                    )[0]
                    if r[0] is not None
                ]
                val_col = rec.partition_column
                val_parts = list(filter_values(all_vals, partition_cond, column_name="partition"))
            else:
                resolved_part_cond = partition_cond
        else:
            resolved_part_cond = partition_cond

    return hash_buckets, val_col, val_parts, resolved_part_cond


class _TableStatsShim:
    """Real Doris table statistics accessor for `session._get_table(tbl).table.stats()`."""

    def __init__(self, logical_table: "DorisLogicalTable") -> None:
        self._lt = logical_table

    def stats(self) -> dict:
        from dldb.doris.maintenance import query_table_statistics_dict

        self._lt.session.stream_loader.flush_pending(self._lt.raw_table_name)
        rec = self._lt.session.schema_table.get(self._lt.raw_table_name) or self._lt.record
        return query_table_statistics_dict(
            client=self._lt.session.client,
            stream_loader=self._lt.session.stream_loader,
            rec=rec,
        )


class DorisLogicalTable:
    """Logical table handle returned by `session._get_table(table_name)`."""

    def __init__(
        self,
        session: Any,
        record: DorisSchemaRecord,
    ) -> None:
        self.session = session
        self.record = record
        self.raw_table_name = record.table_name
        self.partition_column = record.partition_column
        self.partition_type = record.partition_type
        self.partitions = record.partitions
        self.tables: dict[Any, Any] = {}
        self.table = _TableStatsShim(self)

    @property
    def schema(self) -> pa.Schema:
        fresh = self.session.schema_table.get(self.raw_table_name)
        return fresh.schema if fresh is not None else self.record.schema

    def list_partitions(self) -> List[Any]:
        rec = self.session.schema_table.get(self.raw_table_name) or self.record
        if not rec.is_partitioned:
            raise NotImplementedError(
                "Doris native table uses tablet distribution and does not expose logical list_partitions()"
            )
        self.session.stream_loader.flush_pending(self.raw_table_name)
        if rec.has_dldb_bucket:
            rows, _ = self.session.client.query_tuples(
                f"SELECT {STRONG_READ_WITH_TOPN_HINT}DISTINCT {quote_ident(HIDDEN_BUCKET_COL)} "
                f"FROM {quote_ident(rec.table_name)}"
            )
            return sorted(int(r[0]) for r in rows if r[0] is not None)

        rows, _ = self.session.client.query_tuples(
            f"SELECT {STRONG_READ_WITH_TOPN_HINT}DISTINCT {quote_ident(rec.partition_column)} "
            f"FROM {quote_ident(rec.table_name)} "
            f"ORDER BY {quote_ident(rec.partition_column)}"
        )
        return [r[0] for r in rows if r[0] is not None]

    def count_rows(self, partition: Any = None) -> int:
        self.session.stream_loader.flush_pending(self.raw_table_name)
        return execute_count_rows(
            client=self.session.client,
            catalog=self.session.schema_table,
            rec=self.session.schema_table.get(self.raw_table_name) or self.record,
            partition=partition,
        )


def execute_count_rows(
    *,
    client: DorisClient,
    catalog: DorisCatalog,
    rec: DorisSchemaRecord,
    partition: Any = None,
) -> int:
    _ = catalog
    if partition is None:
        rows, _ = client.query_tuples(
            f"SELECT {STRONG_READ_WITH_TOPN_HINT}COUNT(*) FROM {quote_ident(rec.table_name)}"
        )
        return int(rows[0][0]) if rows else 0

    ensure_partition_allowed(rec, partition, "count_rows", error_cls=ValueError)
    if rec.has_dldb_bucket:
        b = int(partition)
        rows, _ = client.query_tuples(
            f"SELECT {STRONG_READ_WITH_TOPN_HINT}COUNT(*) "
            f"FROM {quote_ident(rec.table_name)} WHERE {quote_ident(HIDDEN_BUCKET_COL)} = %s",
            (b,),
        )
        return int(rows[0][0]) if rows else 0

    rows, _ = client.query_tuples(
        f"SELECT {STRONG_READ_WITH_TOPN_HINT}COUNT(*) "
        f"FROM {quote_ident(rec.table_name)} WHERE {quote_ident(rec.partition_column)} = %s",
        (partition,),
    )
    return int(rows[0][0]) if rows else 0


def execute_filter(
    *,
    client: DorisClient,
    catalog: DorisCatalog,
    snapshot_cache: SessionSnapshotCache,
    rec: DorisSchemaRecord,
    query: str,
    limit: Optional[int] = None,
    columns: Optional[Sequence[str]] = None,
    offset: Optional[int] = None,
    partitions: Optional[Sequence[Any]] = None,
    partition_cond: Optional[str] = None,
    order_by: Optional[Union[str, Sequence[str]]] = None,
    ascending: Union[bool, Sequence[bool]] = True,
    checkout_latest: bool = False,
    stream_loader: Any = None,
) -> pd.DataFrame:
    _ = catalog
    hash_buckets, val_col, val_parts, resolved_part_cond = resolve_partition_filter_clauses(
        client=client,
        rec=rec,
        partitions=partitions,
        partition_cond=partition_cond,
        api="filter",
        stream_loader=stream_loader,
    )

    target_schema = _projected_schema(rec.schema, columns)
    if len(target_schema) == 0:
        return pd.DataFrame()

    order_cols, asc_tuple = normalize_order_spec(order_by, ascending)
    order_clause = build_order_by_clause(order_cols, asc_tuple)
    where_sql = build_doris_where_clause(
        query,
        hash_buckets=hash_buckets,
        value_partition_col=val_col,
        value_partitions=val_parts,
        partition_cond=resolved_part_cond,
    )

    # Ensure snapshot columns include any schema order_by columns needed for in-memory cursor evaluation.
    snap_col_names = list(target_schema.names)
    for ocol in order_cols:
        if ocol in rec.schema.names and ocol not in snap_col_names:
            snap_col_names.append(ocol)
    snap_schema = _projected_schema(rec.schema, snap_col_names)

    proj_cols_tuple = tuple(target_schema.names)
    snap_cols_tuple = tuple(snap_schema.names)
    sig = SnapshotSignature(
        table_name=rec.table_name,
        where_sql=where_sql,
        columns=snap_cols_tuple,
        order_by=order_cols,
        ascending=asc_tuple,
    )

    norm_offset = int(offset or 0)

    # 1. Offset-based subsequent page served from frozen snapshot.
    if not checkout_latest and limit is not None and norm_offset > 0:
        entry = snapshot_cache.get_entry(sig)
        if entry is not None:
            if entry.is_complete or (norm_offset + int(limit) <= entry.table.num_rows):
                sliced = entry.table.slice(norm_offset, int(limit))
                if snap_cols_tuple != proj_cols_tuple:
                    sliced = sliced.select(list(proj_cols_tuple))
                return sliced.to_pandas()

    # 2. Keyset cursor-based subsequent page (`<base_query> AND <cursor_pred>`, checkout_latest=False).
    if not checkout_latest and limit is not None and norm_offset == 0 and order_cols:
        if all(ocol in snap_schema.names for ocol in order_cols):
            split = _try_split_cursor_predicate(query, order_cols, asc_tuple)
            if split is not None:
                base_query_str, cursor_vals = split
                base_where_sql = build_doris_where_clause(
                    base_query_str,
                    hash_buckets=hash_buckets,
                    value_partition_col=val_col,
                    value_partitions=val_parts,
                    partition_cond=resolved_part_cond,
                )
                base_sig = SnapshotSignature(
                    table_name=rec.table_name,
                    where_sql=base_where_sql,
                    columns=snap_cols_tuple,
                    order_by=order_cols,
                    ascending=asc_tuple,
                )
                entry = snapshot_cache.get_entry(base_sig)
                if entry is not None:
                    filtered_snap = _filter_arrow_after_cursor(
                        entry.table, order_cols, asc_tuple, cursor_vals
                    )
                    if entry.is_complete or filtered_snap.num_rows >= int(limit):
                        sliced = filtered_snap.slice(0, int(limit))
                        if snap_cols_tuple != proj_cols_tuple:
                            sliced = sliced.select(list(proj_cols_tuple))
                        return sliced.to_pandas()

    # 3. Any live SQL execution below flushes pending loads and uses strong consistency read.
    if stream_loader is not None:
        stream_loader.flush_pending(rec.table_name)

    # 4. Open fresh snapshot window when checkout_latest=True starts an ordered paginated scan.
    should_prefetch_snapshot = (
        checkout_latest
        and limit is not None
        and norm_offset == 0
        and bool(order_cols)
        and int(limit) <= 10_000
    )
    if should_prefetch_snapshot:
        prefetch_n = min(max(int(limit) * 32, 2_000), MAX_SNAPSHOT_PREFETCH_ROWS)
        snap_cols_sql = ", ".join(quote_ident(f.name) for f in snap_schema)
        snap_sql = (
            f"SELECT {STRONG_READ_WITH_TOPN_HINT}{snap_cols_sql} "
            f"FROM {quote_ident(rec.table_name)} "
            f"WHERE {where_sql}{order_clause} "
            f"LIMIT {prefetch_n + 1}"
        )
        raw_snap = _run_select_arrow(client, snap_sql, snap_schema)
        is_complete = raw_snap.num_rows <= prefetch_n
        snap_tbl = raw_snap.slice(0, prefetch_n) if not is_complete else raw_snap
        if snap_tbl.num_rows >= int(limit):
            snapshot_cache.put(sig, snap_tbl, is_complete=is_complete)
        else:
            snapshot_cache.invalidate_table(rec.table_name)
        first_page = snap_tbl.slice(0, int(limit))
        if snap_cols_tuple != proj_cols_tuple:
            first_page = first_page.select(list(proj_cols_tuple))
        return first_page.to_pandas()

    if checkout_latest:
        snapshot_cache.invalidate_table(rec.table_name)

    select_cols_sql = ", ".join(quote_ident(f.name) for f in target_schema)
    limit_clause = ""
    if limit is not None:
        limit_clause = f" LIMIT {int(limit)}"
        if norm_offset > 0:
            limit_clause += f" OFFSET {norm_offset}"
    elif norm_offset > 0:
        limit_clause = f" LIMIT 2147483647 OFFSET {norm_offset}"

    sql = (
        f"SELECT {STRONG_READ_WITH_TOPN_HINT}{select_cols_sql} "
        f"FROM {quote_ident(rec.table_name)} "
        f"WHERE {where_sql}{order_clause}{limit_clause}"
    )
    res_tbl = _run_select_arrow(client, sql, target_schema)
    return res_tbl.to_pandas()
