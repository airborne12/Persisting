from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
from dldb.doris.catalog import DorisCatalog, DorisSchemaRecord
from dldb.doris.client import DorisClient, quote_ident
from dldb.doris.dialect import build_doris_where_clause
from dldb.doris.partitioning import (
    compute_hash_buckets_arrow,
    compute_hash_buckets_df,
    validate_explicit_partition,
    validate_hash_partition_id,
)
from dldb.doris.schema import HIDDEN_BUCKET_COL, arrow_type_to_doris_sql
from dldb.doris.stream_load import (
    DorisStreamLoader,
    columns_dict_to_jsonl_bytes,
    dataframe_to_jsonl_bytes,
    try_datas_to_arrow_ipc_bytes,
)

MAX_PARTIAL_SEMI_JOIN_SQL_BYTES = 8 * 1024 * 1024
STRONG_READ_HINT = (
    "/*+ SET_VAR(cloud_partition_version_cache_ttl_ms=0, "
    "cloud_table_version_cache_ttl_ms=0, enable_strong_consistency_read=true) */ "
)


def ensure_partition_allowed(
    rec: DorisSchemaRecord,
    partition: Any,
    api: str,
    *,
    error_cls: type[Exception] = AssertionError,
) -> None:
    if partition is None:
        return
    if not rec.is_partitioned:
        raise ValueError(
            f"Doris native table {rec.table_name!r} uses distribution_keys/buckets and does not accept "
            f"logical partition={partition!r} in {api}()"
        )
    if rec.has_dldb_bucket:
        validate_hash_partition_id(int(partition), rec.partitions, error_cls=error_cls)


def _is_null_scalar(val: Any) -> bool:
    if val is None or val is pd.NA:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, np.floating) and math.isnan(float(val)):
        return True
    return False


def _validate_required_non_null_keys(
    datas: Union[pd.DataFrame, pa.Table],
    rec: DorisSchemaRecord,
    *,
    api: str,
) -> None:
    col_names = set(datas.columns) if isinstance(datas, pd.DataFrame) else set(datas.column_names)
    missing = [k for k in rec.unique_keys if k not in col_names]
    if missing:
        raise ValueError(
            f"{api} datas missing required unique key columns {missing!r} for table {rec.table_name!r}"
        )

    for key_col in rec.unique_keys:
        if isinstance(datas, pd.DataFrame):
            if datas[key_col].isna().any():
                raise ValueError(
                    f"Unique key column {key_col!r} cannot contain null values in table {rec.table_name!r}"
                )
        else:
            arr = datas.column(key_col)
            if arr.null_count > 0:
                raise ValueError(
                    f"Unique key column {key_col!r} cannot contain null values in table {rec.table_name!r}"
                )
            if pa.types.is_floating(arr.type) and any(_is_null_scalar(v) for v in arr.to_pylist()):
                raise ValueError(
                    f"Unique key column {key_col!r} cannot contain NaN values in table {rec.table_name!r}"
                )


def _extract_columns_dict(
    datas: Union[pd.DataFrame, pa.Table],
) -> Tuple[List[str], Dict[str, List[Any]], int]:
    if isinstance(datas, pd.DataFrame):
        cols = list(datas.columns)
        n_rows = len(datas)
        col_map = {c: datas[c].tolist() for c in cols}
        return cols, col_map, n_rows
    if isinstance(datas, pa.Table):
        cols = list(datas.column_names)
        n_rows = datas.num_rows
        col_map = {c: datas[c].to_pylist() for c in cols}
        return cols, col_map, n_rows
    raise TypeError(f"datas must be pandas.DataFrame or pyarrow.Table, got {type(datas)}")


def _hash_routing_required_error(rec: DorisSchemaRecord) -> ValueError:
    return ValueError(
        f"HASH table {rec.table_name!r} requires column {rec.partition_column!r} or explicit partition"
    )


def _require_hash_buckets(rec: DorisSchemaRecord, buckets: Optional[List[int]]) -> List[int]:
    if not rec.has_dldb_bucket:
        return [] if buckets is None else buckets
    if buckets is None:
        raise _hash_routing_required_error(rec)
    return buckets


def _compute_and_check_buckets(
    datas: Union[pd.DataFrame, pa.Table],
    rec: DorisSchemaRecord,
    partition: Any,
    *,
    error_cls: type[Exception] = AssertionError,
) -> Optional[List[int]]:
    if not rec.has_dldb_bucket:
        if partition is not None and rec.partition_column:
            if isinstance(datas, pd.DataFrame) and rec.partition_column in datas.columns:
                vals = set(datas[rec.partition_column].tolist())
            elif isinstance(datas, pa.Table) and rec.partition_column in datas.column_names:
                vals = set(datas[rec.partition_column].to_pylist())
            else:
                vals = set()
            if vals and vals != {partition}:
                raise error_cls(f"datas must belong partition {partition}, got {sorted(vals)}")
        return None

    has_part_col = (
        rec.partition_column in datas.columns
        if isinstance(datas, pd.DataFrame)
        else rec.partition_column in datas.column_names
    )
    if has_part_col:
        if isinstance(datas, pd.DataFrame):
            series = compute_hash_buckets_df(datas, rec.partition_column, rec.partitions)
            if partition is not None:
                validate_explicit_partition(
                    series,
                    expected_partition=int(partition),
                    partitions=rec.partitions,
                    error_cls=error_cls,
                )
            return [int(x) for x in series.tolist()]
        arr = compute_hash_buckets_arrow(datas, rec.partition_column, rec.partitions)
        if partition is not None:
            validate_explicit_partition(
                arr,
                expected_partition=int(partition),
                partitions=rec.partitions,
                error_cls=error_cls,
            )
        return [int(x) for x in arr.to_pylist()]

    if partition is not None:
        p = validate_hash_partition_id(int(partition), rec.partitions, error_cls=error_cls)
        n_rows = len(datas) if isinstance(datas, pd.DataFrame) else datas.num_rows
        return [p] * n_rows
    return None


def _sql_param_value(val: Any, pa_type: pa.DataType) -> Any:
    if val is None or val is pd.NA:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    if isinstance(val, np.floating):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if pa.types.is_list(pa_type) or pa.types.is_large_list(pa_type):
        if isinstance(val, np.ndarray):
            val = val.tolist()
        return json.dumps(list(val), ensure_ascii=False)
    return val


def _estimate_param_bytes(val: Any) -> int:
    if val is None:
        return 8
    if isinstance(val, (bytes, bytearray)):
        return len(val) + 16
    if isinstance(val, str):
        return len(val.encode("utf-8")) + 16
    return 32


def execute_add(
    *,
    client: DorisClient,
    catalog: DorisCatalog,
    stream_loader: DorisStreamLoader,
    rec: DorisSchemaRecord,
    datas: Union[pd.DataFrame, pa.Table],
    partition: Any = None,
) -> None:
    _ = (client, catalog)
    ensure_partition_allowed(rec, partition, "add", error_cls=AssertionError)

    n_rows = len(datas) if isinstance(datas, pd.DataFrame) else datas.num_rows
    if n_rows == 0:
        return

    _validate_required_non_null_keys(datas, rec, api="add")
    buckets = _compute_and_check_buckets(datas, rec, partition, error_cls=AssertionError)

    logical_names = list(rec.schema.names)
    in_cols = set(datas.columns) if isinstance(datas, pd.DataFrame) else set(datas.column_names)
    load_cols: List[str] = [c for c in logical_names if c in in_cols]
    extra_bucket_col: Optional[Tuple[str, Sequence[int]]] = None
    if rec.has_dldb_bucket:
        checked_buckets = _require_hash_buckets(rec, buckets)
        load_cols.append(HIDDEN_BUCKET_COL)
        extra_bucket_col = (HIDDEN_BUCKET_COL, checked_buckets)

    is_partial = len(load_cols) < len(rec.physical_columns)
    arrow_payload: Optional[bytes] = None
    if not is_partial and stream_loader.config.stream_load_format == "arrow":
        arrow_payload = try_datas_to_arrow_ipc_bytes(
            datas,
            rec.schema,
            rec.physical_columns,
            extra_col=extra_bucket_col,
        )
    if arrow_payload is not None:
        stream_loader.load_arrow_bytes(
            table_name=rec.table_name,
            payload=arrow_payload,
            use_group_commit=True,
        )
    else:
        if isinstance(datas, pd.DataFrame):
            payload = dataframe_to_jsonl_bytes(datas, load_cols, extra_col=extra_bucket_col)
        else:
            _, col_map, _ = _extract_columns_dict(datas)
            if extra_bucket_col is not None:
                col_map[extra_bucket_col[0]] = list(extra_bucket_col[1])
            payload = columns_dict_to_jsonl_bytes(col_map, load_cols)
        stream_loader.load_json_bytes(
            table_name=rec.table_name,
            payload=payload,
            columns=load_cols,
            partial_columns=is_partial,
            use_group_commit=not is_partial,
        )


def execute_add_from_table(
    *,
    client: DorisClient,
    catalog: DorisCatalog,
    stream_loader: DorisStreamLoader,
    dest_rec: DorisSchemaRecord,
    source_rec: DorisSchemaRecord,
    partition: Any,
) -> None:
    _ = catalog
    if source_rec.is_partitioned:
        raise ValueError("source table must be a Simple table")
    if not dest_rec.has_dldb_bucket:
        raise ValueError("destination table must be a HASH table")
    if partition is None:
        raise ValueError("partition is required for add_from_table")
    target_bucket = validate_hash_partition_id(
        int(partition), dest_rec.partitions, error_cls=ValueError
    )

    stream_loader.flush_pending(source_rec.table_name)
    logical_cols_sql = ", ".join(quote_ident(c) for c in source_rec.schema.names)
    sql = f"SELECT {STRONG_READ_HINT}{logical_cols_sql} FROM {quote_ident(source_rec.table_name)}"
    arrow_tbl = client.query_arrow(sql)
    if arrow_tbl is not None:
        if arrow_tbl.num_rows == 0:
            return
        buckets = _compute_and_check_buckets(
            arrow_tbl, dest_rec, target_bucket, error_cls=ValueError
        )
        _, col_map, n_rows = _extract_columns_dict(arrow_tbl)
    else:
        rows = client.query_dicts(sql)
        if not rows:
            return
        df = pd.DataFrame(rows)
        buckets = _compute_and_check_buckets(df, dest_rec, target_bucket, error_cls=ValueError)
        _, col_map, n_rows = _extract_columns_dict(df)

    load_cols = [c for c in dest_rec.schema.names if c in col_map]
    col_map[HIDDEN_BUCKET_COL] = buckets if buckets is not None else [target_bucket] * n_rows
    load_cols.append(HIDDEN_BUCKET_COL)
    payload = columns_dict_to_jsonl_bytes(col_map, load_cols)
    stream_loader.load_json_bytes(
        table_name=dest_rec.table_name,
        payload=payload,
        columns=load_cols,
        partial_columns=len(load_cols) < len(dest_rec.physical_columns),
        use_group_commit=True,
    )


def _validate_upsert_keys(
    columns: Sequence[str], rec: DorisSchemaRecord, datas: Union[pd.DataFrame, pa.Table]
) -> None:
    col_set = set(columns)
    uk_set = set(rec.unique_keys)
    datas_col_set = (
        set(datas.columns) if isinstance(datas, pd.DataFrame) else set(datas.column_names)
    )
    if col_set != uk_set:
        if not (
            rec.partition_column
            and (col_set | {rec.partition_column}) == uk_set
            and rec.partition_column in datas_col_set
        ):
            raise ValueError(
                f"upsert match columns {list(columns)!r} must match table unique keys {list(rec.unique_keys)!r}"
            )
    _validate_required_non_null_keys(datas, rec, api="upsert")


def _upsert_partial_semi_join_chunk(
    *,
    client: DorisClient,
    rec: DorisSchemaRecord,
    col_map: Dict[str, List[Any]],
    update_cols: Sequence[str],
    row_indices: Sequence[int],
    partition: Any = None,
    buckets: Optional[Sequence[int]] = None,
) -> None:
    if not row_indices:
        return

    schema = rec.schema
    key_set = set(rec.unique_keys)
    write_cols = list(update_cols)
    include_bucket = bool(
        rec.has_dldb_bucket
        and buckets is not None
        and rec.partition_column in write_cols
    )
    if include_bucket and HIDDEN_BUCKET_COL not in write_cols:
        write_cols.append(HIDDEN_BUCKET_COL)

    col_specs: List[Tuple[str, Optional[pa.DataType], str]] = []
    for col in write_cols:
        if col == HIDDEN_BUCKET_COL:
            col_specs.append((col, None, "SMALLINT"))
        else:
            f = schema.field(col)
            col_specs.append((col, f.type, arrow_type_to_doris_sql(f.type, is_key=(col in key_set))))

    union_branches: List[str] = []
    params: List[Any] = []
    for row_idx in row_indices:
        select_exprs: List[str] = []
        for col, pa_type, doris_type in col_specs:
            select_exprs.append(f"CAST(%s AS {doris_type}) AS {quote_ident(col)}")
            if col == HIDDEN_BUCKET_COL:
                assert buckets is not None
                params.append(int(buckets[row_idx]))
            else:
                assert pa_type is not None
                params.append(_sql_param_value(col_map[col][row_idx], pa_type))
        union_branches.append("SELECT " + ", ".join(select_exprs))

    subquery_sql = "\nUNION ALL\n".join(union_branches)
    target_cols_sql = ", ".join(quote_ident(c) for c in write_cols)
    proj_cols_sql = ", ".join(f"s.{quote_ident(c)}" for c in write_cols)
    join_conds = [f"s.{quote_ident(k)} <=> t.{quote_ident(k)}" for k in rec.unique_keys]
    if partition is not None and rec.has_dldb_bucket:
        join_conds.append(f"t.{quote_ident(HIDDEN_BUCKET_COL)} = %s")
        params.append(int(partition))
    elif partition is not None and rec.partition_column:
        join_conds.append(f"t.{quote_ident(rec.partition_column)} = %s")
        params.append(partition)

    insert_sql = (
        f"INSERT INTO {quote_ident(rec.table_name)} ({target_cols_sql})\n"
        f"SELECT {proj_cols_sql}\n"
        f"FROM (\n{subquery_sql}\n) s\n"
        f"LEFT SEMI JOIN {quote_ident(rec.table_name)} t\n"
        f"ON {' AND '.join(join_conds)}"
    )

    with client.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SET enable_unique_key_partial_update = true")
            try:
                cur.execute(insert_sql, params)
            finally:
                cur.execute("SET enable_unique_key_partial_update = false")


def execute_upsert(
    *,
    client: DorisClient,
    catalog: DorisCatalog,
    stream_loader: DorisStreamLoader,
    rec: DorisSchemaRecord,
    columns: Sequence[str],
    datas: Union[pd.DataFrame, pa.Table],
    partition: Any = None,
    insert_missing: bool = True,
) -> None:
    _ = catalog
    ensure_partition_allowed(rec, partition, "upsert", error_cls=AssertionError)

    n_rows = len(datas) if isinstance(datas, pd.DataFrame) else datas.num_rows
    if n_rows == 0:
        return

    _validate_upsert_keys(columns, rec, datas)

    if insert_missing and isinstance(datas, pd.DataFrame):
        uk_list = list(rec.unique_keys)
        if datas.duplicated(subset=uk_list).any():
            datas = datas.drop_duplicates(subset=uk_list, keep="last")
        buckets = _compute_and_check_buckets(datas, rec, partition, error_cls=AssertionError)
        logical_names = list(rec.schema.names)
        in_cols = set(datas.columns)
        provided_logical_cols = [c for c in logical_names if c in in_cols]
        is_full_logical = len(provided_logical_cols) == len(logical_names)
        load_cols = list(provided_logical_cols)
        extra_bucket_col: Optional[Tuple[str, Sequence[int]]] = None
        if rec.has_dldb_bucket:
            checked_buckets = _require_hash_buckets(rec, buckets)
            load_cols.append(HIDDEN_BUCKET_COL)
            extra_bucket_col = (HIDDEN_BUCKET_COL, checked_buckets)
        is_partial = not is_full_logical
        arrow_payload = None
        if not is_partial and stream_loader.config.stream_load_format == "arrow":
            arrow_payload = try_datas_to_arrow_ipc_bytes(
                datas,
                rec.schema,
                rec.physical_columns,
                extra_col=extra_bucket_col,
            )
        if arrow_payload is not None:
            stream_loader.load_arrow_bytes(
                table_name=rec.table_name,
                payload=arrow_payload,
                use_group_commit=True,
            )
        else:
            payload = dataframe_to_jsonl_bytes(datas, load_cols, extra_col=extra_bucket_col)
            stream_loader.load_json_bytes(
                table_name=rec.table_name,
                payload=payload,
                columns=load_cols,
                partial_columns=is_partial,
                use_group_commit=not is_partial,
            )
        return

    buckets = _compute_and_check_buckets(datas, rec, partition, error_cls=AssertionError)
    _, col_map, n_rows = _extract_columns_dict(datas)
    logical_names = list(rec.schema.names)
    provided_logical_cols = [c for c in logical_names if c in col_map]
    is_full_logical = len(provided_logical_cols) == len(logical_names)
    touches_partition_col = bool(
        rec.has_dldb_bucket and rec.partition_column in provided_logical_cols
    )
    if (insert_missing and rec.has_dldb_bucket) or touches_partition_col:
        buckets = _require_hash_buckets(rec, buckets)

    # Deduplicate duplicate keys inside the batch keeping the last row.
    uk = rec.unique_keys
    uk_types = [rec.schema.field(k).type for k in uk]
    last_idx_by_key: Dict[tuple, int] = {}
    for idx in range(n_rows):
        kt = tuple(_sql_param_value(col_map[k][idx], uk_types[i]) for i, k in enumerate(uk))
        last_idx_by_key[kt] = idx
    keep_indices = (
        sorted(last_idx_by_key.values())
        if len(last_idx_by_key) < n_rows
        else list(range(n_rows))
    )

    if insert_missing:
        if len(keep_indices) < n_rows:
            col_map = {c: [vals[i] for i in keep_indices] for c, vals in col_map.items()}
            if buckets is not None:
                buckets = [buckets[i] for i in keep_indices]
        load_cols = list(provided_logical_cols)
        if rec.has_dldb_bucket:
            assert buckets is not None
            col_map[HIDDEN_BUCKET_COL] = list(buckets)
            load_cols.append(HIDDEN_BUCKET_COL)
        is_partial = not is_full_logical
        payload = columns_dict_to_jsonl_bytes(col_map, load_cols)
        stream_loader.load_json_bytes(
            table_name=rec.table_name,
            payload=payload,
            columns=load_cols,
            partial_columns=is_partial,
            use_group_commit=not is_partial,
        )
        return

    # Matched-only upsert (insert_missing=False): always execute server-side LEFT SEMI JOIN in bounded chunks.
    stream_loader.flush_pending(rec.table_name)
    max_chunk_rows = max(1, int(client.config.partial_semi_join_max_rows))
    chunk_indices: List[int] = []
    chunk_bytes = 0

    for row_idx in keep_indices:
        row_est_bytes = sum(
            _estimate_param_bytes(col_map[col][row_idx]) + 48 for col in provided_logical_cols
        )
        if chunk_indices and (
            len(chunk_indices) >= max_chunk_rows
            or (chunk_bytes + row_est_bytes) > MAX_PARTIAL_SEMI_JOIN_SQL_BYTES
        ):
            _upsert_partial_semi_join_chunk(
                client=client,
                rec=rec,
                col_map=col_map,
                update_cols=provided_logical_cols,
                row_indices=chunk_indices,
                partition=partition,
                buckets=buckets,
            )
            chunk_indices = []
            chunk_bytes = 0
        chunk_indices.append(row_idx)
        chunk_bytes += row_est_bytes

    if chunk_indices:
        _upsert_partial_semi_join_chunk(
            client=client,
            rec=rec,
            col_map=col_map,
            update_cols=provided_logical_cols,
            row_indices=chunk_indices,
            partition=partition,
            buckets=buckets,
        )


def execute_update(
    *,
    client: DorisClient,
    rec: DorisSchemaRecord,
    where: str,
    values: Dict[str, Any],
    partition: Any = None,
) -> None:
    ensure_partition_allowed(rec, partition, "update", error_cls=ValueError)

    schema = rec.schema
    set_clauses: List[str] = []
    params: List[Any] = []
    for col, raw_val in values.items():
        if col not in schema.names:
            raise ValueError(f"Column {col!r} does not exist in table {rec.table_name!r}")
        if col in rec.unique_keys:
            raise ValueError(f"Cannot UPDATE primary key column {col!r} in Doris UNIQUE KEY table")
        if rec.has_dldb_bucket and col == rec.partition_column:
            raise ValueError(
                f"Cannot UPDATE HASH partition column {col!r} in table {rec.table_name!r}; "
                "use upsert() with partition column to recompute __dldb_bucket"
            )
        field = schema.field(col)
        set_clauses.append(f"{quote_ident(col)} = %s")
        params.append(_sql_param_value(raw_val, field.type))

    where_sql = build_doris_where_clause(
        where,
        hash_buckets=[int(partition)] if (partition is not None and rec.has_dldb_bucket) else None,
        value_partition_col=(
            rec.partition_column
            if (partition is not None and not rec.has_dldb_bucket and rec.partition_column)
            else None
        ),
        value_partitions=(
            [partition]
            if (partition is not None and not rec.has_dldb_bucket and rec.partition_column)
            else None
        ),
    )
    sql = f"UPDATE {quote_ident(rec.table_name)} SET {', '.join(set_clauses)} WHERE {where_sql}"
    client.execute(sql, params)


def execute_delete(
    *,
    client: DorisClient,
    rec: DorisSchemaRecord,
    where: str,
    partition: Any = None,
) -> None:
    ensure_partition_allowed(rec, partition, "delete", error_cls=ValueError)

    where_sql = build_doris_where_clause(
        where,
        hash_buckets=[int(partition)] if (partition is not None and rec.has_dldb_bucket) else None,
        value_partition_col=(
            rec.partition_column
            if (partition is not None and not rec.has_dldb_bucket and rec.partition_column)
            else None
        ),
        value_partitions=(
            [partition]
            if (partition is not None and not rec.has_dldb_bucket and rec.partition_column)
            else None
        ),
    )
    sql = f"DELETE FROM {quote_ident(rec.table_name)} WHERE {where_sql}"
    client.execute(sql)
