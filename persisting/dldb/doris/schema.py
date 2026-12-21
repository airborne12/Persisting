from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import pyarrow as pa
from dldb.doris.client import quote_ident

CATALOG_TABLE_NAME = "__dldb_information_schema"
DEFAULT_KEY_VARCHAR_LEN = 1024
DEFAULT_DORIS_BUCKETS = 16

DEFAULT_TABLE_PROPERTIES: Dict[str, str] = {
    "enable_unique_key_merge_on_write": "true",
    "compression": "ZSTD",
    "inverted_index_storage_format": "V2",
    "group_commit_interval_ms": "100",
    "group_commit_data_bytes": "67108864",
}

KNOWN_TABLE_INDEX_COLS: Dict[str, Tuple[str, ...]] = {
    "wt_landing": ("id", "sub_job_id", "session_id", "created_at", "source_updated_at"),
    "wt_serving": ("id", "session_id", "created_at", "serving_updated_at", "tags"),
    "wt_env_config": ("env_name", "env_id", "job_id", "group_id", "finished", "is_successed"),
    "wt_session_trajectory_metrics": ("job_id", "session_id"),
    "wt_category_trajectory_stats": ("dataset", "harness", "model", "task_type", "level"),
}


@dataclass(frozen=True)
class CreateTablePlan:
    table_name: str
    logical_schema: pa.Schema
    physical_columns: Tuple[str, ...]
    unique_keys: Tuple[str, ...]
    distribution_keys: Tuple[str, ...]
    buckets: int
    properties: Dict[str, str]
    ddl_sql: str


def _is_valid_key_arrow_type(pa_type: pa.DataType) -> bool:
    return not (
        pa.types.is_list(pa_type)
        or pa.types.is_large_list(pa_type)
        or pa.types.is_fixed_size_list(pa_type)
        or pa.types.is_float16(pa_type)
        or pa.types.is_float32(pa_type)
        or pa.types.is_float64(pa_type)
        or pa.types.is_struct(pa_type)
        or pa.types.is_map(pa_type)
        or pa.types.is_null(pa_type)
    )


def arrow_type_to_doris_sql(pa_type: pa.DataType, *, is_key: bool = False) -> str:
    if is_key and not _is_valid_key_arrow_type(pa_type):
        raise ValueError(f"Column type {pa_type} cannot be used in Doris UNIQUE KEY")
    if pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type):
        if is_key:
            return f"VARCHAR({DEFAULT_KEY_VARCHAR_LEN})"
        return "STRING"
    if pa.types.is_boolean(pa_type):
        return "BOOLEAN"
    if pa.types.is_int8(pa_type):
        return "TINYINT"
    if pa.types.is_int16(pa_type):
        return "SMALLINT"
    if pa.types.is_int32(pa_type) or pa.types.is_uint16(pa_type) or pa.types.is_uint8(pa_type):
        return "INT"
    if pa.types.is_int64(pa_type) or pa.types.is_uint32(pa_type):
        return "BIGINT"
    if pa.types.is_uint64(pa_type):
        return "LARGEINT"
    if pa.types.is_float16(pa_type) or pa.types.is_float32(pa_type):
        return "FLOAT"
    if pa.types.is_float64(pa_type):
        return "DOUBLE"
    if pa.types.is_date(pa_type):
        return "DATE"
    if pa.types.is_timestamp(pa_type):
        return "DATETIME(6)"
    if pa.types.is_binary(pa_type) or pa.types.is_large_binary(pa_type):
        if is_key:
            return f"VARCHAR({DEFAULT_KEY_VARCHAR_LEN})"
        return "STRING"
    if pa.types.is_list(pa_type) or pa.types.is_large_list(pa_type) or pa.types.is_fixed_size_list(pa_type):
        elem_sql = arrow_type_to_doris_sql(pa_type.value_type, is_key=False)
        return f"ARRAY<{elem_sql}>"
    raise ValueError(f"Unsupported PyArrow type for Doris DDL: {pa_type}")


def _normalize_key_list(
    raw_keys: Sequence[str],
    *,
    param_name: str,
    table_name: str,
    field_names: set[str],
) -> Tuple[str, ...]:
    if isinstance(raw_keys, (str, bytes)):
        raise TypeError(f"{param_name} must be a sequence of column names, not str")
    cols = [str(c).strip() for c in raw_keys if str(c).strip()]
    if not cols:
        raise ValueError(f"{param_name} cannot be empty for table {table_name!r}")
    if len(set(cols)) != len(cols):
        raise ValueError(f"{param_name} contains duplicate columns for table {table_name!r}: {cols!r}")
    for col in cols:
        if col not in field_names:
            raise ValueError(f"{param_name} column {col!r} not in schema of {table_name!r}")
    return tuple(cols)


def resolve_table_keys_and_buckets(
    table_name: str,
    schema: pa.Schema,
    *,
    unique_keys: Optional[Sequence[str]] = None,
    distribution_keys: Optional[Sequence[str]] = None,
    buckets: Optional[int] = None,
) -> Tuple[Tuple[str, ...], Tuple[str, ...], int]:
    field_names = set(schema.names)

    if unique_keys is not None:
        uk = _normalize_key_list(
            unique_keys,
            param_name="unique_keys",
            table_name=table_name,
            field_names=field_names,
        )
    elif "id" in field_names and _is_valid_key_arrow_type(schema.field("id").type):
        # Simple unpartitioned tables (such as ETL state tables) default to `id` when unique_keys is omitted.
        uk = ("id",)
    else:
        raise ValueError(
            f"Doris create_table({table_name!r}) requires explicit unique_keys when schema has no valid 'id' key column"
        )

    for col in uk:
        if not _is_valid_key_arrow_type(schema.field(col).type):
            raise ValueError(
                f"Unique key column {col!r} has unsupported Doris key type {schema.field(col).type}"
            )

    if distribution_keys is not None:
        dist_keys = _normalize_key_list(
            distribution_keys,
            param_name="distribution_keys",
            table_name=table_name,
            field_names=field_names,
        )
        uk_set = set(uk)
        non_uk = [c for c in dist_keys if c not in uk_set]
        if non_uk:
            raise ValueError(
                f"Doris UNIQUE KEY table distribution_keys {list(dist_keys)!r} must be a subset of unique_keys {list(uk)!r}; "
                f"invalid columns: {non_uk!r}"
            )
    else:
        dist_keys = uk

    if buckets is None:
        resolved_buckets = DEFAULT_DORIS_BUCKETS
    else:
        if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets <= 0:
            raise ValueError(f"buckets must be a positive integer, got {buckets!r}")
        resolved_buckets = int(buckets)

    return uk, dist_keys, resolved_buckets


def _merge_table_properties(properties: Optional[Mapping[str, str]]) -> Dict[str, str]:
    merged = dict(DEFAULT_TABLE_PROPERTIES)
    if properties is not None:
        for raw_k, raw_v in properties.items():
            key = str(raw_k).strip()
            val = str(raw_v).strip()
            if not key:
                raise ValueError("Table property key cannot be empty")
            if key == "enable_unique_key_merge_on_write" and val.lower() != "true":
                raise ValueError(
                    "Doris backend requires enable_unique_key_merge_on_write = 'true'"
                )
            merged[key] = val
    merged["enable_unique_key_merge_on_write"] = "true"
    return merged


def index_identifier_for_column(column: str) -> str:
    return f"{column}_idx"


def compile_create_table_plan(
    table_name: str,
    schema: pa.Schema,
    *,
    partition_column: Optional[str] = None,
    partition_type: Optional[str] = "VALUE",
    partitions: Optional[int] = -1,
    unique_keys: Optional[Sequence[str]] = None,
    distribution_keys: Optional[Sequence[str]] = None,
    buckets: Optional[int] = None,
    properties: Optional[Mapping[str, str]] = None,
) -> CreateTablePlan:
    if not table_name:
        raise ValueError("table_name cannot be empty")
    if schema is None or len(schema) == 0:
        raise ValueError("schema cannot be empty")

    part_col = (partition_column or "").strip()
    part_kind = (partition_type or "").strip().upper()
    if part_col or part_kind == "HASH" or (partitions is not None and int(partitions) > 0):
        raise ValueError(
            f"Doris create_table({table_name!r}) uses native unique_keys, distribution_keys, and buckets; "
            "logical partition_column / HASH partitions are not supported on Doris backend"
        )

    uk, dist_keys, resolved_buckets = resolve_table_keys_and_buckets(
        table_name,
        schema,
        unique_keys=unique_keys,
        distribution_keys=distribution_keys,
        buckets=buckets,
    )
    merged_props = _merge_table_properties(properties)

    # Doris UNIQUE KEY requires key columns to be the exact prefix of physical table columns and NOT NULL.
    key_set = set(uk)
    ordered_fields: List[pa.Field] = [schema.field(k) for k in uk]
    ordered_fields.extend(f for f in schema if f.name not in key_set)

    col_defs: List[str] = []
    physical_cols: List[str] = []
    for field in ordered_fields:
        is_key = field.name in key_set
        doris_type = arrow_type_to_doris_sql(field.type, is_key=is_key)
        null_sql = "NOT NULL" if (is_key or not field.nullable) else "NULL"
        col_defs.append(f"    {quote_ident(field.name)} {doris_type} {null_sql}")
        physical_cols.append(field.name)

    idx_defs: List[str] = []
    indexed_cols: set[str] = set()
    for col in KNOWN_TABLE_INDEX_COLS.get(table_name, ()):
        if col in schema.names and col not in indexed_cols:
            idx_name = quote_ident(index_identifier_for_column(col))
            idx_defs.append(f"    INDEX {idx_name} ({quote_ident(col)}) USING INVERTED")
            indexed_cols.add(col)

    body_lines = ",\n".join(col_defs + idx_defs)
    uk_sql = ", ".join(quote_ident(k) for k in uk)
    dist_sql = ", ".join(quote_ident(k) for k in dist_keys)
    props_lines = ",\n".join(
        f'    "{k.replace(chr(34), chr(92) + chr(34))}" = "{v.replace(chr(34), chr(92) + chr(34))}"'
        for k, v in merged_props.items()
    )

    ddl_sql = (
        f"CREATE TABLE {quote_ident(table_name)} (\n"
        f"{body_lines}\n"
        f") UNIQUE KEY({uk_sql})\n"
        f"DISTRIBUTED BY HASH({dist_sql}) BUCKETS {resolved_buckets}\n"
        f"PROPERTIES (\n"
        f"{props_lines}\n"
        f")"
    )

    return CreateTablePlan(
        table_name=table_name,
        logical_schema=schema,
        physical_columns=tuple(physical_cols),
        unique_keys=uk,
        distribution_keys=dist_keys,
        buckets=resolved_buckets,
        properties=merged_props,
        ddl_sql=ddl_sql,
    )
