from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import pyarrow as pa
from dldb.doris.client import quote_ident

HIDDEN_BUCKET_COL = "__dldb_bucket"
CATALOG_TABLE_NAME = "__dldb_information_schema"
DEFAULT_KEY_VARCHAR_LEN = 1024
DEFAULT_DORIS_BUCKETS = 16
MAX_INFERRED_HASH_BUCKETS = 64

DEFAULT_KEYS_TYPE = "UNIQUE"
SUPPORTED_KEYS_TYPES = frozenset({"UNIQUE", "DUPLICATE", "AGGREGATE"})

DEFAULT_TABLE_PROPERTIES: Dict[str, str] = {
    "compression": "ZSTD",
    "inverted_index_storage_format": "V2",
    "group_commit_interval_ms": "100",
    "group_commit_data_bytes": "67108864",
}

DEFAULT_UNIQUE_MOW_PROPERTY: Dict[str, str] = {
    "enable_unique_key_merge_on_write": "true",
}


@dataclass(frozen=True)
class TableProfile:
    unique_keys: Tuple[str, ...]
    distribution_keys: Tuple[str, ...]
    buckets: int
    inverted_index_cols: Tuple[str, ...] = ()


KNOWN_TABLE_PROFILES: Dict[str, TableProfile] = {
    "wt_landing": TableProfile(
        unique_keys=("job_id", "id"),
        distribution_keys=("job_id", "id"),
        buckets=64,
        inverted_index_cols=("id", "sub_job_id", "session_id", "created_at", "source_updated_at"),
    ),
    "wt_serving": TableProfile(
        unique_keys=("job_id", "id"),
        distribution_keys=("job_id", "id"),
        buckets=64,
        inverted_index_cols=("id", "session_id", "created_at", "serving_updated_at", "tags"),
    ),
    "wt_env_config": TableProfile(
        unique_keys=("env_id",),
        distribution_keys=("env_id",),
        buckets=16,
        inverted_index_cols=("env_name", "env_id", "job_id", "group_id", "finished", "is_successed"),
    ),
    "wt_session_trajectory_metrics": TableProfile(
        unique_keys=("job_id", "session_id"),
        distribution_keys=("job_id",),
        buckets=32,
        inverted_index_cols=("job_id", "session_id"),
    ),
    "wt_category_trajectory_stats": TableProfile(
        unique_keys=("dataset", "harness", "model", "task_type", "level"),
        distribution_keys=("dataset", "harness", "model", "task_type", "level"),
        buckets=8,
        inverted_index_cols=("dataset", "harness", "model", "task_type", "level"),
    ),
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
    partition_column: str = ""
    partition_type: str = ""
    partitions: int = -1
    has_dldb_bucket: bool = False
    keys_type: str = DEFAULT_KEYS_TYPE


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
        raise ValueError(f"Column type {pa_type} cannot be used in Doris key")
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
    if (
        pa.types.is_list(pa_type)
        or pa.types.is_large_list(pa_type)
        or pa.types.is_fixed_size_list(pa_type)
    ):
        elem_sql = arrow_type_to_doris_sql(pa_type.value_type, is_key=False)
        return f"ARRAY<{elem_sql}>"
    raise ValueError(f"Unsupported PyArrow type for Doris DDL: {pa_type}")


def normalize_keys_type(keys_type: Optional[str]) -> str:
    if keys_type is None or str(keys_type).strip() == "":
        return DEFAULT_KEYS_TYPE
    raw = str(keys_type).strip().upper().replace("-", " ").replace("_", " ")
    raw = " ".join(raw.split())
    if raw.endswith(" KEY"):
        raw = raw[: -len(" KEY")].strip()
    if raw not in SUPPORTED_KEYS_TYPES:
        raise ValueError(
            f"Unsupported keys_type={keys_type!r}; expected one of {sorted(SUPPORTED_KEYS_TYPES)}"
        )
    return raw


def _normalize_key_list(
    raw_keys: Sequence[str],
    *,
    param_name: str,
    table_name: str,
    schema: pa.Schema,
) -> Tuple[str, ...]:
    if isinstance(raw_keys, (str, bytes)):
        raise TypeError(f"{param_name} must be a sequence of column names, not str")
    field_names = set(schema.names)
    cols = [str(c).strip() for c in raw_keys if str(c).strip()]
    if not cols:
        raise ValueError(f"{param_name} cannot be empty for table {table_name!r}")
    if len(set(cols)) != len(cols):
        raise ValueError(f"{param_name} contains duplicate columns for table {table_name!r}: {cols!r}")
    for col in cols:
        if col not in field_names:
            raise ValueError(f"{param_name} column {col!r} not in schema of {table_name!r}")
        if not _is_valid_key_arrow_type(schema.field(col).type):
            raise ValueError(
                f"{param_name} column {col!r} has unsupported Doris key type {schema.field(col).type}"
            )
    return tuple(cols)


def resolve_table_keys_and_buckets(
    table_name: str,
    schema: pa.Schema,
    *,
    partition_column: Optional[str] = None,
    partition_type: str = "",
    partitions: int = -1,
    unique_keys: Optional[Sequence[str]] = None,
    distribution_keys: Optional[Sequence[str]] = None,
    buckets: Optional[int] = None,
    keys_type: str = DEFAULT_KEYS_TYPE,
) -> Tuple[Tuple[str, ...], Tuple[str, ...], int]:
    field_names = set(schema.names)
    profile = KNOWN_TABLE_PROFILES.get(table_name)
    profile_usable = profile is not None and all(k in field_names for k in profile.unique_keys)

    if unique_keys is not None:
        uk = _normalize_key_list(
            unique_keys,
            param_name="unique_keys",
            table_name=table_name,
            schema=schema,
        )
    elif profile_usable:
        assert profile is not None
        uk = profile.unique_keys
    elif partition_column:
        # Legacy HASH / VALUE compatibility mode when caller did not pass explicit unique_keys.
        if (
            partition_column != "id"
            and "id" in field_names
            and _is_valid_key_arrow_type(schema.field(partition_column).type)
            and _is_valid_key_arrow_type(schema.field("id").type)
        ):
            uk = (partition_column, "id")
        elif "id" in field_names and _is_valid_key_arrow_type(schema.field("id").type):
            uk = ("id",)
        elif _is_valid_key_arrow_type(schema.field(partition_column).type):
            uk = (partition_column,)
        else:
            candidates = [f.name for f in schema if _is_valid_key_arrow_type(f.type)]
            if not candidates:
                raise ValueError(f"Cannot infer a valid Doris key column from schema: {schema}")
            uk = (candidates[0],)
    elif "id" in field_names and _is_valid_key_arrow_type(schema.field("id").type):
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
            schema=schema,
        )
        if keys_type in {"UNIQUE", "AGGREGATE"}:
            uk_set = set(uk)
            non_uk = [c for c in dist_keys if c not in uk_set]
            if non_uk:
                raise ValueError(
                    f"Doris {keys_type} KEY table distribution_keys {list(dist_keys)!r} must be a subset of "
                    f"unique_keys {list(uk)!r}; invalid columns: {non_uk!r}"
                )
    elif unique_keys is None and profile_usable:
        assert profile is not None
        dist_keys = profile.distribution_keys
    else:
        dist_keys = uk

    if buckets is not None:
        if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets <= 0:
            raise ValueError(f"buckets must be a positive integer, got {buckets!r}")
        resolved_buckets = int(buckets)
    elif unique_keys is None and profile_usable:
        assert profile is not None
        resolved_buckets = profile.buckets
    elif partition_type == "HASH" and partitions > 0:
        resolved_buckets = max(1, min(MAX_INFERRED_HASH_BUCKETS, int(partitions)))
    else:
        resolved_buckets = DEFAULT_DORIS_BUCKETS

    return uk, dist_keys, resolved_buckets


def _merge_table_properties(
    properties: Optional[Mapping[str, str]],
    *,
    keys_type: str = DEFAULT_KEYS_TYPE,
) -> Dict[str, str]:
    merged = dict(DEFAULT_TABLE_PROPERTIES)
    if keys_type == "UNIQUE":
        merged.update(DEFAULT_UNIQUE_MOW_PROPERTY)
    if properties is not None:
        for raw_k, raw_v in properties.items():
            if not isinstance(raw_k, str) or not raw_k.strip():
                raise ValueError(f"Invalid table property key: {raw_k!r}")
            if raw_v is None:
                raise ValueError(f"Table property {raw_k!r} value cannot be None")
            merged[raw_k.strip()] = str(raw_v).strip()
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
    keys_type: Optional[str] = None,
) -> CreateTablePlan:
    if not table_name:
        raise ValueError("table_name cannot be empty")
    if schema is None or len(schema) == 0:
        raise ValueError("schema cannot be empty")

    resolved_keys_type = normalize_keys_type(keys_type)
    raw_part_col = (partition_column or "").strip()
    raw_part_type = (partition_type or "").strip().upper()

    if not raw_part_col:
        if raw_part_type == "HASH" or (partitions is not None and int(partitions) > 0):
            raise ValueError(
                f"HASH partitioning on table {table_name!r} requires a non-empty partition_column"
            )
        part_col: Optional[str] = None
        part_kind = ""
        norm_partitions = -1
        has_dldb_bucket = False
    else:
        if raw_part_col not in schema.names:
            raise ValueError(
                f"Partition column {raw_part_col!r} missing from schema of {table_name!r}"
            )
        part_col = raw_part_col
        part_kind = raw_part_type or "VALUE"
        if part_kind not in {"HASH", "VALUE"}:
            raise ValueError(
                f"Unsupported partition_type={partition_type!r} on {table_name!r}; expected 'HASH' or 'VALUE'"
            )
        if part_kind == "HASH":
            if partitions is None or int(partitions) <= 0:
                raise ValueError(
                    f"HASH table {table_name!r} requires partitions > 0, got {partitions!r}"
                )
            norm_partitions = int(partitions)
            has_dldb_bucket = True
        else:
            norm_partitions = -1
            has_dldb_bucket = False

    uk, dist_keys, resolved_buckets = resolve_table_keys_and_buckets(
        table_name,
        schema,
        partition_column=part_col,
        partition_type=part_kind,
        partitions=norm_partitions,
        unique_keys=unique_keys,
        distribution_keys=distribution_keys,
        buckets=buckets,
        keys_type=resolved_keys_type,
    )
    merged_props = _merge_table_properties(properties, keys_type=resolved_keys_type)

    # Doris key columns must form the exact prefix of physical table columns.
    key_set = set(uk)
    ordered_fields: List[pa.Field] = [schema.field(k) for k in uk]
    ordered_fields.extend(f for f in schema if f.name not in key_set)

    col_defs: List[str] = []
    physical_cols: List[str] = []
    for field in ordered_fields:
        is_key = field.name in key_set
        doris_type = arrow_type_to_doris_sql(field.type, is_key=is_key)
        if resolved_keys_type == "UNIQUE" and is_key:
            null_sql = "NOT NULL"
        else:
            null_sql = "NULL" if field.nullable else "NOT NULL"
        agg_sql = " REPLACE" if (resolved_keys_type == "AGGREGATE" and not is_key) else ""
        col_defs.append(f"    {quote_ident(field.name)} {doris_type}{agg_sql} {null_sql}")
        physical_cols.append(field.name)

    if has_dldb_bucket:
        bucket_agg = " REPLACE" if resolved_keys_type == "AGGREGATE" else ""
        col_defs.append(
            f'    {quote_ident(HIDDEN_BUCKET_COL)} SMALLINT{bucket_agg} NOT NULL DEFAULT "0"'
        )
        physical_cols.append(HIDDEN_BUCKET_COL)

    idx_defs: List[str] = []
    indexed_cols: set[str] = set()
    profile = KNOWN_TABLE_PROFILES.get(table_name)
    if profile is not None:
        for col in profile.inverted_index_cols:
            if col in schema.names and col not in indexed_cols:
                idx_name = quote_ident(index_identifier_for_column(col))
                idx_defs.append(f"    INDEX {idx_name} ({quote_ident(col)}) USING INVERTED")
                indexed_cols.add(col)

    body_lines = ",\n".join(col_defs + idx_defs)
    uk_sql = ", ".join(quote_ident(k) for k in uk)
    dist_sql = ", ".join(quote_ident(k) for k in dist_keys)
    prop_lines = ",\n".join(f'    "{k}" = "{v}"' for k, v in merged_props.items())
    key_clause = f"{resolved_keys_type} KEY({uk_sql})"

    ddl_sql = (
        f"CREATE TABLE {quote_ident(table_name)} (\n"
        f"{body_lines}\n"
        f") {key_clause}\n"
        f"DISTRIBUTED BY HASH({dist_sql}) BUCKETS {resolved_buckets}\n"
        f"PROPERTIES (\n"
        f"{prop_lines}\n"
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
        partition_column=part_col or "",
        partition_type=part_kind,
        partitions=norm_partitions,
        has_dldb_bucket=has_dldb_bucket,
        keys_type=resolved_keys_type,
    )
