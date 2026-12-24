from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pyarrow as pa
from dldb.doris.client import DorisClient, quote_ident
from dldb.doris.schema import CATALOG_TABLE_NAME, HIDDEN_BUCKET_COL
from dldb.utils import schema_from_string, schema_to_string

STRONG_META_HINT = (
    "/*+ SET_VAR(cloud_partition_version_cache_ttl_ms=0, "
    "cloud_table_version_cache_ttl_ms=0, enable_strong_consistency_read=true) */ "
)


@dataclass
class DorisSchemaRecord:
    table_name: str
    schema_str: str
    unique_keys: Tuple[str, ...]
    distribution_keys: Tuple[str, ...]
    buckets: int
    physical_columns: Tuple[str, ...]
    partition_column: str = ""
    partition_type: str = ""
    partitions: int = -1

    @property
    def schema(self) -> pa.Schema:
        return schema_from_string(self.schema_str)

    @property
    def is_partitioned(self) -> bool:
        return bool(self.partition_column)

    @property
    def has_dldb_bucket(self) -> bool:
        return bool(
            (self.partition_column and self.partition_type.upper() == "HASH")
            or (HIDDEN_BUCKET_COL in self.physical_columns)
        )


class _CatalogTableUpdateShim:
    """Compatibility shim for callers/tests calling session.schema_table.table.update(...)."""

    def __init__(self, catalog: "DorisCatalog") -> None:
        self._catalog = catalog

    def update(self, where: str, values: dict) -> None:
        from dldb.doris.dialect import build_doris_where_clause

        set_parts: List[str] = []
        params: List[object] = []
        for k, v in values.items():
            set_parts.append(f"{quote_ident(k)} = %s")
            params.append(v)
        where_sql = build_doris_where_clause(where)
        sql = f"UPDATE {quote_ident(CATALOG_TABLE_NAME)} SET {', '.join(set_parts)} WHERE {where_sql}"
        self._catalog.client.execute(sql, params)
        self._catalog.invalidate_cache()


class DorisCatalog:
    """Manages `__dldb_information_schema` inside Doris."""

    def __init__(self, client: DorisClient) -> None:
        self.client = client
        self._lock = threading.Lock()
        self._table_ensured = False
        self._records: Optional[Dict[str, DorisSchemaRecord]] = None
        self.table = _CatalogTableUpdateShim(self)

    def _ensure_catalog_table(self) -> None:
        if self._table_ensured:
            return
        with self._lock:
            if self._table_ensured:
                return
            self.client.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {quote_ident(CATALOG_TABLE_NAME)} (
                    `table_name` VARCHAR(256) NOT NULL,
                    `schema_str` STRING NOT NULL,
                    `partition_column` VARCHAR(256) NOT NULL,
                    `partition_type` VARCHAR(64) NOT NULL,
                    `partitions` INT NOT NULL,
                    `unique_keys_json` STRING NOT NULL,
                    `distribution_keys_json` STRING NULL,
                    `buckets` INT NULL,
                    `physical_columns_json` STRING NOT NULL
                ) UNIQUE KEY(`table_name`)
                DISTRIBUTED BY HASH(`table_name`) BUCKETS 1
                PROPERTIES (
                    "enable_unique_key_merge_on_write" = "true"
                )
                """
            )
            self._table_ensured = True

    def invalidate_cache(self) -> None:
        with self._lock:
            self._records = None

    def _load_records(self, *, strong: bool = True) -> Dict[str, DorisSchemaRecord]:
        self._ensure_catalog_table()
        hint = STRONG_META_HINT if strong else ""
        rows = self.client.query_dicts(
            f"SELECT {hint}`table_name`, `schema_str`, `partition_column`, "
            f"`partition_type`, `partitions`, `unique_keys_json`, "
            f"`distribution_keys_json`, `buckets`, `physical_columns_json` "
            f"FROM {quote_ident(CATALOG_TABLE_NAME)}"
        )

        records: Dict[str, DorisSchemaRecord] = {}
        for row in rows:
            tname = row["table_name"]
            uk = tuple(json.loads(row["unique_keys_json"]))
            dist_raw = row.get("distribution_keys_json")
            dist_keys = tuple(json.loads(dist_raw)) if dist_raw else uk
            buckets_val = int(row["buckets"]) if row.get("buckets") else 16
            records[tname] = DorisSchemaRecord(
                table_name=tname,
                schema_str=row["schema_str"],
                unique_keys=uk,
                distribution_keys=dist_keys,
                buckets=buckets_val,
                physical_columns=tuple(json.loads(row["physical_columns_json"])),
                partition_column=row.get("partition_column") or "",
                partition_type=row.get("partition_type") or "",
                partitions=int(row.get("partitions", -1)),
            )
        with self._lock:
            self._records = records
        return records

    def _get_cached_or_load(self) -> Dict[str, DorisSchemaRecord]:
        with self._lock:
            if self._records is not None:
                return dict(self._records)
        return self._load_records(strong=True)

    def exist(self, table_name: str) -> bool:
        records = self._get_cached_or_load()
        if table_name in records:
            return True
        records = self._load_records(strong=True)
        return table_name in records

    def get(self, table_name: str, *, refresh: bool = False) -> Optional[DorisSchemaRecord]:
        if not refresh:
            records = self._get_cached_or_load()
            rec = records.get(table_name)
            if rec is not None:
                return rec
        records = self._load_records(strong=True)
        return records.get(table_name)

    def list_tables(self) -> List[str]:
        records = self._load_records(strong=True)
        return sorted(name for name in records.keys() if name != CATALOG_TABLE_NAME)

    def upsert_record(
        self,
        *,
        table_name: str,
        schema: pa.Schema,
        unique_keys: Sequence[str],
        distribution_keys: Sequence[str],
        buckets: int,
        physical_columns: Sequence[str],
        partition_column: str = "",
        partition_type: str = "",
        partitions: int = -1,
    ) -> DorisSchemaRecord:
        self._ensure_catalog_table()
        norm_col = (partition_column or "").strip()
        norm_type = (partition_type or "").strip().upper() if norm_col else ""
        norm_parts = int(partitions) if (norm_col and norm_type == "HASH") else -1

        schema_str = schema_to_string(schema)
        uk_tuple = tuple(unique_keys)
        dist_tuple = tuple(distribution_keys)
        phys_tuple = tuple(physical_columns)

        self.client.execute(
            f"INSERT INTO {quote_ident(CATALOG_TABLE_NAME)} "
            f"(`table_name`, `schema_str`, `partition_column`, `partition_type`, "
            f"`partitions`, `unique_keys_json`, `distribution_keys_json`, `buckets`, "
            f"`physical_columns_json`) "
            f"VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                table_name,
                schema_str,
                norm_col,
                norm_type,
                norm_parts,
                json.dumps(list(uk_tuple)),
                json.dumps(list(dist_tuple)),
                int(buckets),
                json.dumps(list(phys_tuple)),
            ),
        )

        rec = DorisSchemaRecord(
            table_name=table_name,
            schema_str=schema_str,
            unique_keys=uk_tuple,
            distribution_keys=dist_tuple,
            buckets=int(buckets),
            physical_columns=phys_tuple,
            partition_column=norm_col,
            partition_type=norm_type,
            partitions=norm_parts,
        )
        with self._lock:
            if self._records is None:
                self._records = {}
            self._records[table_name] = rec
        return rec

    def update_schema(
        self,
        table_name: str,
        new_schema: pa.Schema,
        new_physical_columns: Sequence[str],
    ) -> DorisSchemaRecord:
        rec = self.get(table_name, refresh=True)
        if rec is None:
            raise ValueError(f"Table '{table_name}' not exist")
        return self.upsert_record(
            table_name=table_name,
            schema=new_schema,
            unique_keys=rec.unique_keys,
            distribution_keys=rec.distribution_keys,
            buckets=rec.buckets,
            physical_columns=new_physical_columns,
            partition_column=rec.partition_column,
            partition_type=rec.partition_type,
            partitions=rec.partitions,
        )

    def drop(self, table_name: str) -> None:
        self._ensure_catalog_table()
        self.client.execute(
            f"DELETE FROM {quote_ident(CATALOG_TABLE_NAME)} WHERE `table_name` = %s",
            (table_name,),
        )
        with self._lock:
            if self._records is not None:
                self._records.pop(table_name, None)
