from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import pandas as pd
import pyarrow as pa
from dldb.doris.catalog import DorisCatalog, DorisSchemaRecord
from dldb.doris.client import DorisClient, quote_ident
from dldb.doris.config import DorisConnectionConfig, DorisEndpointRouter
from dldb.doris.dialect import transpile_predicate_to_doris
from dldb.doris.dml import (
    ensure_partition_allowed,
    execute_add,
    execute_add_from_table,
    execute_delete,
    execute_update,
    execute_upsert,
)
from dldb.doris.export import execute_export_parquet
from dldb.doris.maintenance import (
    DorisCleanupStats,
    build_debug_snapshot,
    execute_create_fts_index,
    execute_create_scalar_index,
    execute_fts_search,
    execute_list_index_coverage,
    execute_partition_status,
    list_user_indices,
    query_table_visible_version,
)
from dldb.doris.reader import DorisLogicalTable, execute_count_rows, execute_filter
from dldb.doris.schema import arrow_type_to_doris_sql, compile_create_table_plan
from dldb.doris.snapshot import SessionSnapshotCache
from dldb.doris.stream_load import DorisStreamLoader
from dldb.instrumentation import run_debug_step
from dldb.metrics import MetricsCollector
from dldb.session import DEFAULT_COMPACT_BATCH_SIZE, SessionBase
from dldb.table import IndexCoverage, PartitionStatus


class _DBConnListTablesShim:
    """Compatibility shim for callers inspecting `session.db_conn.list_tables()`."""

    def __init__(self, catalog: DorisCatalog) -> None:
        self._catalog = catalog

    def list_tables(self):
        class _Result:
            def __init__(self, tables: List[str]) -> None:
                self.tables = tables

        return _Result(self._catalog.list_tables())


class DorisSession(SessionBase):
    """Apache Doris 4.1.5 Cloud-backed implementation of SessionBase."""

    def __init__(
        self,
        doris_config: DorisConnectionConfig,
        *,
        raw_db_name: str = "",
        auto_create_db: bool = True,
        _lazy_connect: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.doris_config = doris_config
        self.raw_db_name = raw_db_name or doris_config.database
        self.endpoint_router = DorisEndpointRouter(doris_config)
        self.client = DorisClient(
            doris_config,
            auto_create_db=auto_create_db,
            lazy=_lazy_connect,
            endpoint_router=self.endpoint_router,
        )
        self.stream_loader = DorisStreamLoader(
            doris_config,
            endpoint_router=self.endpoint_router,
        )
        self.schema_table = DorisCatalog(self.client)
        self.db_conn = _DBConnListTablesShim(self.schema_table)
        self._snapshot_cache = SessionSnapshotCache()
        self.tables: dict[str, DorisLogicalTable] = {}
        self.last_call: Optional[dict] = None
        self.last_calls = deque(maxlen=self.config.last_calls_maxlen)
        self._metrics: Optional[MetricsCollector] = (
            MetricsCollector() if self.config.model == "metrics" else None
        )

    def _maybe_df_bytes(self, df: Any) -> Optional[int]:
        try:
            if isinstance(df, pd.DataFrame):
                return int(df.memory_usage(deep=True).sum())
        except Exception:
            return None
        return None

    def _rows_bytes_from_result(
        self, api: str, result: Any, *, datas: Optional[pd.DataFrame] = None
    ) -> tuple[Optional[int], Optional[int]]:
        if api in {"add", "upsert"} and datas is not None:
            rows = int(len(datas))
            bytes_ = self._maybe_df_bytes(datas)
            return rows, bytes_
        if isinstance(result, pd.DataFrame):
            rows = int(len(result))
            bytes_ = self._maybe_df_bytes(result)
            return rows, bytes_
        return None, None

    def _record_call(self, timing: dict) -> None:
        self.last_call = timing
        self.last_calls.append(timing)
        if self._metrics is not None:
            self._metrics.record(timing)

    def _require_record(self, table_name: str) -> DorisSchemaRecord:
        assert table_name, "table_name is required"
        rec = self.schema_table.get(table_name)
        assert rec is not None, f"{table_name} not exist"
        return rec

    def _get_table(self, table_name: str, partition=None) -> DorisLogicalTable:
        rec = self._require_record(table_name)
        ensure_partition_allowed(rec, partition, "_get_table", error_cls=ValueError)
        cached = self.tables.get(table_name)
        if cached is not None:
            return cached
        tbl = DorisLogicalTable(self, rec)
        self.tables[table_name] = tbl
        return tbl

    def create_table(
        self,
        table_name: str,
        schema: pa.Schema,
        mode: str = "create",
        partition_column: Optional[str] = None,
        partition_type: str = "VALUE",
        partitions: int = -1,
        *,
        keys_type: Optional[str] = None,
        unique_keys: Optional[Sequence[str]] = None,
        distribution_keys: Optional[Sequence[str]] = None,
        buckets: Optional[int] = None,
        properties: Optional[Mapping[str, str]] = None,
    ):
        assert table_name, "Table name cannot be empty"
        assert schema is not None, "Schema cannot be None"
        assert mode in ("create", "overwrite"), "Mode must be one of 'create', 'overwrite'"

        plan = compile_create_table_plan(
            table_name=table_name,
            schema=schema,
            partition_column=partition_column,
            partition_type=partition_type,
            partitions=partitions,
            unique_keys=unique_keys,
            distribution_keys=distribution_keys,
            buckets=buckets,
            properties=properties,
            keys_type=keys_type,
        )

        exists_in_catalog = self.schema_table.exist(table_name)
        exists_physically = self.client.table_exists_physical(table_name)
        if mode == "create":
            if exists_in_catalog or exists_physically:
                raise ValueError(f"Table '{table_name}' already exists")
        else:
            if exists_in_catalog or exists_physically:
                self.stream_loader.clear_pending(table_name)
                self.client.execute(f"DROP TABLE IF EXISTS {quote_ident(table_name)} FORCE")
                self.tables.pop(table_name, None)
                self._snapshot_cache.invalidate_table(table_name)
                if exists_in_catalog:
                    self.schema_table.drop(table_name)

        self.client.execute(plan.ddl_sql)
        rec = self.schema_table.upsert_record(
            table_name=table_name,
            schema=schema,
            unique_keys=plan.unique_keys,
            distribution_keys=plan.distribution_keys,
            buckets=plan.buckets,
            physical_columns=plan.physical_columns,
            partition_column=plan.partition_column,
            partition_type=plan.partition_type,
            partitions=plan.partitions,
        )
        self.tables[table_name] = DorisLogicalTable(self, rec)

    def drop_table(self, table_name: str, partition=None):
        rec = self._require_record(table_name)
        if partition is not None:
            ensure_partition_allowed(rec, partition, "drop_table", error_cls=ValueError)
            self.stream_loader.flush_pending(table_name)
            execute_delete(client=self.client, rec=rec, where="1 = 1", partition=partition)
            self._snapshot_cache.invalidate_table(table_name)
            return

        self._snapshot_cache.invalidate_table(table_name)
        self.stream_loader.clear_pending(table_name)
        self.client.execute(f"DROP TABLE IF EXISTS {quote_ident(table_name)} FORCE")
        self.tables.pop(table_name, None)
        self.schema_table.drop(table_name)

    def table_exists(self, table_name: str) -> bool:
        return self.schema_table.exist(table_name)

    def list_tables(self) -> List[str]:
        return self.schema_table.list_tables()

    def get_schema(self, table_name: str) -> pa.Schema:
        rec = self.schema_table.get(table_name)
        if rec is None:
            raise ValueError(f"Table '{table_name}' not exist")
        return rec.schema

    def schema(self, table_name: str) -> pa.Schema:
        return self._require_record(table_name).schema

    def add_columns(
        self,
        table_name: str,
        transforms: Union[Dict[str, str], pa.Field, List[pa.Field], pa.Schema],
    ):
        assert table_name, "table_name is required"
        assert transforms is not None, "transforms is required"
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        cur_schema = rec.schema
        existing_names = set(cur_schema.names)
        new_fields: List[pa.Field] = []
        new_phys = list(rec.physical_columns)

        if isinstance(transforms, pa.Field):
            fields_to_add = [transforms]
        elif isinstance(transforms, pa.Schema):
            fields_to_add = list(transforms)
        elif isinstance(transforms, list):
            fields_to_add = list(transforms)
        elif isinstance(transforms, dict):
            fields_to_add = []
            for col_name, expr_str in transforms.items():
                if col_name in existing_names:
                    raise ValueError(f"Column {col_name!r} already exists in {table_name!r}")
                doris_expr = transpile_predicate_to_doris(expr_str)
                inferred_pa_type: pa.DataType = pa.string()
                arrow_probe = self.client.query_arrow(
                    f"SELECT ({doris_expr}) AS {quote_ident(col_name)} "
                    f"FROM {quote_ident(table_name)} LIMIT 0"
                )
                if arrow_probe is not None and len(arrow_probe.schema) == 1:
                    inferred_pa_type = arrow_probe.schema[0].type
                doris_type = arrow_type_to_doris_sql(inferred_pa_type, is_key=False)
                self.client.execute(
                    f"ALTER TABLE {quote_ident(table_name)} "
                    f"ADD COLUMN {quote_ident(col_name)} {doris_type} NULL"
                )
                self.client.execute(
                    f"UPDATE {quote_ident(table_name)} SET {quote_ident(col_name)} = {doris_expr} "
                    f"WHERE {quote_ident(rec.unique_keys[0])} IS NOT NULL"
                )
                new_fields.append(pa.field(col_name, inferred_pa_type, nullable=True))
                new_phys.append(col_name)
                existing_names.add(col_name)
        else:
            raise TypeError(f"Unsupported transforms type: {type(transforms)}")

        for field in fields_to_add:
            if field.name in existing_names:
                raise ValueError(f"Column {field.name!r} already exists in {table_name!r}")
            nullable_field = field.with_nullable(True)
            doris_type = arrow_type_to_doris_sql(nullable_field.type, is_key=False)
            self.client.execute(
                f"ALTER TABLE {quote_ident(table_name)} "
                f"ADD COLUMN {quote_ident(nullable_field.name)} {doris_type} NULL"
            )
            new_fields.append(nullable_field)
            new_phys.append(nullable_field.name)
            existing_names.add(nullable_field.name)

        updated_schema = pa.schema(list(cur_schema) + new_fields)
        updated_rec = self.schema_table.update_schema(table_name, updated_schema, new_phys)
        self.tables[table_name] = DorisLogicalTable(self, updated_rec)
        self._snapshot_cache.invalidate_table(table_name)

    def add(self, table_name: str, datas: Union[pd.DataFrame, pa.Table], partition=None):
        rec = self._require_record(table_name)
        execute_add(
            client=self.client,
            catalog=self.schema_table,
            stream_loader=self.stream_loader,
            rec=rec,
            datas=datas,
            partition=partition,
        )
        self._snapshot_cache.invalidate_table(table_name)

    def add_from_table(self, table_name: str, source_table_name: str, partition):
        assert table_name, "table_name is required"
        assert source_table_name, "source_table_name is required"
        source_rec = self._require_record(source_table_name)
        dest_rec = self._require_record(table_name)
        execute_add_from_table(
            client=self.client,
            catalog=self.schema_table,
            stream_loader=self.stream_loader,
            dest_rec=dest_rec,
            source_rec=source_rec,
            partition=partition,
        )
        self._snapshot_cache.invalidate_table(table_name)

    def upsert(
        self,
        table_name: str,
        columns: List[str],
        datas: Union[pd.DataFrame, pa.Table],
        partition=None,
        *,
        insert_missing: bool = True,
        use_native_merge_insert: bool = False,
    ):
        _ = use_native_merge_insert
        assert table_name, "table_name is required"
        assert columns and len(columns) > 0, "columns is required"
        assert datas is not None and len(datas) > 0, "datas is required"
        rec = self._require_record(table_name)
        execute_upsert(
            client=self.client,
            catalog=self.schema_table,
            stream_loader=self.stream_loader,
            rec=rec,
            columns=columns,
            datas=datas,
            partition=partition,
            insert_missing=insert_missing,
        )
        self._snapshot_cache.invalidate_table(table_name)

    def update(self, table_name: str, where: str, values: dict, partition=None):
        assert table_name, "table_name is required"
        assert where, "where is required"
        assert values, "values is required"
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        execute_update(
            client=self.client,
            rec=rec,
            where=where,
            values=values,
            partition=partition,
        )
        self._snapshot_cache.invalidate_table(table_name)

    def delete(self, table_name: str, where: str, partition=None):
        assert table_name, "table_name is required"
        assert where, "where is required"
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        execute_delete(
            client=self.client,
            rec=rec,
            where=where,
            partition=partition,
        )
        self._snapshot_cache.invalidate_table(table_name)

    def count_rows(self, table_name: str, partition=None) -> int:
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        return execute_count_rows(
            client=self.client,
            catalog=self.schema_table,
            rec=rec,
            partition=partition,
        )

    def filter(
        self,
        table_name: str,
        query: str,
        limit: int = None,
        columns: List[str] = None,
        offset: int = None,
        *,
        partitions: list = None,
        partition_cond: str = None,
        order_by: Union[str, Sequence[str]] = None,
        ascending: Union[bool, Sequence[bool]] = True,
        checkout_latest: bool = False,
    ) -> pd.DataFrame:
        rec = self._require_record(table_name)
        return execute_filter(
            client=self.client,
            catalog=self.schema_table,
            snapshot_cache=self._snapshot_cache,
            rec=rec,
            query=query,
            limit=limit,
            columns=columns,
            offset=offset,
            partitions=partitions,
            partition_cond=partition_cond,
            order_by=order_by,
            ascending=ascending,
            checkout_latest=checkout_latest,
            stream_loader=self.stream_loader,
        )

    def _debug_version(self, table_name: str, partition=None) -> Optional[int]:
        rec = self.schema_table.get(table_name)
        if rec is None or (not rec.is_partitioned and partition is not None):
            return None
        self.stream_loader.flush_pending(table_name)
        return query_table_visible_version(self.client, rec.table_name)

    def _debug_snapshot(self, table_name: str, partition=None):
        rec = self.schema_table.get(table_name)
        if rec is None:
            return None, None
        self.stream_loader.flush_pending(table_name)
        return build_debug_snapshot(
            client=self.client,
            catalog=self.schema_table,
            stream_loader=self.stream_loader,
            rec=rec,
            partition=partition,
        )

    def create_scalar_index(
        self,
        table_name: str,
        column: str,
        *,
        partition=None,
        index_type: str = "BTREE",
        wait_timeout: Optional[timedelta] = None,
    ):
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        execute_create_scalar_index(
            client=self.client,
            rec=rec,
            column=column,
            partition=partition,
            index_type=index_type,
            wait_timeout=wait_timeout,
        )

    def create_fts_index(
        self, table_name: str, column: str, *, partition=None, wait: bool = True, **kwargs
    ):
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        execute_create_fts_index(
            client=self.client,
            rec=rec,
            column=column,
            partition=partition,
            wait=wait,
            **kwargs,
        )

    def fts_search(
        self,
        table_name: str,
        query: str,
        *,
        where: str = None,
        limit: int = None,
        columns: List[str] = None,
        partition=None,
        checkout_latest: bool = False,
        **lance_kwargs,
    ) -> pd.DataFrame:
        _ = lance_kwargs
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        return execute_fts_search(
            client=self.client,
            rec=rec,
            query=query,
            where=where,
            limit=limit,
            columns=columns,
            partition=partition,
            checkout_latest=checkout_latest,
        )

    def list_indices(self, table_name: str, partition=None):
        rec = self._require_record(table_name)
        ensure_partition_allowed(rec, partition, "list_indices", error_cls=ValueError)
        return list_user_indices(self.client, rec.table_name)

    def list_index_coverage(
        self,
        table_name: str,
        *,
        partition=None,
        index_name: Optional[str] = None,
    ) -> list[IndexCoverage]:
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        return execute_list_index_coverage(
            client=self.client,
            catalog=self.schema_table,
            rec=rec,
            partition=partition,
            index_name=index_name,
        )

    def has_unindexed(
        self,
        table_name: str,
        *,
        partition=None,
        index_name: Optional[str] = None,
    ) -> bool:
        cov = self.list_index_coverage(
            table_name, partition=partition, index_name=index_name
        )
        return any(not c.fully_indexed for c in cov)

    def partition_status(self, table_name: str, *, partition=None) -> PartitionStatus:
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        return execute_partition_status(
            client=self.client,
            catalog=self.schema_table,
            stream_loader=self.stream_loader,
            rec=rec,
            partition=partition,
        )

    def compact_files(
        self,
        table_name: str,
        *,
        partition=None,
        batch_size: Optional[int] = DEFAULT_COMPACT_BATCH_SIZE,
        max_source_fragments: Optional[int] = None,
        **kwargs,
    ):
        _ = (batch_size, max_source_fragments, kwargs)
        rec = self._require_record(table_name)
        ensure_partition_allowed(rec, partition, "compact_files", error_cls=ValueError)
        return None

    def cleanup_old_versions(
        self,
        table_name: str,
        *,
        partition=None,
        cleanup_older_than: Optional[timedelta] = None,
        delete_unverified: bool = False,
    ):
        _ = (cleanup_older_than, delete_unverified)
        rec = self._require_record(table_name)
        ensure_partition_allowed(rec, partition, "cleanup_old_versions", error_cls=ValueError)
        return DorisCleanupStats(old_versions=0, bytes_removed=0)

    def optimize_indices(
        self,
        table_name: str,
        *,
        partition=None,
        retrain: bool = False,
        num_indices_to_merge: Optional[int] = None,
        index_names: Optional[List[str]] = None,
        max_unindexed_rows: Optional[int] = None,
        max_unindexed_ratio: Optional[float] = None,
    ) -> None:
        _ = (
            retrain,
            num_indices_to_merge,
            index_names,
            max_unindexed_rows,
            max_unindexed_ratio,
        )
        rec = self._require_record(table_name)
        ensure_partition_allowed(rec, partition, "optimize_indices", error_cls=ValueError)
        return None

    def optimize(
        self,
        table_name: str,
        *,
        partition=None,
        cleanup_older_than: Optional[timedelta] = None,
        delete_unverified: bool = False,
        retrain: bool = False,
        batch_size: Optional[int] = DEFAULT_COMPACT_BATCH_SIZE,
        max_source_fragments: Optional[int] = None,
        max_unindexed_rows: Optional[int] = None,
        max_unindexed_ratio: Optional[float] = None,
    ):
        rec = self._require_record(table_name)
        ensure_partition_allowed(rec, partition, "optimize", error_cls=ValueError)
        run_debug_step(
            "compact_files",
            lambda: self.compact_files(
                table_name,
                partition=partition,
                batch_size=batch_size,
                max_source_fragments=max_source_fragments,
            ),
        )
        run_debug_step(
            "cleanup_old_versions",
            lambda: self.cleanup_old_versions(
                table_name,
                partition=partition,
                cleanup_older_than=cleanup_older_than,
                delete_unverified=delete_unverified,
            ),
        )
        run_debug_step(
            "optimize_indices",
            lambda: self.optimize_indices(
                table_name,
                partition=partition,
                retrain=retrain,
                max_unindexed_rows=max_unindexed_rows,
                max_unindexed_ratio=max_unindexed_ratio,
            ),
        )
        return None

    def export_parquet(
        self,
        table_name: str,
        output_path: str,
        *,
        query: str = "1 = 1",
        columns: Optional[Sequence[str]] = None,
        partitions: Optional[Sequence[Any]] = None,
        partition_cond: Optional[str] = None,
        order_by: Optional[Union[str, Sequence[str]]] = None,
        ascending: Union[bool, Sequence[bool]] = True,
        checkout_latest: bool = False,
        max_rows_per_file: int = 100_000,
        compression: str = "zstd",
        s3_properties: Optional[Dict[str, str]] = None,
    ):
        rec = self._require_record(table_name)
        self.stream_loader.flush_pending(table_name)
        return execute_export_parquet(
            client=self.client,
            rec=rec,
            output_path=output_path,
            query=query,
            columns=columns,
            partitions=partitions,
            partition_cond=partition_cond,
            order_by=order_by,
            ascending=ascending,
            checkout_latest=checkout_latest,
            max_rows_per_file=max_rows_per_file,
            compression=compression,
            s3_properties=s3_properties,
        )

    def _drop_database_for_test(self) -> None:
        self.stream_loader.clear_pending()
        self.client.drop_database_for_test()

    def shutdown(self):
        self._snapshot_cache.clear()
        try:
            self.stream_loader.close()
        finally:
            self.client.close()
            _ = super().shutdown()
        if self.config.model == "metrics" and self._metrics is not None:
            return self._metrics.summary()
        return None
