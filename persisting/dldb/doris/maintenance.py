from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import pandas as pd
import pyarrow as pa
import requests
from dldb.doris.catalog import DorisCatalog, DorisSchemaRecord
from dldb.doris.client import DorisClient, quote_ident
from dldb.doris.dialect import transpile_predicate_to_doris
from dldb.doris.dml import ensure_partition_allowed
from dldb.doris.partitioning import validate_hash_partition_id
from dldb.doris.reader import (
    STRONG_READ_WITH_TOPN_HINT,
    _projected_schema,
    _run_select_arrow,
    execute_count_rows,
)
from dldb.doris.schema import index_identifier_for_column
from dldb.instrumentation import run_debug_step
from dldb.table import (
    IndexCoverage,
    PartitionStatus,
    _coerce_table_statistics,
    _reject_fts_partition,
)

INTERNAL_INDEX_NAMES = {"idx___dldb_bucket", "__dldb_bucket_idx"}

_SIZE_UNIT_MULTIPLIERS: Dict[str, float] = {
    "": 1.0,
    "B": 1.0,
    "KB": 1024.0,
    "K": 1024.0,
    "KIB": 1024.0,
    "MB": 1024.0**2,
    "M": 1024.0**2,
    "MIB": 1024.0**2,
    "GB": 1024.0**3,
    "G": 1024.0**3,
    "GIB": 1024.0**3,
    "TB": 1024.0**4,
    "T": 1024.0**4,
    "TIB": 1024.0**4,
    "PB": 1024.0**5,
}
_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")


@dataclass(frozen=True)
class DorisIndexConfig:
    name: str
    index_type: str
    columns: List[str]


@dataclass(frozen=True)
class DorisCleanupStats:
    old_versions: int = 0
    bytes_removed: int = 0


def parse_doris_byte_size(raw: Any) -> int:
    if raw is None:
        return 0
    if isinstance(raw, (int, float)):
        return max(0, int(raw))
    text = str(raw).strip()
    if not text:
        return 0
    m = _SIZE_RE.match(text)
    if not m:
        return 0
    num = float(m.group(1))
    unit = m.group(2).upper()
    mult = _SIZE_UNIT_MULTIPLIERS.get(unit)
    if mult is None:
        return 0
    return max(0, int(round(num * mult)))


def _wait_for_schema_change(
    client: DorisClient,
    table_name: str,
    *,
    timeout_s: float = 60.0,
) -> Optional[str]:
    deadline = time.monotonic() + max(1.0, timeout_s)
    escaped_tbl = table_name.replace("'", "''")
    sql = (
        f"SHOW ALTER TABLE COLUMN WHERE TableName = '{escaped_tbl}' "
        f"ORDER BY CreateTime DESC LIMIT 1"
    )
    while time.monotonic() < deadline:
        rows = client.query_dicts(sql)
        if not rows:
            return None
        state = str(rows[0].get("State", "")).upper()
        job_id = str(rows[0].get("JobId", ""))
        if state == "FINISHED":
            return job_id
        if state == "CANCELLED":
            raise RuntimeError(
                f"Doris SCHEMA_CHANGE cancelled on {table_name}: {rows[0].get('Msg')}"
            )
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for Doris SCHEMA_CHANGE on {table_name}")


def _wait_for_build_index(
    client: DorisClient,
    table_name: str,
    *,
    timeout_s: float = 60.0,
) -> None:
    deadline = time.monotonic() + max(1.0, timeout_s)
    escaped_tbl = table_name.replace("'", "''")
    sql = (
        f"SHOW BUILD INDEX WHERE TableName = '{escaped_tbl}' "
        f"ORDER BY CreateTime DESC LIMIT 1"
    )
    while time.monotonic() < deadline:
        rows = client.query_dicts(sql)
        if not rows:
            return
        state = str(rows[0].get("State", "")).upper()
        if state == "FINISHED":
            return
        if state == "CANCELLED":
            raise RuntimeError(
                f"Doris BUILD INDEX cancelled on {table_name}: {rows[0].get('Msg')}"
            )
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for Doris BUILD INDEX on {table_name}")


def _ensure_historical_index_built(
    client: DorisClient,
    table_name: str,
    idx_name: str,
    *,
    prev_alter_job_id: Optional[str],
    post_alter_job_id: Optional[str],
    timeout_s: float = 60.0,
) -> None:
    if post_alter_job_id and post_alter_job_id != prev_alter_job_id:
        return

    for build_sql in (
        f"BUILD INDEX {quote_ident(idx_name)} ON {quote_ident(table_name)}",
        f"BUILD INDEX ON {quote_ident(table_name)}",
    ):
        try:
            client.execute(build_sql)
            _wait_for_build_index(client, table_name, timeout_s=timeout_s)
            return
        except Exception as exc:
            msg = str(exc).lower()
            if "not needed to build" in msg:
                return
            if "not support specify index name in cloud mode" in msg:
                continue
            raise


def list_user_indices(client: DorisClient, table_name: str) -> List[DorisIndexConfig]:
    rows = client.query_dicts(f"SHOW INDEX FROM {quote_ident(table_name)}")
    out: List[DorisIndexConfig] = []
    seen: set[str] = set()
    for row in rows:
        key_name = row.get("Key_name") or row.get("key_name") or ""
        col_name = row.get("Column_name") or row.get("column_name") or ""
        idx_type = row.get("Index_type") or row.get("index_type") or "INVERTED"
        if (
            not key_name
            or key_name in seen
            or key_name in INTERNAL_INDEX_NAMES
            or key_name.startswith("idx_ngram_")
        ):
            continue
        seen.add(key_name)
        out.append(DorisIndexConfig(name=key_name, index_type=idx_type, columns=[col_name]))
    return out


def execute_create_scalar_index(
    *,
    client: DorisClient,
    rec: DorisSchemaRecord,
    column: str,
    partition: Any = None,
    index_type: str = "BTREE",
    wait_timeout: Optional[timedelta] = None,
) -> None:
    _ = index_type
    ensure_partition_allowed(rec, partition, "create_scalar_index", error_cls=ValueError)
    if column not in rec.schema.names:
        raise ValueError(f"Column {column!r} not in schema of {rec.table_name!r}")

    idx_name = index_identifier_for_column(column)
    timeout_s = wait_timeout.total_seconds() if wait_timeout is not None else 60.0
    cached_cols: Optional[set[str]] = getattr(rec, "_indexed_cols_cache", None)
    if cached_cols is None:
        cached_cols = {
            (i.columns[0] if i.columns else "")
            for i in list_user_indices(client, rec.table_name)
        }
        setattr(rec, "_indexed_cols_cache", cached_cols)
    already_indexed = column in cached_cols

    def _step_create():
        if already_indexed:
            return
        prev_job_id = _wait_for_schema_change(client, rec.table_name, timeout_s=timeout_s)
        client.execute(
            f"CREATE INDEX IF NOT EXISTS {quote_ident(idx_name)} "
            f"ON {quote_ident(rec.table_name)} ({quote_ident(column)}) USING INVERTED"
        )
        post_job_id = _wait_for_schema_change(client, rec.table_name, timeout_s=timeout_s)
        _ensure_historical_index_built(
            client,
            rec.table_name,
            idx_name,
            prev_alter_job_id=prev_job_id,
            post_alter_job_id=post_job_id,
            timeout_s=timeout_s,
        )
        cached_cols.add(column)

    run_debug_step("create_index", _step_create)


def execute_create_fts_index(
    *,
    client: DorisClient,
    rec: DorisSchemaRecord,
    column: str,
    partition: Any = None,
    wait: bool = True,
    **kwargs,
) -> None:
    _ = wait
    _reject_fts_partition(partition)
    if column not in rec.schema.names:
        raise ValueError(f"Column {column!r} not in schema of {rec.table_name!r}")

    idx_name = index_identifier_for_column(column)
    replace_idx = bool(kwargs.get("replace", False))
    existing_names = {i.name for i in list_user_indices(client, rec.table_name)}

    prev_job_id = _wait_for_schema_change(client, rec.table_name)
    if idx_name in existing_names:
        if not replace_idx:
            return
        client.execute(f"DROP INDEX {quote_ident(idx_name)} ON {quote_ident(rec.table_name)}")
        prev_job_id = _wait_for_schema_change(client, rec.table_name)

    client.execute(
        f"CREATE INDEX IF NOT EXISTS {quote_ident(idx_name)} "
        f"ON {quote_ident(rec.table_name)} ({quote_ident(column)}) "
        f'USING INVERTED PROPERTIES("parser" = "unicode", "support_phrase" = "true")'
    )
    post_job_id = _wait_for_schema_change(client, rec.table_name)
    _ensure_historical_index_built(
        client,
        rec.table_name,
        idx_name,
        prev_alter_job_id=prev_job_id,
        post_alter_job_id=post_job_id,
    )


def execute_fts_search(
    *,
    client: DorisClient,
    rec: DorisSchemaRecord,
    query: str,
    where: Optional[str] = None,
    limit: Optional[int] = None,
    columns: Optional[List[str]] = None,
    partition: Any = None,
    checkout_latest: bool = False,
) -> pd.DataFrame:
    _ = checkout_latest
    _reject_fts_partition(partition)
    if not query or not query.strip():
        raise ValueError("fts_search query cannot be empty")

    rows = client.query_dicts(f"SHOW INDEX FROM {quote_ident(rec.table_name)}")
    fts_cols: List[str] = []
    for row in rows:
        comment = str(row.get("Comment") or "")
        col = row.get("Column_name") or ""
        if col and ("parser" in comment.lower() or row.get("Key_name", "").endswith("_idx")):
            if col in rec.schema.names and col not in fts_cols:
                fts_cols.append(col)
    if not fts_cols:
        fts_cols = [
            f.name
            for f in rec.schema
            if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)
        ]

    escaped_q = query.replace("\\", "\\\\").replace("'", "''")
    match_terms = [f"{quote_ident(c)} MATCH_ANY '{escaped_q}'" for c in fts_cols]
    fts_pred = "(" + " OR ".join(match_terms) + ")"
    if where:
        where_doris = transpile_predicate_to_doris(where)
        full_where = f"{fts_pred} AND ({where_doris})"
    else:
        full_where = fts_pred

    target_schema = _projected_schema(rec.schema, columns)
    select_cols = ", ".join(quote_ident(f.name) for f in target_schema)
    limit_sql = f" LIMIT {int(limit)}" if limit is not None else ""
    sql = (
        f"SELECT {STRONG_READ_WITH_TOPN_HINT}{select_cols} "
        f"FROM {quote_ident(rec.table_name)} WHERE {full_where}{limit_sql}"
    )
    return _run_select_arrow(client, sql, target_schema).to_pandas()


def _unindexed_index_names(client: DorisClient, table_name: str, all_names: set[str]) -> set[str]:
    escaped_tbl = table_name.replace("'", "''")
    unfinished: set[str] = set()

    alter_rows = client.query_dicts(
        f"SHOW ALTER TABLE COLUMN WHERE TableName = '{escaped_tbl}' "
        f"ORDER BY CreateTime DESC LIMIT 5"
    )
    for row in alter_rows:
        state = str(row.get("State", "")).upper()
        if state and state not in {"FINISHED", "CANCELLED"}:
            return set(all_names)

    build_rows = client.query_dicts(
        f"SHOW BUILD INDEX WHERE TableName = '{escaped_tbl}' ORDER BY CreateTime DESC"
    )
    seen_targets: set[str] = set()
    for row in build_rows:
        state = str(row.get("State", "")).upper()
        msg = str(row.get("IndexName") or row.get("Msg") or "")
        matched_idx = [name for name in all_names if name in msg] or list(all_names)
        for idx_name in matched_idx:
            if idx_name in seen_targets:
                continue
            seen_targets.add(idx_name)
            if state != "FINISHED":
                unfinished.add(idx_name)

    return unfinished


def execute_list_index_coverage(
    *,
    client: DorisClient,
    catalog: DorisCatalog,
    rec: DorisSchemaRecord,
    partition: Any = None,
    index_name: Optional[str] = None,
) -> List[IndexCoverage]:
    if rec.is_partitioned:
        assert partition is not None, "partition is required for partitioned table"
        ensure_partition_allowed(rec, partition, "list_index_coverage", error_cls=ValueError)
    else:
        ensure_partition_allowed(rec, partition, "list_index_coverage", error_cls=ValueError)

    indices = list_user_indices(client, rec.table_name)
    if index_name is not None:
        indices = [i for i in indices if i.name == index_name]
    if not indices:
        return []

    row_cnt = execute_count_rows(
        client=client, catalog=catalog, rec=rec, partition=partition
    )
    unfinished = _unindexed_index_names(client, rec.table_name, {i.name for i in indices})

    out: List[IndexCoverage] = []
    for idx in indices:
        is_ready = idx.name not in unfinished
        out.append(
            IndexCoverage(
                table_name=rec.table_name,
                partition=partition,
                index_name=idx.name,
                num_indexed_rows=row_cnt if is_ready else 0,
                num_unindexed_rows=0 if is_ready else row_cnt,
                fully_indexed=is_ready,
            )
        )
    return out


def query_table_visible_version(client: DorisClient, table_name: str) -> int:
    rows = client.query_dicts(f"SHOW PARTITIONS FROM {quote_ident(table_name)}")
    if not rows:
        return 1
    return max(int(r.get("VisibleVersion", 1) or 1) for r in rows)


def _parse_compaction_rowsets(rowsets: Sequence[str]) -> Tuple[int, int]:
    """Return `(total_bytes, non_empty_rowset_count)` from BE CompactionStatus rowset lines."""
    total_bytes = 0
    non_empty_count = 0
    for line in rowsets:
        parts = str(line).strip().split()
        if len(parts) < 6:
            continue
        try:
            num_segments = int(parts[1])
        except ValueError:
            num_segments = 0
        if num_segments > 0:
            non_empty_count += 1
        if len(parts) >= 7 and parts[6] and parts[6].upper() in _SIZE_UNIT_MULTIPLIERS:
            size_txt = f"{parts[5]} {parts[6]}"
        else:
            size_txt = parts[5]
        total_bytes += parse_doris_byte_size(size_txt)
    return total_bytes, non_empty_count


def query_table_physical_stats(
    *,
    client: DorisClient,
    stream_loader: Any,
    table_name: str,
    row_cnt: int,
) -> Tuple[int, int]:
    """Query real physical `(total_bytes, num_fragments)` from Doris FE & reachable BE metadata."""
    show_data_bytes = 0
    data_rows = client.query_dicts(f"SHOW DATA FROM {quote_ident(table_name)}")
    for row in data_rows:
        if not row.get("TableName"):
            continue
        show_data_bytes += parse_doris_byte_size(row.get("Size")) + parse_doris_byte_size(
            row.get("RemoteSize")
        )

    tablet_rows = client.query_dicts(f"SHOW TABLETS FROM {quote_ident(table_name)}")
    seen_tablets: set[str] = set()
    compaction_urls: List[str] = []
    tablet_reported_bytes = 0
    for row in tablet_rows:
        tid = str(row.get("TabletId") or "")
        if not tid or tid in seen_tablets:
            continue
        seen_tablets.add(tid)
        tablet_reported_bytes += parse_doris_byte_size(
            row.get("DataSize") or row.get("LocalDataSize")
        ) + parse_doris_byte_size(row.get("RemoteDataSize"))
        url = str(row.get("CompactionStatus") or "").strip()
        if url:
            compaction_urls.append(url)

    skip_be_http = (
        client._compaction_http_disabled
        or client.endpoint_router.is_vip_mode()
    )
    http = stream_loader._get_http_session() if (stream_loader is not None and not skip_be_http) else None
    if http is not None and compaction_urls:
        rowset_bytes = 0
        non_empty_rowsets = 0
        all_ok = True
        probe_s = min(1.5, client.config.be_probe_timeout_s)
        be_auth = (client.config.user, client.config.password)
        for url in compaction_urls:
            try:
                resp = http.get(url, auth=be_auth, timeout=(probe_s, 2.0))
                if resp.status_code != 200:
                    all_ok = False
                    break
                payload = resp.json()
                b_cnt, r_cnt = _parse_compaction_rowsets(payload.get("rowsets") or [])
                rowset_bytes += b_cnt
                non_empty_rowsets += r_cnt
            except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError):
                client._compaction_http_disabled = True
                url_host = urlparse(url).hostname or ""
                if url_host and url_host != client.config.host:
                    client.endpoint_router.mark_vip()
                all_ok = False
                break
            except Exception:
                all_ok = False
                break
        if all_ok:
            return max(show_data_bytes, tablet_reported_bytes, rowset_bytes), non_empty_rowsets

    fallback_bytes = max(show_data_bytes, tablet_reported_bytes)
    fallback_fragments = 0 if row_cnt == 0 else max(1, len(seen_tablets))
    return fallback_bytes, fallback_fragments


def query_table_statistics_dict(
    *,
    client: DorisClient,
    stream_loader: Any,
    rec: DorisSchemaRecord,
) -> dict:
    row_cnt = execute_count_rows(client=client, catalog=None, rec=rec)  # type: ignore[arg-type]
    indices = list_user_indices(client, rec.table_name)
    total_bytes, num_fragments = query_table_physical_stats(
        client=client,
        stream_loader=stream_loader,
        table_name=rec.table_name,
        row_cnt=row_cnt,
    )
    mean_rows = (float(row_cnt) / num_fragments) if num_fragments > 0 else 0.0
    approx_len = int(round(mean_rows)) if num_fragments > 0 else 0
    return {
        "total_bytes": int(total_bytes),
        "num_rows": int(row_cnt),
        "num_indices": len(indices),
        "fragment_stats": {
            "num_fragments": int(num_fragments),
            "num_small_fragments": 0,
            "lengths": {
                "min": approx_len,
                "max": row_cnt if num_fragments <= 1 else approx_len,
                "mean": mean_rows,
                "p25": approx_len,
                "p50": approx_len,
                "p75": approx_len,
                "p99": row_cnt if num_fragments <= 1 else approx_len,
            },
        },
    }


def execute_partition_status(
    *,
    client: DorisClient,
    catalog: DorisCatalog,
    stream_loader: Any,
    rec: DorisSchemaRecord,
    partition: Any,
) -> PartitionStatus:
    if not rec.has_dldb_bucket:
        raise NotImplementedError(
            f"partition_status() is only supported for HASH tables on Doris backend, not {rec.table_name!r}"
        )
    if partition is None:
        raise ValueError("partition is required for partition_status()")

    b = validate_hash_partition_id(int(partition), rec.partitions, error_cls=ValueError)
    row_cnt = execute_count_rows(client=client, catalog=catalog, rec=rec, partition=b)
    if row_cnt <= 0:
        return PartitionStatus(
            table_name=rec.table_name,
            partition=b,
            partitions=rec.partitions,
            materialized=False,
            version=None,
            stats=None,
            coverage=[],
        )

    ver = query_table_visible_version(client, rec.table_name)
    cov = execute_list_index_coverage(client=client, catalog=catalog, rec=rec, partition=b)
    total_bytes, num_fragments = query_table_physical_stats(
        client=client,
        stream_loader=stream_loader,
        table_name=rec.table_name,
        row_cnt=row_cnt,
    )
    stats = _coerce_table_statistics(
        {
            "total_bytes": int(total_bytes),
            "num_rows": int(row_cnt),
            "num_indices": len(cov),
            "fragment_stats": {
                "num_fragments": max(1, int(num_fragments)),
                "num_small_fragments": 0,
                "lengths": {
                    "min": row_cnt,
                    "max": row_cnt,
                    "mean": float(row_cnt),
                    "p25": row_cnt,
                    "p50": row_cnt,
                    "p75": row_cnt,
                    "p99": row_cnt,
                },
            },
        }
    )
    return PartitionStatus(
        table_name=rec.table_name,
        partition=b,
        partitions=rec.partitions,
        materialized=True,
        version=ver,
        stats=stats,
        coverage=cov,
    )


def build_debug_snapshot(
    *,
    client: DorisClient,
    catalog: DorisCatalog,
    stream_loader: Any,
    rec: DorisSchemaRecord,
    partition: Any = None,
) -> Tuple[Optional[int], Optional[dict]]:
    if not rec.is_partitioned and partition is not None:
        return None, None
    ver = query_table_visible_version(client, rec.table_name)
    rows = execute_count_rows(
        client=client,
        catalog=catalog,
        rec=rec,
        partition=partition if rec.is_partitioned else None,
    )
    _, num_fragments = query_table_physical_stats(
        client=client,
        stream_loader=stream_loader,
        table_name=rec.table_name,
        row_cnt=rows,
    )
    if rec.is_partitioned and partition is None:
        cov: List[IndexCoverage] = []
    else:
        cov = execute_list_index_coverage(
            client=client, catalog=catalog, rec=rec, partition=partition
        )
    state = {
        "rows": rows,
        "fragments": num_fragments,
        "num_indices": len(cov),
        "coverage": [
            {
                "index_name": c.index_name,
                "num_indexed_rows": c.num_indexed_rows,
                "num_unindexed_rows": c.num_unindexed_rows,
                "fully_indexed": c.fully_indexed,
            }
            for c in cov
        ],
    }
    return ver, state
