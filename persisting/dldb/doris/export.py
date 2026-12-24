from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pyarrow.parquet as pq
from dldb.doris.catalog import DorisSchemaRecord
from dldb.doris.client import DorisClient, quote_ident
from dldb.doris.dialect import build_doris_where_clause
from dldb.doris.reader import (
    STRONG_READ_WITH_TOPN_HINT,
    _projected_schema,
    _run_select_arrow,
    build_order_by_clause,
    normalize_order_spec,
    resolve_partition_filter_clauses,
)


def execute_export_parquet(
    *,
    client: DorisClient,
    rec: DorisSchemaRecord,
    output_path: str,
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
) -> Union[List[str], List[dict]]:
    _ = checkout_latest
    hash_buckets, val_col, val_parts, resolved_part_cond = resolve_partition_filter_clauses(
        client=client,
        rec=rec,
        partitions=partitions,
        partition_cond=partition_cond,
        api="export_parquet",
    )

    target_schema = _projected_schema(rec.schema, columns)
    select_cols_sql = ", ".join(quote_ident(f.name) for f in target_schema)
    where_sql = build_doris_where_clause(
        query,
        hash_buckets=hash_buckets,
        value_partition_col=val_col,
        value_partitions=val_parts,
        partition_cond=resolved_part_cond,
    )
    order_cols, asc_tuple = normalize_order_spec(order_by, ascending)
    order_clause = build_order_by_clause(order_cols, asc_tuple)

    # Mode 1: Doris native server-side parallel export to S3/HDFS via INTO OUTFILE.
    if output_path.startswith(("s3://", "s3a://", "oss://", "cos://", "hdfs://")):
        props = dict(s3_properties or {})
        prop_items = [
            f'"{k}" = "{str(v).replace(chr(34), chr(92) + chr(34))}"'
            for k, v in props.items()
        ]
        props_clause = f"\nPROPERTIES ({', '.join(prop_items)})" if prop_items else ""
        escaped_out = output_path.replace('"', '\\"')
        outfile_sql = (
            f"SELECT {STRONG_READ_WITH_TOPN_HINT}{select_cols_sql} "
            f"FROM {quote_ident(rec.table_name)} "
            f"WHERE {where_sql}{order_clause}\n"
            f'INTO OUTFILE "{escaped_out}"\n'
            f"FORMAT AS PARQUET{props_clause}"
        )
        return client.query_dicts(outfile_sql)

    # Mode 2: Local / mounted filesystem export via Arrow Flight SQL zero-copy chunks.
    sql = (
        f"SELECT {STRONG_READ_WITH_TOPN_HINT}{select_cols_sql} "
        f"FROM {quote_ident(rec.table_name)} "
        f"WHERE {where_sql}{order_clause}"
    )
    arrow_tbl = _run_select_arrow(client, sql, target_schema)

    dest = Path(output_path)
    if dest.suffix.lower() == ".parquet":
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(arrow_tbl, dest, compression=compression)
        return [str(dest)]

    dest.mkdir(parents=True, exist_ok=True)
    chunk_rows = max(1, int(max_rows_per_file))
    written: List[str] = []
    if arrow_tbl.num_rows == 0:
        out_file = dest / "part-00000.parquet"
        pq.write_table(arrow_tbl, out_file, compression=compression)
        return [str(out_file)]

    for file_idx, start in enumerate(range(0, arrow_tbl.num_rows, chunk_rows)):
        part_tbl = arrow_tbl.slice(start, chunk_rows)
        out_file = dest / f"part-{file_idx:05d}.parquet"
        pq.write_table(part_tbl, out_file, compression=compression)
        written.append(str(out_file))
    return written
