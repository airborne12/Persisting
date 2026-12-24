from __future__ import annotations

import uuid
from datetime import timedelta

import dldb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from loguru import logger


def test_parse_compaction_rowsets_doris_41_and_42_formats():
    from dldb.doris.maintenance import _parse_compaction_rowsets

    rowsets = [
        "[0-1] 0 DATA NONOVERLAPPING 0200000000000001a 0 B",
        "[2-2] 1 DATA NONOVERLAPPING 0200000000000002b 1.50 KB",
        "[3-3] 2 DATA OVERLAPPING 0200000000000003c 2.00 KB level=0 [0,1]",
    ]
    total_bytes, non_empty = _parse_compaction_rowsets(rowsets)
    assert non_empty == 2
    assert total_bytes == int(1.5 * 1024 + 2.0 * 1024)


@pytest.mark.doris_e2e
def test_e2e_real_table_stats_index_coverage_and_unsupported_ops(doris_session):
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False),
            pa.field("name", pa.string()),
            pa.field("bio", pa.string()),
            pa.field("job_id", pa.string(), nullable=False),
        ]
    )
    doris_session.create_table(
        "ht",
        schema,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id"],
        buckets=4,
    )

    # Empty table stats must report 0 rows, 0 bytes, and 0 data fragments (never placeholder 1)
    empty_stats = doris_session._get_table("ht").table.stats()
    assert empty_stats["num_rows"] == 0
    assert empty_stats["total_bytes"] == 0
    assert empty_stats["fragment_stats"]["num_fragments"] == 0

    doris_session.add(
        "ht",
        pd.DataFrame(
            {
                "id": [1, 2],
                "name": ["alice", "bob"],
                "bio": ["sec", "rl"],
                "job_id": ["job-idx", "job-idx"],
            }
        ),
    )

    # Non-empty table stats must report real compressed disk bytes (> 0) and real non-empty rowsets (>= 1)
    live_stats = doris_session._get_table("ht").table.stats()
    assert live_stats["num_rows"] == 2
    assert live_stats["total_bytes"] > 0
    assert live_stats["fragment_stats"]["num_fragments"] >= 1

    # Back-to-back index creations on non-empty table build inverted index on historical rows
    doris_session.create_scalar_index("ht", "name")
    doris_session.create_scalar_index("ht", "bio")
    doris_session.create_scalar_index("ht", "name")

    indices = doris_session.list_indices("ht")
    idx_names = {i.name for i in indices}
    assert {"name_idx", "bio_idx"} <= idx_names

    cov = doris_session.list_index_coverage("ht")
    assert len(cov) >= 2
    assert all(c.num_indexed_rows == 2 and c.num_unindexed_rows == 0 and c.fully_indexed for c in cov)
    assert doris_session.has_unindexed("ht") is False

    # Manual Lance maintenance calls succeed as safe no-ops at table level, but reject partition= on Native tables
    assert doris_session.compact_files("ht") is None
    cleanup_stats = doris_session.cleanup_old_versions("ht", cleanup_older_than=timedelta(hours=24))
    assert cleanup_stats.old_versions == 0
    assert doris_session.optimize_indices("ht") is None
    assert doris_session.optimize("ht") is None
    with pytest.raises(ValueError, match="partition"):
        doris_session.optimize("ht", partition=0)
    with pytest.raises(NotImplementedError):
        doris_session.partition_status("ht", partition=0)
    with pytest.raises(NotImplementedError):
        doris_session._get_table("ht").list_partitions()


@pytest.mark.doris_e2e
def test_e2e_fts_index_and_search_on_existing_rows(doris_session):
    fts_schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False),
            pa.field("name", pa.string()),
            pa.field("bio", pa.string()),
            pa.field("status", pa.string()),
        ]
    )
    doris_session.create_table("users", fts_schema)
    doris_session.add(
        "users",
        pd.DataFrame(
            {
                "id": [1, 2, 3],
                "name": ["alice", "bob", "carol"],
                "bio": ["loves hiking and dogs", "enjoys pasta", "hiking with cats"],
                "status": ["active", "active", "inactive"],
            }
        ),
    )

    with pytest.raises(NotImplementedError, match="partition="):
        doris_session.create_fts_index("users", "bio", partition="x")

    doris_session.create_fts_index("users", "bio")
    res = doris_session.fts_search(
        "users",
        "hiking",
        where="status = 'active'",
        columns=["id", "name", "status"],
        checkout_latest=True,
    )
    assert len(res) == 1
    assert res.iloc[0]["name"] == "alice"


@pytest.mark.doris_e2e
def test_e2e_maintain_debug_and_metrics_modes(doris_base_uri):
    db_debug = f"dldb_dbg_{uuid.uuid4().hex[:10]}"
    base, _, query = doris_base_uri.partition("?")
    uri_debug = f"{base.rstrip('/')}/{db_debug}" + (f"?{query}" if query else "")

    lines: list[str] = []
    hid = logger.add(lambda m: lines.append(m.record["message"]), level="INFO")
    dbg = dldb.connect(uri_debug, model="debug", heartbeat_interval_s=0)
    try:
        schema = pa.schema([pa.field("id", pa.int64(), nullable=False), pa.field("name", pa.string())])
        dbg.create_table("t", schema, unique_keys=["id"], buckets=2)
        dbg.add("t", pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]}))
        lines.clear()
        dbg.create_scalar_index("t", "name")

        rec = dbg.last_call
        assert rec["api"] == "create_scalar_index"
        assert rec["ok"] is True
        assert [s["api"] for s in rec["steps"]] == ["create_index"]
        assert rec["state"]["rows"] == 3
        assert rec["state"]["fragments"] >= 1
        assert any("api=create_scalar_index" in ln and "event=completed" in ln for ln in lines)

        dbg.optimize("t")
        opt_rec = dbg.last_call
        assert opt_rec["api"] == "optimize"
        assert [s["api"] for s in opt_rec["steps"]] == [
            "compact_files",
            "cleanup_old_versions",
            "optimize_indices",
        ]
    finally:
        logger.remove(hid)
        dbg._drop_database_for_test()
        dbg.shutdown()

    db_met = f"dldb_met_{uuid.uuid4().hex[:10]}"
    uri_met = f"{base.rstrip('/')}/{db_met}" + (f"?{query}" if query else "")
    met = dldb.connect(uri_met, model="metrics")
    try:
        schema = pa.schema([pa.field("id", pa.int64(), nullable=False), pa.field("name", pa.string())])
        met.create_table("t", schema)
        met.add("t", pd.DataFrame({"id": [1, 2], "name": ["x", "y"]}))
        _ = met.filter("t", "id > 0")
    finally:
        met._drop_database_for_test()
        summary = met.shutdown()
    assert summary["model"] == "metrics"
    assert summary["by_api"]["add"]["rows_total"] == 2
    assert summary["by_api"]["filter"]["rows_total"] == 2


@pytest.mark.doris_e2e
def test_e2e_export_parquet_local_chunks_and_server_s3_outfile(doris_session, tmp_path):
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("job_id", pa.string(), nullable=False),
            pa.field("dataset_type", pa.string(), nullable=False),
            pa.field("tags", pa.list_(pa.string())),
            pa.field("messages", pa.large_string()),
        ]
    )
    doris_session.create_table(
        "wt_serving",
        schema,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id"],
        buckets=4,
    )
    doris_session.add(
        "wt_serving",
        pd.DataFrame(
            {
                "id": ["1", "2", "3", "4", "5"],
                "job_id": ["j1"] * 5,
                "dataset_type": ["rl", "rl", "rl", "sft", "rl"],
                "tags": [["a"], ["b"], ["c"], ["d"], ["e"]],
                "messages": ["m1", "m2", "m3", "m4", "m5"],
            }
        ),
    )

    out_dir = tmp_path / "pq_export"
    written_files = doris_session.export_parquet(
        "wt_serving",
        str(out_dir),
        query="dataset_type = 'rl'",
        columns=["id", "job_id", "tags", "messages"],
        order_by=["job_id", "id"],
        max_rows_per_file=2,
        checkout_latest=True,
    )
    assert len(written_files) == 2
    merged = pq.read_table(out_dir)
    assert merged.num_rows == 4
    assert merged["id"].to_pylist() == ["1", "2", "3", "5"]
    assert merged["tags"].to_pylist() == [["a"], ["b"], ["c"], ["e"]]

    s3_prefix = f"s3://doris-cloud/exports/{uuid.uuid4().hex}/part_"
    outfile_info = doris_session.export_parquet(
        "wt_serving",
        s3_prefix,
        query="dataset_type = 'rl'",
        columns=["id", "job_id", "messages"],
        order_by=["job_id", "id"],
        s3_properties={
            "s3.endpoint": "http://172.31.41.11:9000",
            "s3.access_key": "minioadmin",
            "s3.secret_key": "minioadminpassword",
            "s3.region": "us-east-1",
            "use_path_style": "true",
        },
        checkout_latest=True,
    )
    assert isinstance(outfile_info, list) and len(outfile_info) >= 1
    assert sum(int(r.get("TotalRows", 0)) for r in outfile_info) == 4
