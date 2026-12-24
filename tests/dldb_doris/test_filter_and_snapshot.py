from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pytest
from dldb.doris.session import DorisSession

READ_SCHEMA = pa.schema(
    [
        pa.field("dataset_type", pa.string(), nullable=False),
        pa.field("dt", pa.string(), nullable=False),
        pa.field("id", pa.string(), nullable=False),
        pa.field("created_at", pa.int64(), nullable=False),
        pa.field("source_updated_at", pa.int64(), nullable=False),
        pa.field("job_id", pa.string(), nullable=True),
        pa.field("sub_job_id", pa.string(), nullable=True),
        pa.field("search_text", pa.string()),
        pa.field("tags", pa.list_(pa.string())),
        pa.field("messages", pa.large_string()),
    ]
)


@pytest.mark.doris_e2e
def test_e2e_filter_flight_sql_vs_mysql_fallback_and_empty_schema(doris_session):
    doris_session.create_table(
        "wt_serving",
        READ_SCHEMA,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id"],
        buckets=8,
    )

    empty_df = doris_session.filter("wt_serving", "id IS NOT NULL", checkout_latest=True)
    assert list(empty_df.columns) == list(READ_SCHEMA.names)
    assert len(empty_df) == 0

    df = pd.DataFrame(
        {
            "dataset_type": ["rl", "rl", "sft"],
            "dt": ["20261201", "20261202", "20261203"],
            "id": ["s1", "s2", "s3"],
            "created_at": [10, 30, 20],
            "source_updated_at": [100, 300, 200],
            "job_id": ["job-1", "job-1", "job-2"],
            "sub_job_id": ["job-1", "job-1", "job-2"],
            "search_text": ["found cve-2026-0001 exploit", "benign trace", "cve-2026-9999 patch"],
            "tags": [["sec", "rl"], ["benign"], ["sec", "sft"]],
            "messages": ['{"m":1}', '{"m":2}', '{"m":3}'],
        }
    )
    doris_session.add("wt_serving", df)

    with pytest.raises(ValueError, match="does not accept logical partitions"):
        doris_session.filter("wt_serving", "id IS NOT NULL", partitions=[0])

    flight_res = doris_session.filter(
        "wt_serving",
        "array_has_any(tags, ['sec']) AND search_text LIKE '%cve%'",
        columns=["id", "created_at", "tags"],
        order_by="created_at",
        ascending=False,
        checkout_latest=True,
    )
    assert list(flight_res.columns) == ["id", "created_at", "tags"]
    assert list(flight_res["id"]) == ["s3", "s1"]

    mysql_only_cfg = replace(doris_session.doris_config, enable_flight_sql=False)
    mysql_session = DorisSession(mysql_only_cfg, auto_create_db=False)
    try:
        mysql_res = mysql_session.filter(
            "wt_serving",
            "array_has_any(tags, ['sec']) AND search_text LIKE '%cve%'",
            columns=["id", "created_at", "tags"],
            order_by="created_at",
            ascending=False,
            checkout_latest=True,
        )
        assert list(mysql_res.columns) == ["id", "created_at", "tags"]
        assert list(mysql_res["id"]) == ["s3", "s1"]
        assert list(mysql_res.iloc[0]["tags"]) == ["sec", "sft"]
    finally:
        mysql_session.shutdown()


@pytest.mark.doris_e2e
def test_e2e_composite_keyset_pagination_never_skips_duplicate_id_across_jobs(doris_session):
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("job_id", pa.string(), nullable=False),
            pa.field("source_updated_at", pa.int64(), nullable=False),
            pa.field("payload", pa.string(), nullable=False),
        ]
    )
    doris_session.create_table(
        "wt_landing",
        schema,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id", "id"],
        buckets=4,
    )

    # 3 different jobs share identical `id` values ("step-0001", "step-0002")!
    doris_session.add(
        "wt_landing",
        pd.DataFrame(
            {
                "job_id": ["job-a", "job-b", "job-c", "job-a", "job-b"],
                "id": ["step-0001", "step-0001", "step-0001", "step-0002", "step-0002"],
                "source_updated_at": [1000, 1000, 1000, 1000, 1000],
                "payload": ["a1", "b1", "c1", "a2", "b2"],
            }
        ),
    )

    # 1) Paginate by order_by=["id", "job_id"] with limit=2 (splits `step-0001` right across page 1 and page 2!)
    collected = []
    cursor = None
    page_idx = 0
    while True:
        if cursor is None:
            q = "source_updated_at >= 1000"
        else:
            last_id, last_job = cursor
            q = (
                f"(source_updated_at >= 1000) AND "
                f"(id > '{last_id}' OR (id = '{last_id}' AND job_id > '{last_job}'))"
            )
        page = doris_session.filter(
            "wt_landing",
            q,
            columns=["job_id", "id", "payload"],
            order_by=["id", "job_id"],
            ascending=True,
            limit=2,
            checkout_latest=(page_idx == 0),
        )
        if len(page) == 0:
            break
        if page_idx == 0:
            # Concurrent writer inserts `(job-a, step-0001a)` mid-scan; frozen snapshot must stay isolated!
            writer = DorisSession(doris_session.doris_config, auto_create_db=False)
            try:
                writer.add(
                    "wt_landing",
                    pd.DataFrame(
                        {
                            "job_id": ["job-a"],
                            "id": ["step-0001a"],
                            "source_updated_at": [2000],
                            "payload": ["concurrent"],
                        }
                    ),
                )
            finally:
                writer.shutdown()
        collected.extend(zip(page["id"], page["job_id"], page["payload"]))
        tail = page.iloc[-1]
        cursor = (str(tail["id"]), str(tail["job_id"]))
        page_idx += 1

    assert collected == [
        ("step-0001", "job-a", "a1"),
        ("step-0001", "job-b", "b1"),
        ("step-0001", "job-c", "c1"),
        ("step-0002", "job-a", "a2"),
        ("step-0002", "job-b", "b2"),
    ]

    # 2) Fresh scan with order_by=["job_id", "id"] sees all 6 rows including concurrent insert
    fresh_collected = []
    cursor2 = None
    page_idx = 0
    while True:
        q2 = (
            "source_updated_at >= 1000"
            if cursor2 is None
            else f"source_updated_at >= 1000 AND (job_id, id) > ('{cursor2[0]}', '{cursor2[1]}')"
        )
        page2 = doris_session.filter(
            "wt_landing",
            q2,
            order_by=["job_id", "id"],
            limit=2,
            checkout_latest=(page_idx == 0),
        )
        if len(page2) == 0:
            break
        fresh_collected.extend(zip(page2["job_id"], page2["id"]))
        tail2 = page2.iloc[-1]
        cursor2 = (str(tail2["job_id"]), str(tail2["id"]))
        page_idx += 1

    assert len(fresh_collected) == 6
    assert ("job-a", "step-0001a") in fresh_collected


@pytest.mark.doris_e2e
def test_e2e_etl_offset_cross_page_snapshot_isolation_under_concurrent_writes(doris_session):
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("job_id", pa.string(), nullable=False),
            pa.field("source_updated_at", pa.int64(), nullable=False),
            pa.field("payload", pa.large_string()),
        ]
    )
    doris_session.create_table(
        "wt_landing",
        schema,
        unique_keys=["job_id", "id"],
        buckets=4,
    )

    initial_n = 120
    doris_session.add(
        "wt_landing",
        pd.DataFrame(
            {
                "id": [f"row-{i:04d}" for i in range(initial_n)],
                "job_id": ["job-snap"] * initial_n,
                "source_updated_at": [1000] * initial_n,
                "payload": [f"v1-{i}" for i in range(initial_n)],
            }
        ),
    )

    page1 = doris_session.filter(
        "wt_landing",
        "source_updated_at >= 1000",
        order_by=["job_id", "id"],
        limit=50,
        offset=0,
        checkout_latest=True,
    )
    assert len(page1) == 50

    writer = DorisSession(doris_session.doris_config, auto_create_db=False)
    try:
        writer.add(
            "wt_landing",
            pd.DataFrame(
                {
                    "id": ["row-0000a"],
                    "job_id": ["job-snap"],
                    "source_updated_at": [2000],
                    "payload": ["concurrent-insert"],
                }
            ),
        )
        writer.delete("wt_landing", "job_id = 'job-snap' AND id = 'row-0060'")
        writer.update(
            "wt_landing",
            where="job_id = 'job-snap' AND id = 'row-0080'",
            values={"payload": "mutated-v2"},
        )
    finally:
        writer.shutdown()

    page2 = doris_session.filter(
        "wt_landing",
        "source_updated_at >= 1000",
        order_by=["job_id", "id"],
        limit=50,
        offset=50,
        checkout_latest=False,
    )
    page3 = doris_session.filter(
        "wt_landing",
        "source_updated_at >= 1000",
        order_by=["job_id", "id"],
        limit=50,
        offset=100,
        checkout_latest=False,
    )
    combined_ids = list(page1["id"]) + list(page2["id"]) + list(page3["id"])
    assert combined_ids == [f"row-{i:04d}" for i in range(initial_n)]
    assert page2[page2["id"] == "row-0080"].iloc[0]["payload"] == "v1-80"

    fresh = doris_session.filter(
        "wt_landing",
        "source_updated_at >= 1000",
        order_by=["job_id", "id"],
        checkout_latest=True,
    )
    assert "row-0000a" in set(fresh["id"])
    assert "row-0060" not in set(fresh["id"])
    assert fresh[fresh["id"] == "row-0080"].iloc[0]["payload"] == "mutated-v2"
