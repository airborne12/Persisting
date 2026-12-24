from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pytest

PATCH_SCHEMA = pa.schema(
    [
        pa.field("dataset_type", pa.string(), nullable=False),
        pa.field("dt", pa.string(), nullable=False),
        pa.field("id", pa.string(), nullable=False),
        pa.field("created_at", pa.int64(), nullable=False),
        pa.field("source_updated_at", pa.int64(), nullable=False),
        pa.field("job_id", pa.string(), nullable=True),
        pa.field("sub_job_id", pa.string(), nullable=True),
        pa.field("step_reward", pa.float32()),
        pa.field("reward", pa.float32()),
        pa.field("messages", pa.large_string()),
        pa.field("tags", pa.list_(pa.string())),
        pa.field("role", pa.string(), nullable=True),
    ]
)


@pytest.mark.doris_e2e
def test_e2e_upsert_full_and_partial_insert_missing_true(doris_session):
    doris_session.create_table(
        "wt_landing",
        PATCH_SCHEMA,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id", "id"],
        buckets=8,
    )
    seed = pd.DataFrame(
        {
            "dataset_type": ["rl"],
            "dt": ["20261204"],
            "id": ["r1"],
            "created_at": [100],
            "source_updated_at": [100],
            "job_id": ["job-1"],
            "sub_job_id": ["sub-a"],
            "step_reward": [0.1],
            "reward": [0.2],
            "messages": ['{"orig":1}'],
            "tags": [["init"]],
            "role": ["assistant"],
        }
    )
    doris_session.add("wt_landing", seed)

    full_up = pd.DataFrame(
        {
            "dataset_type": ["rl", "rl"],
            "dt": ["20261204", "20261204"],
            "id": ["r1", "r2"],
            "created_at": [100, 101],
            "source_updated_at": [200, 201],
            "job_id": ["job-1", "job-1"],
            "sub_job_id": ["sub-a", "sub-a"],
            "step_reward": [0.5, 0.6],
            "reward": [0.7, 0.8],
            "messages": ['{"orig":1,"v":2}', '{"orig":2}'],
            "tags": [["v2"], ["new"]],
            "role": ["assistant", "tool"],
        }
    )
    doris_session.upsert("wt_landing", ["job_id", "id"], full_up, insert_missing=True)

    partial_up = pd.DataFrame(
        {
            "job_id": ["job-1"],
            "id": ["r1"],
            "source_updated_at": [300],
            "reward": [0.99],
        }
    )
    doris_session.upsert("wt_landing", ["job_id", "id"], partial_up, insert_missing=True)

    rows = doris_session.filter("wt_landing", "job_id = 'job-1'", order_by=["job_id", "id"])
    assert list(rows["id"]) == ["r1", "r2"]
    assert rows.iloc[0]["messages"] == '{"orig":1,"v":2}'
    assert pytest.approx(float(rows.iloc[0]["reward"]), rel=1e-5) == 0.99
    assert int(rows.iloc[0]["source_updated_at"]) == 300


@pytest.mark.doris_e2e
def test_e2e_upsert_insert_missing_false_small_and_large_batches_unified_semi_join(doris_session):
    doris_session.create_table(
        "wt_landing",
        PATCH_SCHEMA,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id", "id"],
        buckets=8,
    )
    n_existing = 620
    seed = pd.DataFrame(
        {
            "dataset_type": ["rl"] * n_existing,
            "dt": ["20261204"] * n_existing,
            "id": [f"step-{i:04d}" for i in range(n_existing)],
            "created_at": list(range(n_existing)),
            "source_updated_at": [100] * n_existing,
            "job_id": ["job-large"] * n_existing,
            "sub_job_id": ["sub-alpha"] * n_existing,
            "step_reward": [0.0] * n_existing,
            "reward": [0.0] * n_existing,
            "messages": [f'{{"idx":{i}}}' for i in range(n_existing)],
            "tags": [["seed"]] * n_existing,
            "role": ["assistant"] * n_existing,
        }
    )
    doris_session.add("wt_landing", seed)
    # Delete step-0001 to verify deleted keys are NEVER resurrected even in >500-row batches!
    doris_session.delete("wt_landing", "job_id = 'job-large' AND id = 'step-0001'")
    assert doris_session.count_rows("wt_landing") == n_existing - 1

    # 1200 rows (> 500 chunk size) + duplicate key override inside same batch + NULL & ARRAY columns
    total_patch = 1200
    patch_df = pd.DataFrame(
        {
            "job_id": ["job-large"] * total_patch + ["job-large"],
            "id": [f"step-{i:04d}" for i in range(total_patch)] + ["step-0599"],
            "reward": [None if i == 0 else float(i) for i in range(total_patch)] + [9999.0],
            "tags": [["patched", f"t{i}"] for i in range(total_patch)] + [["final-win"]],
            "source_updated_at": [999] * (total_patch + 1),
        }
    )

    # Verify large-batch matched-only upsert NEVER falls back to Stream Load (pure server-side SEMI JOIN)
    with patch.object(
        doris_session.stream_loader,
        "load_json_bytes",
        side_effect=AssertionError("insert_missing=False must not use client-probed Stream Load"),
    ):
        doris_session.upsert(
            "wt_landing",
            ["job_id", "id"],
            patch_df,
            insert_missing=False,
        )

    assert doris_session.count_rows("wt_landing") == n_existing - 1
    deleted_check = doris_session.filter("wt_landing", "job_id = 'job-large' AND id = 'step-0001'")
    assert len(deleted_check) == 0

    sample = doris_session.filter("wt_landing", "job_id = 'job-large' AND id = 'step-0599'")
    assert len(sample) == 1
    assert sample.iloc[0]["messages"] == '{"idx":599}'
    assert pytest.approx(float(sample.iloc[0]["reward"]), rel=1e-5) == 9999.0
    assert list(sample.iloc[0]["tags"]) == ["final-win"]


@pytest.mark.doris_e2e
def test_e2e_update_and_delete_with_reserved_columns_and_large_payload(doris_session):
    doris_session.create_table(
        "wt_landing",
        PATCH_SCHEMA,
        unique_keys=["job_id", "id"],
        buckets=4,
    )
    doris_session.add(
        "wt_landing",
        pd.DataFrame(
            {
                "dataset_type": ["rl", "rl"],
                "dt": ["20261204", "20261204"],
                "id": ["u1", "u2"],
                "created_at": [1, 2],
                "source_updated_at": [1, 2],
                "job_id": ["j1", "j1"],
                "sub_job_id": ["sub-1", "sub-1"],
                "step_reward": [0.0, 0.0],
                "reward": [0.0, 0.0],
                "messages": ["old1", "old2"],
                "tags": [["a"], ["b"]],
                "role": ["user", "user"],
            }
        ),
    )

    with pytest.raises(ValueError, match="Cannot UPDATE primary key"):
        doris_session.update("wt_landing", where="id = 'u1'", values={"job_id": "j2"})

    large_updated_msg = "M" * (1024 * 1024)
    doris_session.update(
        "wt_landing",
        where="job_id = 'j1' AND id = 'u1'",
        values={"role": "assistant", "messages": large_updated_msg, "source_updated_at": 10},
    )
    r1 = doris_session.filter("wt_landing", "job_id = 'j1' AND id = 'u1'")
    assert r1.iloc[0]["role"] == "assistant"
    assert len(r1.iloc[0]["messages"]) == 1024 * 1024

    doris_session.delete("wt_landing", where="job_id = 'j1' AND id = 'u2'")
    assert doris_session.count_rows("wt_landing") == 1
