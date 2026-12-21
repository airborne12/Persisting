from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import dldb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.dldb_doris.test_wt_mvp_workflow import (
    LANDING_SCHEMA,
    _run_create_tables_logic,
)


def _build_realistic_agent_step(
    *,
    dataset_type: str,
    dt: str,
    job_id: str,
    sub_job_id: str,
    group_id: str,
    session_id: str,
    env_id: str,
    env_name: str,
    step_id: int,
    is_terminal: bool,
    is_truncated: bool,
    created_at: int,
    source_updated_at: int,
    agent_model: str,
    harness: str,
    tags: list[str],
    cve_id: str,
    weight_version: int = 108,
) -> dict:
    row_id = f"{session_id}:step:{step_id:04d}"

    messages_trace = [
        {
            "role": "system",
            "content": (
                "You are an autonomous vulnerability research agent running inside an isolated container.\n"
                "Use bash, file_editor, and gdb tools to reproduce and patch the target vulnerability."
            ),
        },
        {
            "role": "user",
            "content": f"Audit `/opt/target/httpd` for {cve_id} (SQLi + stack overflow). Note quotes: 'single' \"double\" \\backslash\\.",
        },
        {
            "role": "assistant",
            "content": f"Step {step_id}: inspecting binary symbols and testing payload `' OR 1=1 --`.",
            "tool_calls": [
                {
                    "id": f"call_{session_id}_{step_id}",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps(
                            {
                                "command": (
                                    f"python3 -c \"import urllib.parse; print('probe-{cve_id}-step-{step_id}')\" "
                                    "&& grep -rn 'strcpy\\|sprintf' /opt/target/src/"
                                ),
                                "timeout_ms": 15000,
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": f"call_{session_id}_{step_id}",
            "name": "bash",
            "content": (
                f"\x1b[32m[stdout]\x1b[0m probe-{cve_id}-step-{step_id}\n"
                "/opt/target/src/auth.c:142: sprintf(query, \"SELECT * FROM users WHERE name='%s'\", user_input);\n"
                "中文诊断日志：检测到未转义拼接与缓冲区边界缺失 🚀"
            ),
        },
    ]

    response_obj = {
        "id": f"chatcmpl-{row_id}",
        "model": agent_model,
        "finish_reason": "stop" if is_terminal else "tool_calls",
        "thought": f"Analyzing step {step_id} for {cve_id}; terminal={is_terminal}",
        "action": (
            {"type": "submit_patch", "diff": "--- a/auth.c\n+++ b/auth.c\n@@ -142 +142 @@\n-sprintf(...)\n+snprintf(...)"}
            if is_terminal
            else {"type": "bash", "cmd": f"pytest tests/test_{cve_id.lower().replace('-', '_')}.py"}
        ),
    }

    chosen_trace = (
        json.dumps({"preferred_action": "parameterized_query_and_snprintf", "cve": cve_id}, ensure_ascii=False)
        if dataset_type == "dpo"
        else None
    )
    rejected_trace = (
        json.dumps({"rejected_action": "regex_blacklist_only", "cve": cve_id}, ensure_ascii=False)
        if dataset_type == "dpo"
        else None
    )

    tokens_info = {
        "prompt_tokens": 1800 + step_id * 450,
        "completion_tokens": 320 + step_id * 60,
        "total_tokens": 2120 + step_id * 510,
    }
    gateway_metrics = {
        "ttft_ms": 145.5 + step_id * 12.0,
        "e2e_latency_ms": 1240.0 + step_id * 180.0,
        "upstream": "vllm-cluster-a",
    }

    search_blob = (
        f"{cve_id} {env_name} {harness} auth.c sprintf sql injection step={step_id}\n"
        + "\n".join(m["content"] for m in messages_trace)
    )

    return {
        "dataset_type": dataset_type,
        "dt": dt,
        "id": row_id,
        "session_id": session_id,
        "created_at": created_at,
        "source_updated_at": source_updated_at,
        "serving_updated_at": None,
        "step_id": step_id,
        "is_terminal": is_terminal,
        "env_id": env_id,
        "job_id": job_id,
        "sub_job_id": sub_job_id,
        "is_truncated": is_truncated,
        "step_reward": 0.0,
        "reward": 0.0,
        "messages": json.dumps(messages_trace, ensure_ascii=False),
        "response": json.dumps(response_obj, ensure_ascii=False),
        "chosen_trace": chosen_trace,
        "rejected_trace": rejected_trace,
        "ground_truth_answer": f"Fix {cve_id} via bounds check and parameterized query",
        "reference_answer": "Use snprintf and prepared statements",
        "search_text": search_blob,
        "agent_model": agent_model,
        "env_name": env_name,
        "is_session_completed": is_terminal,
        "is_trainable": not is_truncated,
        "meta_json": json.dumps({"cve_id": cve_id, "sandbox": "docker-seccomp"}, ensure_ascii=False),
        "tags": tags,
        "blob_manifest": [f"s3://wt-blobs/{job_id}/{session_id}/step_{step_id}.tar.zst"],
        "gateway_metrics": json.dumps(gateway_metrics),
        "job_name": f"Security Benchmark {job_id}",
        "eval": json.dumps({"compile_ok": True, "poc_blocked": is_terminal}),
        "dataset": json.dumps({"name": "secbench-v2", "split": "train"}),
        "role": "assistant",
        "harness": harness,
        "training_results": None,
        "analysis": None,
        "weight_version": weight_version,
        "group_id": group_id,
        "tokens_info": json.dumps(tokens_info),
    }


@pytest.mark.doris_e2e
def test_e2e_realistic_agent_trajectory_full_lifecycle(doris_base_uri, tmp_path):
    """Full multi-worker Agent trajectory lifecycle on native Doris tables with composite keyset ETL."""
    db_name = f"dldb_traj_e2e_{uuid.uuid4().hex[:10]}"
    base, _, query = doris_base_uri.partition("?")
    uri = f"{base.rstrip('/')}/{db_name}" + (f"?{query}" if query else "")

    session = dldb.connect(uri, model="metrics")
    try:
        # Phase 1: Schema Setup & Env Registration
        _run_create_tables_logic(session)

        env_specs = [
            ("env-001", "job-rl-cve", "grp-cve-1", "httpd-cve-2026-1001", '["job-rl-cve#w0","job-rl-cve#w1","job-rl-cve#w2","job-rl-cve#w3"]'),
            ("env-002", "job-rl-cve", "grp-cve-2", "kernel-cve-2026-2002", '["job-rl-cve#w0","job-rl-cve#w1"]'),
            ("env-003", "job-dpo-audit", "grp-dpo-1", "webapp-sqli-bench", '["job-dpo-audit#w0"]'),
        ]
        for env_id, jid, gid, ename, sub_ids in env_specs:
            existing_env_ids = session.filter(
                "wt_env_config",
                "id IS NOT NULL",
                columns=["id"],
                order_by="id",
                ascending=False,
                limit=1,
            )
            next_id = 1 if len(existing_env_ids) == 0 else int(existing_env_ids.iloc[0]["id"]) + 1
            session.upsert(
                "wt_env_config",
                ["env_id"],
                pd.DataFrame(
                    [
                        {
                            "id": next_id,
                            "env_id": env_id,
                            "job_id": jid,
                            "group_id": gid,
                            "finished": False,
                            "env_name": ename,
                            "env_params": json.dumps({"cpu": 4, "mem_gb": 16}),
                            "image": f"registry.local/sec/{ename}:latest",
                            "created_at": 1730000000000 + next_id,
                            "sub_job_ids": sub_ids,
                            "description": f"Sandbox for {ename}",
                            "primary_category": "security",
                            "secondary_category": "cve-repro",
                            "env_meta_data": json.dumps({"owner": "sec-team"}),
                            "is_successed": None,
                        }
                    ]
                ),
            )

        env_stats = session._get_table("wt_env_config").table.stats()
        assert env_stats["num_rows"] == 3
        assert env_stats["total_bytes"] > 0
        assert env_stats["fragment_stats"]["num_fragments"] >= 1

        rl_envs = session.filter(
            "wt_env_config",
            "job_id = 'job-rl-cve' AND finished = false",
            order_by="id",
            ascending=True,
        )
        assert list(rl_envs["env_id"]) == ["env-001", "env-002"]

        # Phase 2: Multi-Thread Concurrent Worker Trajectory Ingestion (`add`)
        base_ts = 1730001000000

        def _worker_ingest(worker_idx: int) -> int:
            w_session = dldb.connect(uri)
            try:
                sub_job = f"job-rl-cve#w{worker_idx}"
                rows = []
                for rollout_idx in range(2):
                    sess_id = f"sess-w{worker_idx}-r{rollout_idx}"
                    is_trunc = worker_idx == 3 and rollout_idx == 1
                    cve = "CVE-2026-1001" if rollout_idx == 0 else "CVE-2026-2002"
                    env_id = "env-001" if rollout_idx == 0 else "env-002"
                    env_name = "httpd-cve-2026-1001" if rollout_idx == 0 else "kernel-cve-2026-2002"
                    for step in range(1, 5):
                        ts = base_ts + worker_idx * 100 + rollout_idx * 20 + step
                        rows.append(
                            _build_realistic_agent_step(
                                dataset_type="rl",
                                dt="20261205",
                                job_id="job-rl-cve",
                                sub_job_id=sub_job,
                                group_id=f"grp-prompt-{rollout_idx}",
                                session_id=sess_id,
                                env_id=env_id,
                                env_name=env_name,
                                step_id=step,
                                is_terminal=(step == 4),
                                is_truncated=(is_trunc and step == 4),
                                created_at=ts,
                                source_updated_at=ts,
                                agent_model="deepseek-sec-v3",
                                harness="openhands",
                                tags=["rl-rollout", cve.lower(), "linux", "c-exploit"],
                                cve_id=cve,
                            )
                        )
                w_session.add("wt_landing", pd.DataFrame(rows))
                return len(rows)
            finally:
                w_session.shutdown()

        with ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(_worker_ingest, range(4)))
        assert sum(counts) == 32
        # Synchronous visibility: main session sees all 32 worker rows immediately after pool.map returns!
        assert session.count_rows("wt_landing") == 32

        extra_rows = [
            _build_realistic_agent_step(
                dataset_type="sft" if i < 2 else "dpo",
                dt="20261205",
                job_id="job-dpo-audit",
                sub_job_id="job-dpo-audit#w0",
                group_id="grp-dpo-1",
                session_id=f"sess-dpo-{i}",
                env_id="env-003",
                env_name="webapp-sqli-bench",
                step_id=1,
                is_terminal=True,
                is_truncated=False,
                created_at=base_ts + 5000 + i,
                source_updated_at=base_ts + 5000 + i,
                agent_model="qwen-sec-72b",
                harness="swe-agent",
                tags=["sqli", "cve-2026-3003", "web"],
                cve_id="CVE-2026-3003",
            )
            for i in range(4)
        ]
        extra_pa = pa.Table.from_pylist(extra_rows, schema=LANDING_SCHEMA)
        session.add("wt_landing", extra_pa)
        assert session.count_rows("wt_landing") == 36

        # Phase 3: Async Verifier Sparse Reward Backfill (`insert_missing=False`, no partition needed!)
        for worker_idx in range(4):
            patch_records = []
            for rollout_idx in range(2):
                sess_id = f"sess-w{worker_idx}-r{rollout_idx}"
                final_r = 0.0 if (worker_idx == 3 and rollout_idx == 1) else (1.0 if rollout_idx == 0 else 0.8)
                for step in range(1, 5):
                    patch_records.append(
                        {
                            "job_id": "job-rl-cve",
                            "id": f"{sess_id}:step:{step:04d}",
                            "step_reward": round(final_r * (step / 4.0), 4),
                            "reward": final_r,
                            "source_updated_at": base_ts + 10_000 + worker_idx * 10 + step,
                        }
                    )
            patch_records.append(
                {
                    "job_id": "job-rl-cve",
                    "id": f"sess-w{worker_idx}-phantom:step:9999",
                    "step_reward": 0.99,
                    "reward": 0.99,
                    "source_updated_at": base_ts + 19_999,
                }
            )
            session.upsert(
                "wt_landing",
                columns=["job_id", "id"],
                datas=pd.DataFrame(patch_records),
                insert_missing=False,
            )

        assert session.count_rows("wt_landing") == 36
        check_step = session.filter(
            "wt_landing",
            "job_id = 'job-rl-cve' AND id = 'sess-w0-r0:step:0004'",
        )
        assert len(check_step) == 1
        assert pytest.approx(float(check_step.iloc[0]["reward"]), rel=1e-5) == 1.0
        parsed_msgs = json.loads(check_step.iloc[0]["messages"])
        assert "'single' \"double\" \\backslash\\" in parsed_msgs[1]["content"]
        assert "中文诊断日志" in parsed_msgs[3]["content"]

        # Phase 4: Online Read Patterns
        latest_row = session.filter(
            "wt_landing",
            "id IS NOT NULL",
            columns=["id", "job_id", "created_at"],
            order_by="created_at",
            ascending=False,
            limit=1,
        )
        assert int(latest_row.iloc[0]["created_at"]) == base_ts + 5003

        cursor_ts = 0
        streamed_rl_ids = []
        while True:
            batch_df = session.filter(
                "wt_landing",
                f"dataset_type = 'rl' AND created_at > {cursor_ts}",
                columns=["id", "created_at", "session_id", "step_id"],
                order_by="created_at",
                ascending=True,
                limit=10,
                checkout_latest=(cursor_ts == 0),
            )
            if len(batch_df) == 0:
                break
            streamed_rl_ids.extend(batch_df["id"].tolist())
            cursor_ts = int(batch_df.iloc[-1]["created_at"])
        assert len(streamed_rl_ids) == 32
        assert len(set(streamed_rl_ids)) == 32

        cve1_terminals = session.filter(
            "wt_landing",
            "job_id = 'job-rl-cve' AND is_terminal = true AND is_trainable = true "
            "AND array_has_all(tags, ['rl-rollout', 'cve-2026-1001']) "
            "AND search_text LIKE '%auth.c sprintf%'",
            columns=["id", "session_id", "reward", "tags", "response"],
            order_by=["job_id", "id"],
        )
        assert len(cve1_terminals) == 4
        assert all(pytest.approx(float(r), rel=1e-5) == 1.0 for r in cve1_terminals["reward"])

        # Phase 5: Full-table Composite Keyset-Cursor Snapshot Discovery (`(job_id, id)`) & Delivery
        etl_state_schema = pa.schema(
            [
                pa.field("id", pa.string(), nullable=False),
                pa.field("status", pa.string(), nullable=False),
                pa.field("watermark_ms", pa.int64(), nullable=False),
            ]
        )
        session.create_table("wt_etl_state", etl_state_schema)
        session.create_scalar_index("wt_etl_state", "status", index_type="BITMAP")
        assert session.get_schema("wt_etl_state") == etl_state_schema

        delivered_frames = []
        injected_concurrent_write = False
        last_cursor = None
        page_idx = 0
        while True:
            base_q = f"source_updated_at >= {base_ts}"
            if last_cursor is None:
                q = base_q
            else:
                q = (
                    f"({base_q}) AND "
                    f"(job_id > '{last_cursor[0]}' OR (job_id = '{last_cursor[0]}' AND id > '{last_cursor[1]}'))"
                )
            page_df = session.filter(
                "wt_landing",
                q,
                order_by=["job_id", "id"],
                ascending=True,
                limit=5,
                checkout_latest=(page_idx == 0),
            )
            if page_idx == 0 and len(page_df) == 5 and not injected_concurrent_write:
                bg = dldb.connect(uri)
                try:
                    bg.update(
                        "wt_landing",
                        where="job_id = 'job-rl-cve' AND id = 'sess-w3-r1:step:0004'",
                        values={
                            "ground_truth_answer": "patched-after-etl-started",
                            "source_updated_at": base_ts + 99_999,
                        },
                    )
                finally:
                    bg.shutdown()
                injected_concurrent_write = True

            if len(page_df) == 0:
                break
            delivered_frames.append(page_df)
            tail = page_df.iloc[-1]
            last_cursor = (str(tail["job_id"]), str(tail["id"]))
            page_idx += 1

        full_discovered = pd.concat(delivered_frames, ignore_index=True)
        assert len(full_discovered) == 36
        # Frozen snapshot from page 0 must NOT see the mid-scan mutation on sess-w3-r1:step:0004
        frozen_row = full_discovered[full_discovered["id"] == "sess-w3-r1:step:0004"]
        assert frozen_row.iloc[0]["ground_truth_answer"] != "patched-after-etl-started"

        full_discovered["serving_updated_at"] = base_ts + 50_000
        full_discovered["analysis"] = json.dumps({"etl_pipeline": "v2.5", "pii_redacted": True})
        for start in range(0, len(full_discovered), 10):
            chunk = full_discovered.iloc[start : start + 10].copy()
            session.upsert("wt_serving", ["job_id", "id"], chunk)

        session.upsert(
            "wt_etl_state",
            ["id"],
            pd.DataFrame(
                [{"id": "landing_to_serving", "status": "READY", "watermark_ms": base_ts + 20_000}]
            ),
        )
        assert session.count_rows("wt_serving") == 36

        incremental_dirty = session.filter(
            "wt_landing",
            f"source_updated_at > {base_ts + 20_000}",
            checkout_latest=True,
        )
        assert list(incremental_dirty["id"]) == ["sess-w3-r1:step:0004"]
        assert incremental_dirty.iloc[0]["ground_truth_answer"] == "patched-after-etl-started"

        # Phase 6: Session & Category Trajectory Metrics Aggregation
        serving_rl = session.filter(
            "wt_serving",
            "job_id = 'job-rl-cve'",
            columns=["job_id", "session_id", "step_id", "tokens_info", "is_truncated"],
        )
        session_metric_rows = []
        for sess_id, grp in serving_rl.groupby("session_id"):
            tot_tok = sum(json.loads(t)["total_tokens"] for t in grp["tokens_info"])
            tot_steps = len(grp)
            session_metric_rows.append(
                {
                    "job_id": "job-rl-cve",
                    "session_id": str(sess_id),
                    "classification_status": "classified",
                    "dataset": "secbench-v2",
                    "harness": "openhands",
                    "model": "deepseek-sec-v3",
                    "task_type": "cve-exploit",
                    "level": "hard",
                    "total_tokens": int(tot_tok),
                    "total_tokens_status": "ok",
                    "total_tokens_reason": None,
                    "total_steps": int(tot_steps),
                    "total_steps_status": "ok",
                    "total_steps_reason": None,
                    "tool_calls": int(tot_steps),
                    "tool_calls_status": "ok",
                    "tool_calls_reason": None,
                    "updated_at_ms": base_ts + 60_000,
                }
            )
        session.upsert(
            "wt_session_trajectory_metrics",
            ["job_id", "session_id"],
            pd.DataFrame(session_metric_rows),
        )
        assert session.count_rows("wt_session_trajectory_metrics") == 8

        sm_df = pd.DataFrame(session_metric_rows)
        session.upsert(
            "wt_category_trajectory_stats",
            ["dataset", "harness", "model", "task_type", "level"],
            pd.DataFrame(
                [
                    {
                        "dataset": "secbench-v2",
                        "harness": "openhands",
                        "model": "deepseek-sec-v3",
                        "task_type": "cve-exploit",
                        "level": "hard",
                        "delivered_session_count": len(sm_df),
                        "total_tokens_mean": float(sm_df["total_tokens"].mean()),
                        "total_tokens_median": float(sm_df["total_tokens"].median()),
                        "total_tokens_max": int(sm_df["total_tokens"].max()),
                        "total_tokens_min": int(sm_df["total_tokens"].min()),
                        "total_tokens_valid_session_count": len(sm_df),
                        "total_tokens_missing_session_count": 0,
                        "total_tokens_coverage": 1.0,
                        "total_steps_mean": float(sm_df["total_steps"].mean()),
                        "total_steps_median": float(sm_df["total_steps"].median()),
                        "total_steps_max": int(sm_df["total_steps"].max()),
                        "total_steps_min": int(sm_df["total_steps"].min()),
                        "total_steps_valid_session_count": len(sm_df),
                        "total_steps_missing_session_count": 0,
                        "total_steps_coverage": 1.0,
                        "tool_calls_mean": float(sm_df["tool_calls"].mean()),
                        "tool_calls_median": float(sm_df["tool_calls"].median()),
                        "tool_calls_max": int(sm_df["tool_calls"].max()),
                        "tool_calls_min": int(sm_df["tool_calls"].min()),
                        "tool_calls_valid_session_count": len(sm_df),
                        "tool_calls_missing_session_count": 0,
                        "tool_calls_coverage": 1.0,
                        "updated_at_ms": base_ts + 61_000,
                    }
                ]
            ),
        )
        cat_res = session.filter(
            "wt_category_trajectory_stats",
            "dataset = 'secbench-v2' AND level = 'hard'",
        )
        assert len(cat_res) == 1
        assert int(cat_res.iloc[0]["delivered_session_count"]) == 8

        # Phase 7: Ops Job Rename Migration + Cascade Delete + Parquet Export
        id_manifest = session.filter(
            "wt_serving",
            "job_id = 'job-dpo-audit'",
            columns=["id"],
            order_by="id",
        )["id"].tolist()
        assert len(id_manifest) == 4

        quoted_ids = ", ".join(f"'{x}'" for x in id_manifest)
        migrating_df = session.filter(
            "wt_serving",
            f"job_id = 'job-dpo-audit' AND id IN ({quoted_ids})",
        )
        migrating_df["job_id"] = "job-dpo-audit-v2"
        session.upsert("wt_serving", ["job_id", "id"], migrating_df)
        session.delete("wt_serving", "job_id = 'job-dpo-audit'")
        assert len(session.filter("wt_serving", "job_id = 'job-dpo-audit'")) == 0
        assert len(session.filter("wt_serving", "job_id = 'job-dpo-audit-v2'")) == 4
        assert session.has_unindexed("wt_serving") is False

        pq_dir = tmp_path / "rl_train_parquet"
        pq_files = session.export_parquet(
            "wt_serving",
            str(pq_dir),
            query="job_id = 'job-rl-cve' AND is_trainable = true",
            columns=["job_id", "session_id", "step_id", "messages", "response", "step_reward", "reward", "tags"],
            order_by=["job_id", "id"],
            max_rows_per_file=15,
        )
        assert len(pq_files) == 3
        exported_pa = pq.read_table(pq_dir)
        assert exported_pa.num_rows == 31
    finally:
        session._drop_database_for_test()
        metrics_summary = session.shutdown()

    assert metrics_summary["model"] == "metrics"
    assert metrics_summary["total_errors"] == 0
    assert metrics_summary["by_api"]["upsert"]["calls_total"] >= 10
    assert metrics_summary["by_api"]["filter"]["calls_total"] >= 15
