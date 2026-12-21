from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pytest
from dldb.doris.session import DorisSession

WT_MINI_SCHEMA = pa.schema(
    [
        pa.field("dataset_type", pa.string(), nullable=False),
        pa.field("dt", pa.string(), nullable=False),
        pa.field("id", pa.string(), nullable=False),
        pa.field("created_at", pa.int64(), nullable=False),
        pa.field("source_updated_at", pa.int64(), nullable=False),
        pa.field("job_id", pa.string(), nullable=True),
        pa.field("sub_job_id", pa.string(), nullable=True),
        pa.field("step_reward", pa.float32()),
        pa.field("messages", pa.large_string()),
        pa.field("tags", pa.list_(pa.string())),
        pa.field("role", pa.string(), nullable=True),
    ]
)


def _mock_resp(status_code: int = 200, json_data: dict | None = None, headers: dict | None = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = dict(headers or {})
    resp.json.return_value = dict(json_data or {})
    resp.text = str(json_data or "")
    return resp


def test_stream_load_async_group_commit_waits_until_visible_and_preserves_basic_auth():
    from dldb.doris.config import DorisConnectionConfig
    from dldb.doris.stream_load import DorisStreamLoader

    cfg = DorisConnectionConfig(
        host="172.31.41.13",
        query_port=9030,
        http_port=8030,
        user="root",
        password="secret",
        database="dldb_test",
        group_commit_mode="async_mode",
    )
    loader = DorisStreamLoader(cfg)

    redirect_resp = _mock_resp(
        307,
        headers={"Location": "http://172.31.41.14:8040/api/dldb_test/wt_landing/_stream_load"},
    )
    put_ok_resp = _mock_resp(
        200,
        {
            "Status": "Success",
            "GroupCommit": True,
            "Label": "group_commit_1001",
            "NumberLoadedRows": 2,
            "NumberFilteredRows": 0,
        },
    )
    # Simulate transient UNKNOWN (e.g. follower FE lag) -> PREPARE -> VISIBLE
    state_seq = [
        _mock_resp(200, {"status": "Success", "data": "UNKNOWN"}),
        _mock_resp(200, {"status": "Success", "data": "PREPARE"}),
        _mock_resp(200, {"status": "Success", "data": "VISIBLE"}),
    ]

    put_calls = []
    get_calls = []

    def fake_put(url, *, data=None, headers=None, auth=None, allow_redirects=True, timeout=None):
        put_calls.append(
            {
                "url": url,
                "headers": dict(headers or {}),
                "auth": auth,
                "allow_redirects": allow_redirects,
            }
        )
        return redirect_resp if len(put_calls) == 1 else put_ok_resp

    def fake_get(url, *, params=None, auth=None, timeout=None):
        get_calls.append({"url": url, "params": dict(params or {}), "auth": auth})
        return state_seq[min(len(get_calls) - 1, len(state_seq) - 1)]

    with (
        patch("requests.Session.put", side_effect=fake_put),
        patch("requests.Session.get", side_effect=fake_get),
    ):
        loader.load_json_bytes(
            table_name="wt_landing",
            payload=b'[{"job_id":"j1","id":"1"}]',
            columns=["job_id", "id"],
            partial_columns=False,
            use_group_commit=True,
        )

    assert len(put_calls) == 2
    assert put_calls[0]["auth"] == ("root", "secret")
    assert put_calls[0]["headers"]["group_commit"] == "async_mode"
    assert put_calls[1]["auth"] == ("root", "secret")
    # Must NOT stop on UNKNOWN; must poll all 3 times until VISIBLE!
    assert len(get_calls) == 3
    assert get_calls[0]["params"] == {"label": "group_commit_1001"}
    assert loader.has_pending("wt_landing") is False


def test_stream_load_unknown_never_treated_as_success_and_close_raises():
    from dldb.doris.config import DorisConnectionConfig
    from dldb.doris.stream_load import DorisStreamLoader

    cfg = DorisConnectionConfig(
        host="172.31.41.13",
        database="dldb_test",
        group_commit_mode="async_mode",
        visibility_timeout_s=0.08,
    )
    loader = DorisStreamLoader(cfg)

    put_ok = _mock_resp(
        200,
        {
            "Status": "Success",
            "GroupCommit": True,
            "Label": "gc_stuck_unknown",
            "NumberLoadedRows": 1,
            "NumberFilteredRows": 0,
        },
    )
    unknown_state = _mock_resp(200, {"status": "Success", "data": "UNKNOWN"})

    with (
        patch("requests.Session.put", return_value=put_ok),
        patch("requests.Session.get", return_value=unknown_state),
    ):
        with pytest.raises(TimeoutError, match="last_state='UNKNOWN'"):
            loader.load_arrow_bytes(table_name="wt_landing", payload=b"arrow_bytes")

        # Unconfirmed label remains pending, and close() must NOT silently swallow it!
        assert loader.has_pending("wt_landing") is True
        with pytest.raises(TimeoutError):
            loader.close()


def test_stream_load_publish_timeout_and_aborted_states():
    from dldb.doris.config import DorisConnectionConfig
    from dldb.doris.stream_load import DorisStreamLoader

    cfg = DorisConnectionConfig(
        host="172.31.41.13",
        database="dldb_test",
        group_commit_mode="off_mode",
    )
    loader = DorisStreamLoader(cfg)

    # 1. Non-GC Publish Timeout must track label and wait until VISIBLE
    pub_timeout_resp = _mock_resp(
        200,
        {
            "Status": "Publish Timeout",
            "Label": "dldb_sl_pub_1",
            "NumberLoadedRows": 5,
            "NumberFilteredRows": 0,
        },
    )
    get_states = [
        _mock_resp(200, {"data": "COMMITTED"}),
        _mock_resp(200, {"data": "VISIBLE"}),
    ]
    idx = {"n": 0}

    def fake_get(*args, **kwargs):
        res = get_states[min(idx["n"], len(get_states) - 1)]
        idx["n"] += 1
        return res

    with (
        patch("requests.Session.put", return_value=pub_timeout_resp),
        patch("requests.Session.get", side_effect=fake_get),
    ):
        loader.load_arrow_bytes(table_name="wt_landing", payload=b"abc", use_group_commit=False)
    assert idx["n"] == 2
    assert loader.has_pending("wt_landing") is False

    # 2. ABORTED state during async wait must immediately raise RuntimeError
    cfg_async = DorisConnectionConfig(
        host="172.31.41.13",
        database="dldb_test",
        group_commit_mode="async_mode",
    )
    loader_async = DorisStreamLoader(cfg_async)
    gc_resp = _mock_resp(
        200,
        {
            "Status": "Success",
            "GroupCommit": True,
            "Label": "gc_aborted_1",
            "NumberLoadedRows": 1,
            "NumberFilteredRows": 0,
        },
    )
    aborted_resp = _mock_resp(200, {"data": "ABORTED", "msg": "disk full"})
    with (
        patch("requests.Session.put", return_value=gc_resp),
        patch("requests.Session.get", return_value=aborted_resp),
    ):
        with pytest.raises(RuntimeError, match="ABORTED"):
            loader_async.load_arrow_bytes(table_name="wt_landing", payload=b"abc")


def test_stream_load_singleflight_coalesces_concurrent_same_label_polls():
    from dldb.doris.config import DorisConnectionConfig
    from dldb.doris.stream_load import DorisStreamLoader

    cfg = DorisConnectionConfig(
        host="172.31.41.13",
        database="dldb_test",
        group_commit_mode="async_mode",
    )
    loader = DorisStreamLoader(cfg)
    barrier = threading.Barrier(6)
    poll_count = {"n": 0}
    lock = threading.Lock()

    def fake_get(*args, **kwargs):
        with lock:
            poll_count["n"] += 1
            cur = poll_count["n"]
        time.sleep(0.03)
        return _mock_resp(200, {"data": "PREPARE" if cur == 1 else "VISIBLE"})

    def worker():
        loader._add_pending_label("wt_landing", "shared_gc_lbl")
        barrier.wait()
        loader._await_label_visible("wt_landing", "shared_gc_lbl")

    with patch("requests.Session.get", side_effect=fake_get):
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(worker) for _ in range(6)]
            for f in futs:
                f.result()

    # 6 threads sharing 1 label must coalesce into 2 total polls (PREPARE -> VISIBLE), not 12!
    assert poll_count["n"] == 2
    assert loader.has_pending("wt_landing") is False


def test_stream_load_auto_bypasses_group_commit_above_max_bytes():
    from dldb.doris.config import DorisConnectionConfig
    from dldb.doris.stream_load import DorisStreamLoader

    cfg = DorisConnectionConfig.from_uri(
        "doris://root:@172.31.41.13:9030/dldb_test?group_commit=async_mode&group_commit_max_bytes=128"
    )
    loader = DorisStreamLoader(cfg)

    redirect_resp = _mock_resp(
        307,
        headers={"Location": "http://172.31.41.14:8040/api/dldb_test/wt_landing/_stream_load"},
    )
    gc_ok = _mock_resp(
        200,
        {"Status": "Success", "GroupCommit": True, "Label": "gc_small", "NumberLoadedRows": 1, "NumberFilteredRows": 0},
    )
    direct_ok = _mock_resp(
        200,
        {"Status": "Success", "Label": "dldb_sl_large", "NumberLoadedRows": 1, "NumberFilteredRows": 0},
    )
    calls = []

    def fake_put(url, *, data=None, headers=None, auth=None, allow_redirects=True, timeout=None):
        calls.append({"url": url, "headers": dict(headers or {})})
        if len(calls) % 2 == 1:
            return redirect_resp
        return gc_ok if len(calls) == 2 else direct_ok

    with (
        patch("requests.Session.put", side_effect=fake_put),
        patch("requests.Session.get", return_value=_mock_resp(200, {"data": "VISIBLE"})),
    ):
        loader.load_arrow_bytes(table_name="wt_landing", payload=b"x" * 64)
        loader.load_arrow_bytes(table_name="wt_landing", payload=b"x" * 256)

    assert calls[0]["headers"]["group_commit"] == "async_mode"
    assert "label" not in calls[0]["headers"]
    assert "group_commit" not in calls[2]["headers"]
    assert calls[2]["headers"]["label"].startswith("dldb_sl_")


@pytest.mark.doris_e2e
def test_e2e_add_cross_session_immediate_visibility_and_null_key_guard(doris_session):
    doris_session.create_table(
        "wt_landing",
        WT_MINI_SCHEMA,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id", "id"],
        buckets=8,
    )

    # Null value in unique_keys must be rejected immediately
    bad_df = pd.DataFrame(
        {
            "dataset_type": ["rl"],
            "dt": ["20261204"],
            "id": ["row-bad"],
            "created_at": [1000],
            "source_updated_at": [2000],
            "job_id": [None],
            "sub_job_id": ["job-1#0"],
            "step_reward": [0.0],
            "messages": ["{}"],
            "tags": [[]],
            "role": ["user"],
        }
    )
    with pytest.raises(ValueError, match="Unique key column 'job_id' cannot contain null"):
        doris_session.add("wt_landing", bad_df)

    # Legacy logical partition argument must be rejected
    with pytest.raises(ValueError, match="does not accept logical partition"):
        doris_session.add("wt_landing", bad_df.assign(job_id="job-1"), partition=3)

    big_msg = '{"trace":"' + ("x" * (2 * 1024 * 1024)) + '"}'
    df = pd.DataFrame(
        {
            "dataset_type": ["rl", "rl"],
            "dt": ["20261204", "20261204"],
            "id": ["row-1", "row-2"],
            "created_at": [1000, 1001],
            "source_updated_at": [2000, 2001],
            "job_id": ["job-1", "job-1"],
            "sub_job_id": ["job-1#0", "job-1#1"],
            "step_reward": [0.25, None],
            "messages": [big_msg, None],
            "tags": [["cve", "linux"], []],
            "role": ["assistant", None],
        }
    )
    doris_session.add("wt_landing", df)

    # Immediately read from an independent DorisSession WITHOUT checkout_latest=True!
    independent_reader = DorisSession(doris_session.doris_config, auto_create_db=False)
    try:
        assert independent_reader.count_rows("wt_landing") == 2
        res = independent_reader.filter("wt_landing", "id = 'row-1'")
        assert len(res) == 1
        assert res.iloc[0]["messages"] == big_msg
        assert list(res.iloc[0]["tags"]) == ["cve", "linux"]
    finally:
        independent_reader.shutdown()

    arrow_batch = pa.Table.from_pydict(
        {
            "dataset_type": ["sft"],
            "dt": ["20261204"],
            "id": ["row-3"],
            "created_at": [1002],
            "source_updated_at": [2002],
            "job_id": ["job-1"],
            "sub_job_id": ["job-1#0"],
            "step_reward": [1.0],
            "messages": ['{"ok":true}'],
            "tags": [["sft"]],
            "role": ["user"],
        },
        schema=WT_MINI_SCHEMA,
    )
    doris_session.add("wt_landing", arrow_batch)
    assert doris_session.count_rows("wt_landing") == 3
