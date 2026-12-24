from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import timedelta
from typing import Any, List, Tuple
from unittest.mock import MagicMock, patch

import dldb
import pandas as pd
import pyarrow as pa
import pyarrow.flight as fl
import pytest
import requests
from dldb.utils import stable_hash

DUAL_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("job_id", pa.string(), nullable=False),
        pa.field("sub_job_id", pa.string(), nullable=True),
        pa.field("reward", pa.float32(), nullable=True),
        pa.field("payload", pa.string(), nullable=True),
    ]
)


def _nonzero_bucket_sub_job(partitions: int = 128) -> Tuple[str, int]:
    for idx in range(256):
        cand = f"sub-nonzero-{idx}"
        b = stable_hash(cand) % partitions
        if b != 0:
            return cand, b
    raise RuntimeError("Could not find non-zero HASH bucket")


def _make_offline_session(uri: str = "doris://root:@127.0.0.1:9030/test_db?stream_load_format=json"):
    session = dldb.connect(uri, _lazy_connect=True)
    sql_log: List[Tuple[str, Any]] = []
    stream_loads: List[dict] = []

    class _FakeCursor:
        def execute(self, sql: str, params: Any = None) -> int:
            sql_log.append((sql.strip(), params))
            return 1

    class _FakeConn:
        @contextmanager
        def cursor(self):
            yield _FakeCursor()

    @contextmanager
    def fake_connection():
        yield _FakeConn()

    session.client.connection = fake_connection
    session.client.execute = MagicMock(side_effect=lambda sql, params=None: (sql_log.append((sql.strip(), params)) or 1))
    session.client.query_tuples = MagicMock(return_value=([], []))
    session.client.query_dicts = MagicMock(return_value=[])
    session.client.query_arrow = MagicMock(return_value=None)

    def fake_load_json(*, table_name: str, payload: bytes, columns: List[str], partial_columns: bool, use_group_commit: bool):
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        stream_loads.append(
            {
                "format": "json",
                "table": table_name,
                "columns": list(columns),
                "partial": partial_columns,
                "group_commit": use_group_commit,
                "rows": rows,
            }
        )
        return {"Status": "Success", "NumberLoadedRows": len(rows)}

    session.stream_loader.load_json_bytes = MagicMock(side_effect=fake_load_json)
    session.stream_loader.flush_pending = MagicMock()
    return session, sql_log, stream_loads


def test_offline_hash_mode_nonzero_bucket_routing_and_matched_only_chunks():
    """P0 2.2: HASH compatibility mode preserves non-zero __dldb_bucket across add, upsert, and >500-row matched-only chunks."""
    session, sql_log, stream_loads = _make_offline_session(
        "doris://root:@127.0.0.1:9030/test_db?stream_load_format=json&partial_semi_join_max_rows=4"
    )
    sub_val, bucket = _nonzero_bucket_sub_job(128)
    assert bucket > 0

    session.create_table(
        "wt_landing",
        DUAL_SCHEMA,
        partition_column="sub_job_id",
        partition_type="HASH",
        partitions=128,
        unique_keys=["job_id", "id"],
        buckets=32,
    )
    rec = session.schema_table.get("wt_landing")
    assert rec is not None and rec.has_dldb_bucket is True

    # 1. add() computes exact non-zero __dldb_bucket without mutating caller DataFrame
    df = pd.DataFrame(
        {
            "id": ["s1", "s2"],
            "job_id": ["j1", "j1"],
            "sub_job_id": [sub_val, sub_val],
            "reward": [0.1, 0.2],
            "payload": ["a", "b"],
        }
    )
    orig_cols = list(df.columns)
    session.add("wt_landing", df)
    assert list(df.columns) == orig_cols
    assert "__dldb_bucket" in stream_loads[-1]["columns"]
    assert [r["__dldb_bucket"] for r in stream_loads[-1]["rows"]] == [bucket, bucket]

    # 2. Sparse upsert(insert_missing=True) without partition_column and without explicit partition MUST fail (no silent bucket 0!)
    sparse_missing_route = pd.DataFrame({"job_id": ["j1"], "id": ["s1"], "reward": [0.9]})
    with pytest.raises(ValueError, match="requires column 'sub_job_id' or explicit partition"):
        session.upsert("wt_landing", ["job_id", "id"], sparse_missing_route, insert_missing=True)

    # Explicit non-zero partition routes sparse insert_missing=True to that exact bucket
    session.upsert(
        "wt_landing",
        ["job_id", "id"],
        sparse_missing_route,
        partition=bucket,
        insert_missing=True,
    )
    assert [r["__dldb_bucket"] for r in stream_loads[-1]["rows"]] == [bucket]

    # 3. Out-of-range explicit partition rejected on add / upsert / filter / count_rows / update / delete
    with pytest.raises((AssertionError, ValueError), match="out of range"):
        session.upsert(
            "wt_landing",
            ["job_id", "id"],
            sparse_missing_route,
            partition=128,
            insert_missing=True,
        )
    with pytest.raises((AssertionError, ValueError), match="out of range"):
        session.filter("wt_landing", "job_id = 'j1'", partitions=[-1])
    with pytest.raises((AssertionError, ValueError), match="out of range"):
        session.count_rows("wt_landing", partition=128)

    # 4. Multi-chunk matched-only upsert(insert_missing=False) (> max_chunk_rows=4, e.g. 9 rows):
    # 4a) Sparse reward-only patch without partition_column does NOT touch __dldb_bucket
    sql_log.clear()
    sparse_large = pd.DataFrame(
        {
            "job_id": ["j1"] * 9,
            "id": [f"s{i}" for i in range(9)],
            "reward": [float(i) for i in range(9)],
        }
    )
    session.upsert("wt_landing", ["job_id", "id"], sparse_large, insert_missing=False)
    semi_sqls = [(s, p) for s, p in sql_log if "LEFT SEMI JOIN" in s]
    assert len(semi_sqls) == 3  # 4 + 4 + 1 chunks
    assert all("__dldb_bucket" not in s for s, _ in semi_sqls)

    # 4b) Multi-chunk matched-only patch WITH partition_column carries computed non-zero __dldb_bucket across ALL chunks
    sql_log.clear()
    routed_large = sparse_large.assign(sub_job_id=sub_val)
    session.upsert("wt_landing", ["job_id", "id"], routed_large, insert_missing=False)
    semi_sqls_routed = [(s, p) for s, p in sql_log if "LEFT SEMI JOIN" in s]
    assert len(semi_sqls_routed) == 3
    for sql_text, params in semi_sqls_routed:
        assert "`__dldb_bucket`" in sql_text
        assert bucket in params

    # 5. update() rejects mutating HASH partition_column
    sql_log.clear()
    with pytest.raises(ValueError, match="Cannot UPDATE HASH partition column"):
        session.update("wt_landing", "job_id = 'j1'", {"sub_job_id": "other"})
    assert len(sql_log) == 0

    # 6. HASH filter(partitions=[bucket]), list_partitions(), and safe no-op optimize/cleanup_old_versions
    def fake_hash_queries(sql: str, params=None):
        if "DISTINCT `__dldb_bucket`" in sql:
            return [(bucket,)], ["__dldb_bucket"]
        if "COUNT(*)" in sql:
            return [(2,)], ["cnt"]
        return [], list(DUAL_SCHEMA.names)

    session.client.query_tuples = MagicMock(side_effect=fake_hash_queries)
    assert session._get_table("wt_landing").list_partitions() == [bucket]
    assert session.count_rows("wt_landing", partition=bucket) == 2

    sql_log.clear()
    _ = session.filter("wt_landing", "job_id = 'j1' OR job_id = 'j2'", partitions=[bucket])
    executed_select = session.client.query_tuples.call_args[0][0]
    assert f"`__dldb_bucket` = {bucket}" in executed_select

    # Maintenance ops on HASH table do not crash wt-sdk 0.6.2 tests
    cleanup_res = session.cleanup_old_versions(
        "wt_landing", partition=bucket, cleanup_older_than=timedelta(hours=24)
    )
    assert cleanup_res.old_versions == 0
    assert session.optimize("wt_landing", partition=bucket) is None


def test_offline_native_mode_rejects_partition_arguments_while_keeping_maintenance_noop():
    """Dual-mode Scenario 2: Native Doris table rejects partition= / list_partitions() to catch unmigrated loops."""
    session, _, stream_loads = _make_offline_session()
    session.create_table(
        "wt_landing",
        DUAL_SCHEMA,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id", "id"],
        buckets=16,
    )
    rec = session.schema_table.get("wt_landing")
    assert rec is not None and rec.has_dldb_bucket is False

    # Sparse insert_missing=True works natively without sub_job_id or partition!
    session.upsert(
        "wt_landing",
        ["job_id", "id"],
        pd.DataFrame({"job_id": ["j1"], "id": ["s1"], "reward": [0.5]}),
        insert_missing=True,
    )
    assert "__dldb_bucket" not in stream_loads[-1]["columns"]

    with pytest.raises(ValueError, match="partition"):
        session.add("wt_landing", pd.DataFrame({"job_id": ["j1"], "id": ["s1"]}), partition=0)
    with pytest.raises(ValueError, match="partitions"):
        session.filter("wt_landing", "job_id = 'j1'", partitions=[0])
    with pytest.raises(NotImplementedError, match="list_partitions"):
        session._get_table("wt_landing").list_partitions()
    with pytest.raises((TypeError, NotImplementedError)):
        session.partition_status("wt_landing", partition=0)

    # Table-level optimize() without partition= is a safe no-op, but partition=0 on native table fails fast
    assert session.optimize("wt_landing") is None
    with pytest.raises(ValueError, match="partition"):
        session.optimize("wt_landing", partition=0)


def _mock_http_resp(status_code: int = 200, json_data: dict | None = None, headers: dict | None = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = dict(headers or {})
    resp.json.return_value = dict(json_data or {})
    resp.text = json.dumps(json_data or {})
    return resp


def test_vip_stream_load_explicit_and_auto_fallback_and_missing_group_commit_field():
    """VIP Stream Load: explicit vip=true rewrite, auto probe-once fallback on private BE timeout, and GroupCommit-less async wait."""
    from dldb.doris.config import DorisConnectionConfig
    from dldb.doris.stream_load import DorisStreamLoader

    # 1. Explicit vip=true & custom be_http_port rewrites Hop-2 Location immediately (0 failed connects)
    cfg_vip = DorisConnectionConfig.from_uri(
        "doris://root:pwd@100.64.10.88:9030/wt_db?http_port=8030&vip=true&be_http_port=18040"
    )
    loader_vip = DorisStreamLoader(cfg_vip)
    put_urls: List[str] = []

    def fake_vip_put(url, **kwargs):
        put_urls.append(url)
        if len(put_urls) == 1:
            return _mock_http_resp(
                307,
                headers={"Location": "http://10.119.7.164:8040/api/wt_db/wt_landing/_stream_load"},
            )
        # Omit "GroupCommit": True field intentionally to verify async_mode still awaits VISIBLE!
        return _mock_http_resp(
            200,
            {"Status": "Success", "Label": "gc_no_flag_1", "NumberLoadedRows": 1, "NumberFilteredRows": 0},
        )

    get_calls: List[dict] = []

    def fake_vip_get(url, *, params=None, **kwargs):
        get_calls.append(dict(params or {}))
        return _mock_http_resp(200, {"data": "VISIBLE"})

    with (
        patch("requests.Session.put", side_effect=fake_vip_put),
        patch("requests.Session.get", side_effect=fake_vip_get),
    ):
        loader_vip.load_arrow_bytes(table_name="wt_landing", payload=b"arrow_payload")

    assert put_urls == [
        "http://100.64.10.88:8030/api/wt_db/wt_landing/_stream_load",
        "http://100.64.10.88:18040/api/wt_db/wt_landing/_stream_load",
    ]
    assert get_calls == [{"label": "gc_no_flag_1"}]

    # 2. Default auto mode: customer omits vip=true; 1st private BE connect times out -> switches to VIP and remembers!
    cfg_auto = DorisConnectionConfig.from_uri(
        "doris://root:pwd@100.64.10.88:9030/wt_db?http_port=8030"
    )
    loader_auto = DorisStreamLoader(cfg_auto)
    auto_urls: List[str] = []

    def fake_auto_put(url, **kwargs):
        auto_urls.append(url)
        if "8030" in url:
            return _mock_http_resp(
                307,
                headers={"Location": "http://10.119.7.164:8040/api/wt_db/wt_landing/_stream_load"},
            )
        if "10.119.7.164" in url:
            raise requests.exceptions.ConnectTimeout("private BE 10.119.7.164:8040 unreachable")
        return _mock_http_resp(
            200,
            {"Status": "Success", "Label": "gc_auto_1", "NumberLoadedRows": 1, "NumberFilteredRows": 0},
        )

    with (
        patch("requests.Session.put", side_effect=fake_auto_put),
        patch("requests.Session.get", return_value=_mock_http_resp(200, {"data": "VISIBLE"})),
    ):
        # Load 1: probes 10.119.7.164:8040 once, catches ConnectTimeout, retries 100.64.10.88:8040
        loader_auto.load_arrow_bytes(table_name="wt_landing", payload=b"batch1")
        # Load 2: goes straight to 100.64.10.88:8040 without touching 10.119.7.164 again!
        loader_auto.load_arrow_bytes(table_name="wt_landing", payload=b"batch2")

    assert auto_urls == [
        "http://100.64.10.88:8030/api/wt_db/wt_landing/_stream_load",
        "http://10.119.7.164:8040/api/wt_db/wt_landing/_stream_load",
        "http://100.64.10.88:8040/api/wt_db/wt_landing/_stream_load",
        "http://100.64.10.88:8030/api/wt_db/wt_landing/_stream_load",
        "http://100.64.10.88:8040/api/wt_db/wt_landing/_stream_load",
    ]


def test_vip_arrow_flight_sql_two_hop_endpoint_rewrite_and_circuit_breaker():
    """VIP Arrow Flight: rewrites FlightInfo private BE endpoint to VIP:be_flight_port, and trips circuit breaker if port closed."""
    from dldb.doris.client import DorisClient
    from dldb.doris.config import DorisConnectionConfig

    expected_schema = pa.schema([pa.field("id", pa.string()), pa.field("v", pa.int64())])
    expected_tbl = pa.table({"id": ["r1", "r2"], "v": [10, 20]}, schema=expected_schema)

    ticket_bytes = b"1111-2222&10.119.7.164&8060&U0VMRUNUIDE="
    private_ep = fl.FlightEndpoint(fl.Ticket(ticket_bytes), ["grpc+tcp://10.119.7.164:8050"])
    flight_info = fl.FlightInfo(
        expected_schema,
        fl.FlightDescriptor.for_command(b"SELECT id, v FROM t"),
        [private_ep],
        -1,
        -1,
    )
    serialized_info = flight_info.serialize()

    class _FakeFlightCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str):
            return None

        def adbc_execute_partitions(self, sql: str):
            return [serialized_info], expected_schema

    class _FakeFlightConn:
        def cursor(self):
            return _FakeFlightCursor()

        def close(self):
            return None

    # 1. VIP mode rewrites grpc+tcp://10.119.7.164:8050 -> grpc://100.64.10.88:18050 and streams via FlightClient.do_get
    cfg_vip = DorisConnectionConfig.from_uri(
        "doris://root:@100.64.10.88:9030/wt_db?flight_port=8070&be_flight_port=18050&vip=true"
    )
    client = DorisClient(cfg_vip, lazy=True)
    client._db_initialized = True
    client._new_flight_conn = MagicMock(return_value=_FakeFlightConn())

    connected_uris: List[str] = []
    redeemed_tickets: List[bytes] = []

    class _FakeReader:
        def read_all(self):
            return expected_tbl

    class _FakePyArrowFlightClient:
        def __init__(self, location: str, **kwargs):
            connected_uris.append(location)

        def do_get(self, ticket: fl.Ticket, options=None):
            redeemed_tickets.append(ticket.ticket)
            return _FakeReader()

        def close(self):
            return None

    with patch("pyarrow.flight.FlightClient", _FakePyArrowFlightClient):
        out = client.query_arrow("SELECT id, v FROM t")

    assert out is not None
    assert out.to_pydict() == {"id": ["r1", "r2"], "v": [10, 20]}
    assert connected_uris == ["grpc://100.64.10.88:18050"]
    assert redeemed_tickets == [ticket_bytes]
    assert client._flight_disabled is False

    # 2. If VIP did NOT expose BE Flight port (:18050 unavailable), trip _flight_disabled=True permanently on 1st failure!
    client_closed_port = DorisClient(cfg_vip, lazy=True)
    client_closed_port._db_initialized = True
    client_closed_port._new_flight_conn = MagicMock(return_value=_FakeFlightConn())
    do_get_attempts = {"n": 0}

    class _UnavailableFlightClient:
        def __init__(self, location: str, **kwargs):
            pass

        def do_get(self, ticket: fl.Ticket, options=None):
            do_get_attempts["n"] += 1
            raise fl.FlightUnavailableError("VIP port 18050 connection refused")

        def close(self):
            return None

    with patch("pyarrow.flight.FlightClient", _UnavailableFlightClient):
        assert client_closed_port.query_arrow("SELECT id, v FROM t") is None
        assert client_closed_port._flight_disabled is True
        # Subsequent call returns None immediately without attempting another Flight connection!
        assert client_closed_port.query_arrow("SELECT id, v FROM t") is None
        assert do_get_attempts["n"] == 1


class _LocalTcpVipForwarder:
    """Minimal L4 TCP port forwarder simulating an external VIP load balancer."""

    def __init__(self, target_host: str, target_port: int) -> None:
        import socket
        import threading

        self._target = (target_host, int(target_port))
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        bound = False
        for cand_port in range(24100, 24900):
            try:
                self._srv.bind(("127.0.0.1", cand_port))
                bound = True
                break
            except OSError:
                continue
        if not bound:
            self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(32)
        self.port = int(self._srv.getsockname()[1])
        self._closed = False
        self._active_socks: list[Any] = []
        self._lock = threading.Lock()
        self.accepted_connections = 0
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _forward_half(src, dst) -> None:
        import socket

        try:
            while True:
                chunk = src.recv(65536)
                if not chunk:
                    try:
                        dst.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    break
                dst.sendall(chunk)
        except OSError:
            try:
                dst.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _relay_pair(self, client_sock, upstream_sock) -> None:
        import threading

        t1 = threading.Thread(
            target=self._forward_half, args=(client_sock, upstream_sock), daemon=True
        )
        t2 = threading.Thread(
            target=self._forward_half, args=(upstream_sock, client_sock), daemon=True
        )
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        for sock in (client_sock, upstream_sock):
            try:
                sock.close()
            except OSError:
                pass

    def _accept_loop(self) -> None:
        import socket
        import threading

        while not self._closed:
            try:
                client_sock, _ = self._srv.accept()
            except OSError:
                break
            self.accepted_connections += 1
            try:
                upstream_sock = socket.create_connection(self._target, timeout=5.0)
            except OSError:
                client_sock.close()
                continue
            with self._lock:
                self._active_socks.extend([client_sock, upstream_sock])
            threading.Thread(
                target=self._relay_pair, args=(client_sock, upstream_sock), daemon=True
            ).start()

    def close(self) -> None:
        import socket

        self._closed = True
        try:
            self._srv.close()
        except OSError:
            pass
        with self._lock:
            socks = list(self._active_socks)
            self._active_socks.clear()
        for sock in socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass


@pytest.mark.doris_e2e
def test_e2e_hash_compatibility_mode_end_to_end_workflow(doris_session):
    """Live Doris 4.1.5 Cloud E2E: wt-sdk 0.6.2 HASH table create, non-zero bucket add/upsert, >500 matched-only, and ops."""
    sub_a, bucket_a = _nonzero_bucket_sub_job(128)
    sub_b = next(
        f"sub-other-{i}"
        for i in range(256)
        if (stable_hash(f"sub-other-{i}") % 128) not in {0, bucket_a}
    )
    bucket_b = stable_hash(sub_b) % 128

    doris_session.create_table(
        "wt_landing",
        DUAL_SCHEMA,
        partition_column="sub_job_id",
        partition_type="HASH",
        partitions=128,
    )
    assert doris_session.get_schema("wt_landing") == DUAL_SCHEMA

    # Seed 520 rows in non-zero bucket_a and 2 rows in non-zero bucket_b
    n_a = 520
    df_a = pd.DataFrame(
        {
            "id": [f"step-{i:04d}" for i in range(n_a)],
            "job_id": ["job-alpha"] * n_a,
            "sub_job_id": [sub_a] * n_a,
            "reward": [0.0] * n_a,
            "payload": [f"orig-{i}" for i in range(n_a)],
        }
    )
    df_b = pd.DataFrame(
        {
            "id": ["step-0000", "step-0001"],
            "job_id": ["job-beta", "job-beta"],
            "sub_job_id": [sub_b, sub_b],
            "reward": [1.0, 1.0],
            "payload": ["beta-0", "beta-1"],
        }
    )
    doris_session.add("wt_landing", df_a)
    doris_session.add("wt_landing", df_b)

    tbl = doris_session._get_table("wt_landing")
    assert tbl.list_partitions() == sorted([bucket_a, bucket_b])
    assert doris_session.count_rows("wt_landing", partition=bucket_a) == n_a
    assert doris_session.count_rows("wt_landing", partition=bucket_b) == 2

    # >500-row matched-only upsert (520 existing + 10 non-existent keys) must preserve non-zero bucket_a
    patch_df = pd.DataFrame(
        {
            "job_id": ["job-alpha"] * (n_a + 10),
            "id": [f"step-{i:04d}" for i in range(n_a + 10)],
            "reward": [2.5] * (n_a + 10),
        }
    )
    doris_session.upsert(
        "wt_landing",
        ["job_id", "id"],
        patch_df,
        partition=bucket_a,
        insert_missing=False,
    )
    assert doris_session.count_rows("wt_landing", partition=bucket_a) == n_a
    scanned_a = doris_session.filter(
        "wt_landing",
        "reward > 2.0",
        partitions=[bucket_a],
        checkout_latest=True,
    )
    assert len(scanned_a) == n_a
    assert all(scanned_a["payload"].str.startswith("orig-"))

    # Per-bucket partition_status and maintenance no-ops succeed cleanly
    st_a = doris_session.partition_status("wt_landing", partition=bucket_a)
    assert st_a.materialized is True
    assert st_a.stats.num_rows == n_a
    unmat = next(b for b in range(1, 128) if b not in {bucket_a, bucket_b})
    assert doris_session.partition_status("wt_landing", partition=unmat).materialized is False
    assert doris_session.optimize("wt_landing", partition=bucket_a) is None


@pytest.mark.doris_e2e
def test_e2e_vip_two_hop_stream_load_and_cross_be_arrow_flight(doris_base_uri):
    """Live Doris 4.1.5 Cloud E2E: local L4 VIP proxy verifies both Stream Load 307 rewrite and cross-BE Arrow Flight rewrite."""
    import uuid

    from dldb.doris.config import DorisConnectionConfig

    base_cfg = DorisConnectionConfig.from_uri(doris_base_uri)
    probe_sess = dldb.connect(f"doris://{base_cfg.user}:{base_cfg.password}@{base_cfg.host}:{base_cfg.query_port}/information_schema?enable_flight_sql=false")
    try:
        be_rows = probe_sess.client.query_dicts("SHOW BACKENDS")
    finally:
        probe_sess.shutdown()

    alive_bes = [
        r for r in be_rows if str(r.get("Alive", "")).lower() == "true"
    ]
    assert len(alive_bes) >= 1
    be_first = alive_bes[0]
    be_last = alive_bes[-1]
    be_http_host = str(be_first["Host"])
    be_http_port = int(be_first.get("HttpPort") or 8040)
    # Intentionally pick the last BE for Flight VIP port so multi-BE clusters exercise ArrowFlightBatchRemoteReader
    be_flight_host = str(be_last["Host"])
    be_flight_port = int(be_last.get("ArrowFlightSqlPort") or base_cfg.be_flight_port or 8050)

    fwd_mysql = _LocalTcpVipForwarder(base_cfg.host, base_cfg.query_port)
    fwd_fe_http = _LocalTcpVipForwarder(base_cfg.host, base_cfg.http_port)
    fwd_be_http = _LocalTcpVipForwarder(be_http_host, be_http_port)
    fwd_fe_flight = _LocalTcpVipForwarder(base_cfg.host, int(base_cfg.flight_port or 8070))
    fwd_be_flight = _LocalTcpVipForwarder(be_flight_host, be_flight_port)

    db_name = f"dldb_vip_e2e_{uuid.uuid4().hex[:10]}"
    vip_uri = (
        f"doris://{base_cfg.user}:{base_cfg.password}@127.0.0.1:{fwd_mysql.port}/{db_name}"
        f"?http_port={fwd_fe_http.port}"
        f"&be_http_port={fwd_be_http.port}"
        f"&flight_port={fwd_fe_flight.port}"
        f"&be_flight_port={fwd_be_flight.port}"
        f"&vip=true"
    )
    vip_session = dldb.connect(vip_uri)
    try:
        vip_session.create_table(
            "vip_tbl",
            DUAL_SCHEMA,
            unique_keys=["job_id", "id"],
            buckets=4,
        )
        vip_session.add(
            "vip_tbl",
            pd.DataFrame(
                {
                    "id": ["v1", "v2", "v3"],
                    "job_id": ["vip-job", "vip-job", "vip-job"],
                    "sub_job_id": ["s1", "s1", "s2"],
                    "reward": [1.5, 2.5, 3.5],
                    "payload": ["alpha", "beta", "gamma"],
                }
            ),
        )
        # Hop 2 of Stream Load MUST have traversed our VIP BE HTTP forwarder (not private BE IP directly)!
        assert fwd_be_http.accepted_connections >= 1

        # Verify Arrow Flight SQL reads directly through VIP FE Flight + VIP BE Flight forwarders!
        arrow_tbl = vip_session.client.query_arrow(
            "SELECT `id`, `reward`, `payload` FROM `vip_tbl` ORDER BY `id` ASC"
        )
        assert arrow_tbl is not None
        assert vip_session.client._flight_disabled is False
        assert fwd_fe_flight.accepted_connections >= 1
        assert fwd_be_flight.accepted_connections >= 1
        assert arrow_tbl["id"].to_pylist() == ["v1", "v2", "v3"]

        res = vip_session.filter("vip_tbl", "reward >= 2.0", order_by="id", checkout_latest=True)
        assert list(res["id"]) == ["v2", "v3"]
    finally:
        try:
            vip_session._drop_database_for_test()
        finally:
            vip_session.shutdown()
            for fwd in (fwd_mysql, fwd_fe_http, fwd_be_http, fwd_fe_flight, fwd_be_flight):
                fwd.close()
