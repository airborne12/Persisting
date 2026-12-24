from __future__ import annotations

import io
import json
import math
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import requests
from dldb.doris.client import quote_ident
from dldb.doris.config import DorisConnectionConfig, DorisEndpointRouter
from dldb.doris.schema import HIDDEN_BUCKET_COL
from requests.adapters import HTTPAdapter


def _normalize_json_value(val: Any) -> Any:
    if val is None or val is pd.NA:
        return None
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(val, np.floating):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.ndarray):
        return [_normalize_json_value(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [_normalize_json_value(x) for x in val]
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="replace")
    return val


def dataframe_to_jsonl_bytes(
    df: pd.DataFrame,
    columns: Sequence[str],
    *,
    extra_col: Optional[Tuple[str, Sequence[Any]]] = None,
) -> bytes:
    if len(df) == 0:
        return b""
    proj_cols = [c for c in columns if extra_col is None or c != extra_col[0]]
    sub = df[proj_cols]
    if extra_col is not None:
        sub = sub.copy(deep=False)
        sub[extra_col[0]] = extra_col[1]
        sub = sub[list(columns)]
    text = sub.to_json(orient="records", lines=True, force_ascii=False)
    return text.encode("utf-8") if text else b""


def columns_dict_to_jsonl_bytes(col_data: Dict[str, List[Any]], columns: Sequence[str]) -> bytes:
    if not columns:
        return b""
    n_rows = len(col_data[columns[0]])
    if n_rows == 0:
        return b""

    norm_cols = {c: [_normalize_json_value(v) for v in col_data[c]] for c in columns}
    lines: List[str] = []
    dumps = json.dumps
    for idx in range(n_rows):
        row_obj = {c: norm_cols[c][idx] for c in columns}
        lines.append(dumps(row_obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _doris_wire_arrow_type(pa_type: pa.DataType) -> Optional[pa.DataType]:
    if pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type):
        return pa_type
    if pa.types.is_boolean(pa_type):
        return pa.bool_()
    if pa.types.is_int8(pa_type):
        return pa.int8()
    if pa.types.is_int16(pa_type):
        return pa.int16()
    if pa.types.is_int32(pa_type) or pa.types.is_uint8(pa_type) or pa.types.is_uint16(pa_type):
        return pa.int32()
    if pa.types.is_int64(pa_type) or pa.types.is_uint32(pa_type):
        return pa.int64()
    if pa.types.is_float16(pa_type) or pa.types.is_float32(pa_type):
        return pa.float32()
    if pa.types.is_float64(pa_type):
        return pa.float64()
    if pa.types.is_list(pa_type) or pa.types.is_large_list(pa_type):
        elem = _doris_wire_arrow_type(pa_type.value_type)
        if elem is None:
            return None
        return pa.list_(elem)
    return None


def try_datas_to_arrow_ipc_bytes(
    datas: Union[pd.DataFrame, pa.Table],
    logical_schema: pa.Schema,
    physical_columns: Sequence[str],
    *,
    extra_col: Optional[Tuple[str, Sequence[Any]]] = None,
) -> Optional[bytes]:
    """Serialize full-row DataFrame or Arrow Table into Doris physical-order Arrow IPC stream."""
    wire_fields: List[pa.Field] = []
    for col in physical_columns:
        if col == HIDDEN_BUCKET_COL:
            wire_fields.append(pa.field(HIDDEN_BUCKET_COL, pa.int16(), nullable=False))
            continue
        f = logical_schema.field(col)
        wt = _doris_wire_arrow_type(f.type)
        if wt is None:
            return None
        wire_fields.append(pa.field(col, wt, nullable=f.nullable))

    wire_schema = pa.schema(wire_fields)
    try:
        if isinstance(datas, pa.Table):
            if datas.num_rows == 0:
                return b""
            arrays: List[pa.Array] = []
            for field in wire_fields:
                if extra_col is not None and field.name == extra_col[0]:
                    arrays.append(pa.array(extra_col[1], type=field.type))
                else:
                    col_arr = datas.column(field.name)
                    if col_arr.type != field.type:
                        col_arr = col_arr.cast(field.type)
                    arrays.append(col_arr)
            tbl = pa.Table.from_arrays(arrays, schema=wire_schema)
        else:
            if len(datas) == 0:
                return b""
            proj = [c for c in physical_columns if extra_col is None or c != extra_col[0]]
            sub = datas[proj]
            if extra_col is not None:
                sub = sub.copy(deep=False)
                sub[extra_col[0]] = np.asarray(extra_col[1], dtype=np.int16)
                sub = sub[list(physical_columns)]
            tbl = pa.Table.from_pandas(sub, schema=wire_schema, preserve_index=False)

        buf = io.BytesIO()
        with ipc.new_stream(buf, wire_schema) as writer:
            writer.write_table(tbl)
        return buf.getvalue()
    except Exception:
        return None


class _LabelWaitFlight:
    """Singleflight synchronization state for threads waiting on the same `(table, label)`."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.error: Optional[BaseException] = None


class DorisStreamLoader:
    """Thread-safe HTTP Stream Load client with Singleflight VISIBLE tracking & VIP redirect routing."""

    def __init__(
        self,
        config: DorisConnectionConfig,
        *,
        endpoint_router: Optional[DorisEndpointRouter] = None,
    ) -> None:
        self.config = config
        self.endpoint_router = endpoint_router or DorisEndpointRouter(config)
        self._tls = threading.local()
        self._sessions_lock = threading.Lock()
        self._sessions: List[requests.Session] = []
        self._pending_lock = threading.Lock()
        self._pending_labels: Dict[str, set[str]] = {}
        self._flights_lock = threading.Lock()
        self._flights: Dict[Tuple[str, str], _LabelWaitFlight] = {}

    def clear_pending(self, table_name: Optional[str] = None) -> None:
        with self._pending_lock:
            if table_name is None:
                self._pending_labels.clear()
            else:
                self._pending_labels.pop(table_name, None)

    def has_pending(self, table_name: Optional[str] = None) -> bool:
        with self._pending_lock:
            if table_name is not None:
                return bool(self._pending_labels.get(table_name))
            return any(bool(v) for v in self._pending_labels.values())

    def _add_pending_label(self, table_name: str, label: str) -> None:
        with self._pending_lock:
            self._pending_labels.setdefault(table_name, set()).add(label)

    def _discard_pending_label(self, table_name: str, label: str) -> None:
        with self._pending_lock:
            cur = self._pending_labels.get(table_name)
            if cur is not None:
                cur.discard(label)
                if not cur:
                    self._pending_labels.pop(table_name, None)

    def _await_label_visible(
        self,
        table_name: str,
        label: str,
        *,
        timeout_s: Optional[float] = None,
    ) -> None:
        wait_s = float(timeout_s if timeout_s is not None else self.config.visibility_timeout_s)
        flight_key = (table_name, label)
        with self._flights_lock:
            flight = self._flights.get(flight_key)
            if flight is None:
                flight = _LabelWaitFlight()
                self._flights[flight_key] = flight
                is_leader = True
            else:
                is_leader = False

        if not is_leader:
            if not flight.done.wait(timeout=wait_s):
                raise TimeoutError(
                    f"Timed out waiting for Doris load visibility on {table_name} (label={label})"
                )
            if flight.error is not None:
                raise flight.error
            return

        http = self._get_http_session()
        fe_host_port = self.endpoint_router.format_host_port(self.config.host, self.config.http_port)
        state_url = f"http://{fe_host_port}/api/{self.config.database}/get_load_state"
        auth = (self.config.user, self.config.password)
        deadline = time.monotonic() + wait_s
        attempt = 0
        last_state = ""

        try:
            while True:
                try:
                    resp = http.get(
                        state_url,
                        params={"label": label},
                        auth=auth,
                        timeout=(self.config.connect_timeout_s, min(10.0, max(1.0, wait_s))),
                    )
                except Exception as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out polling Doris get_load_state on {table_name} "
                            f"(label={label}): {exc}"
                        ) from exc
                    time.sleep(0.02)
                    continue

                if resp.status_code in (401, 403):
                    raise RuntimeError(
                        f"Doris get_load_state HTTP {resp.status_code} on {table_name} "
                        f"(label={label}): {resp.text[:300]}"
                    )

                if resp.status_code == 200:
                    data = resp.json()
                    state = str(data.get("data") or data.get("state") or "").strip().upper()
                    last_state = state

                    if state == "VISIBLE":
                        self._discard_pending_label(table_name, label)
                        return

                    if state in {"ABORTED", "CANCELLED"}:
                        self._discard_pending_label(table_name, label)
                        raise RuntimeError(
                            f"Doris load {state} on {table_name} (label={label}): {data}"
                        )
                else:
                    last_state = f"HTTP_{resp.status_code}"

                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for Doris load visibility on {table_name} "
                        f"(label={label}, last_state={last_state or 'UNKNOWN'!r})"
                    )

                attempt += 1
                time.sleep(min(0.05, 0.01 + attempt * 0.005))
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._flights_lock:
                self._flights.pop(flight_key, None)
            flight.done.set()

    def flush_pending(
        self,
        table_name: Optional[str] = None,
        *,
        timeout_s: Optional[float] = None,
    ) -> None:
        with self._pending_lock:
            if not self._pending_labels:
                return
            if table_name is not None:
                lbls = set(self._pending_labels.get(table_name, ()))
                if not lbls:
                    return
                targets = {table_name: lbls}
            else:
                targets = {t: set(lbls) for t, lbls in self._pending_labels.items() if lbls}
                if not targets:
                    return

        wait_s = float(timeout_s if timeout_s is not None else self.config.visibility_timeout_s)
        deadline = time.monotonic() + wait_s
        for tbl, labels in targets.items():
            for lbl in labels:
                remaining = max(0.05, deadline - time.monotonic())
                self._await_label_visible(tbl, lbl, timeout_s=remaining)

    def _get_http_session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.trust_env = False
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            self._tls.session = sess
            with self._sessions_lock:
                self._sessions.append(sess)
        return sess

    def close(self) -> None:
        try:
            self.flush_pending(timeout_s=self.config.visibility_timeout_s)
        finally:
            with self._sessions_lock:
                sessions = list(self._sessions)
                self._sessions.clear()
            for sess in sessions:
                try:
                    sess.close()
                except Exception:
                    pass

    def load_arrow_bytes(
        self,
        *,
        table_name: str,
        payload: bytes,
        use_group_commit: bool = True,
    ) -> dict:
        if not payload:
            return {"Status": "Success", "NumberLoadedRows": 0}
        headers = {"format": "arrow"}
        return self._send_stream_load(
            table_name=table_name,
            payload=payload,
            headers=headers,
            partial_columns=False,
            use_group_commit=use_group_commit,
        )

    def load_json_bytes(
        self,
        *,
        table_name: str,
        payload: bytes,
        columns: Sequence[str],
        partial_columns: bool,
        use_group_commit: bool,
    ) -> dict:
        if not payload:
            return {"Status": "Success", "NumberLoadedRows": 0}
        col_header = ", ".join(quote_ident(c) for c in columns)
        jsonpaths_header = json.dumps([f"$.{c}" for c in columns])
        headers = {
            "format": "json",
            "read_json_by_line": "true",
            "fuzzy_parse": "true",
            "columns": col_header,
            "jsonpaths": jsonpaths_header,
        }
        return self._send_stream_load(
            table_name=table_name,
            payload=payload,
            headers=headers,
            partial_columns=partial_columns,
            use_group_commit=use_group_commit,
        )

    def _put_to_redirected_be(
        self,
        http: requests.Session,
        location: str,
        *,
        payload: bytes,
        headers: Dict[str, str],
        auth: Tuple[str, str],
        timeout: Tuple[float, float],
    ) -> requests.Response:
        # Do NOT send Expect: 100-continue on Hop 2 with urllib3/requests keep-alive sockets.
        if self.endpoint_router.is_vip_mode():
            vip_url = self.endpoint_router.rewrite_http_url_to_vip(location)
            return http.put(
                vip_url,
                data=payload,
                headers=headers,
                auth=auth,
                allow_redirects=False,
                timeout=timeout,
            )

        loc_host = urlparse(location).hostname or ""
        if self.endpoint_router.is_direct_mode() or not loc_host or loc_host == self.config.host:
            return http.put(
                location,
                data=payload,
                headers=headers,
                auth=auth,
                allow_redirects=False,
                timeout=timeout,
            )

        probe_timeout = (
            min(self.config.connect_timeout_s, self.config.be_probe_timeout_s),
            self.config.read_timeout_s,
        )
        try:
            resp = http.put(
                location,
                data=payload,
                headers=headers,
                auth=auth,
                allow_redirects=False,
                timeout=probe_timeout,
            )
            self.endpoint_router.mark_direct()
            return resp
        except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError):
            self.endpoint_router.mark_vip()
            vip_url = self.endpoint_router.rewrite_http_url_to_vip(location)
            return http.put(
                vip_url,
                data=payload,
                headers=headers,
                auth=auth,
                allow_redirects=False,
                timeout=timeout,
            )

    def _send_stream_load(
        self,
        *,
        table_name: str,
        payload: bytes,
        headers: Dict[str, str],
        partial_columns: bool,
        use_group_commit: bool,
    ) -> dict:
        gc_mode = (self.config.group_commit_mode or "").strip()
        max_gc_bytes = self.config.group_commit_max_bytes
        within_gc_size = (max_gc_bytes <= 0) or (len(payload) < max_gc_bytes)
        effective_gc = bool(
            not partial_columns
            and use_group_commit
            and within_gc_size
            and gc_mode
            and gc_mode.lower() != "off_mode"
        )
        if not effective_gc:
            self.flush_pending(table_name)

        req_headers = dict(headers)
        if partial_columns:
            req_headers["partial_columns"] = "true"
            req_headers["label"] = f"dldb_part_{uuid.uuid4().hex}"
        elif effective_gc:
            req_headers["group_commit"] = gc_mode
        else:
            req_headers["label"] = f"dldb_sl_{uuid.uuid4().hex}"

        fe_host_port = self.endpoint_router.format_host_port(self.config.host, self.config.http_port)
        fe_url = f"http://{fe_host_port}/api/{self.config.database}/{table_name}/_stream_load"
        auth = (self.config.user, self.config.password)
        timeout = (self.config.connect_timeout_s, self.config.read_timeout_s)
        http = self._get_http_session()

        fe_headers = {**req_headers, "Expect": "100-continue"}
        resp = http.put(
            fe_url,
            data=None,
            headers=fe_headers,
            auth=auth,
            allow_redirects=False,
            timeout=timeout,
        )
        if resp.status_code in (301, 302, 303, 307, 308) and "Location" in resp.headers:
            resp = self._put_to_redirected_be(
                http,
                resp.headers["Location"],
                payload=payload,
                headers=req_headers,
                auth=auth,
                timeout=timeout,
            )
        elif resp.status_code == 200:
            body = resp.json()
            if body.get("NumberLoadedRows", 0) == 0 and payload:
                direct_headers = dict(req_headers)
                if "label" in direct_headers:
                    direct_headers["label"] = f"dldb_sl_{uuid.uuid4().hex}"
                    req_headers = direct_headers
                resp = http.put(
                    fe_url,
                    data=payload,
                    headers=direct_headers,
                    auth=auth,
                    allow_redirects=False,
                    timeout=timeout,
                )

        if resp.status_code != 200:
            raise RuntimeError(
                f"Doris Stream Load HTTP {resp.status_code} on {table_name}: {resp.text[:500]}"
            )
        result = resp.json()
        status = result.get("Status")
        filtered = int(result.get("NumberFilteredRows", 0) or 0)
        if status not in {"Success", "Publish Timeout"} or filtered > 0:
            raise RuntimeError(f"Doris Stream Load failed on {table_name}: {result}")

        label = str(result.get("Label") or req_headers.get("label") or "").strip()
        needs_visibility_wait = (status == "Publish Timeout") or (
            effective_gc and gc_mode.lower() == "async_mode"
        )
        if needs_visibility_wait:
            if not label:
                raise RuntimeError(
                    f"Doris Stream Load returned status={status!r} without Label on {table_name}: {result}"
                )
            self._add_pending_label(table_name, label)
            self._await_label_visible(
                table_name,
                label,
                timeout_s=self.config.visibility_timeout_s,
            )
        return result
