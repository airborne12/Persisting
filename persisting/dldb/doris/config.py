from __future__ import annotations

import hashlib
import re
import socket
import threading
from dataclasses import dataclass, replace
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse, urlunparse

DORIS_SCHEMES = {"doris", "doris+mysql", "doris+flight"}
DEFAULT_QUERY_PORT = 9030
DEFAULT_HTTP_PORT = 8030
DEFAULT_FLIGHT_PORT = 8070
DEFAULT_BE_FLIGHT_PORT = 8050
DEFAULT_PARTIAL_SEMI_JOIN_MAX_ROWS = 500
DEFAULT_GROUP_COMMIT_MAX_BYTES = 8 * 1024 * 1024
DEFAULT_VISIBILITY_TIMEOUT_S = 60.0
DEFAULT_BE_PROBE_TIMEOUT_S = 1.5
VALID_BE_REDIRECT_MODES = {"auto", "vip", "direct"}


def is_doris_uri(uri: str) -> bool:
    if not isinstance(uri, str) or "://" not in uri:
        return False
    scheme = uri.split("://", 1)[0].lower()
    return scheme in DORIS_SCHEMES


def derive_database_name(legacy_uri: str, prefix: str = "dldb") -> str:
    """Derive a valid, deterministic Doris database identifier from any legacy path or S3 URI."""
    cleaned = legacy_uri.strip().rstrip("/")
    if "://" in cleaned:
        parsed = urlparse(cleaned)
        tail = parsed.path.strip("/") or parsed.netloc
    else:
        tail = cleaned
    leaf = tail.split("/")[-1] if tail else "default"
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", leaf).strip("_").lower()
    if not slug:
        slug = "db"
    slug = slug[:32]
    digest = hashlib.blake2b(cleaned.encode("utf-8"), digest_size=4).hexdigest()
    return f"{prefix}_{slug}_{digest}"


@dataclass(frozen=True)
class DorisConnectionConfig:
    host: str
    query_port: int = DEFAULT_QUERY_PORT
    http_port: int = DEFAULT_HTTP_PORT
    be_http_port: Optional[int] = None
    flight_port: Optional[int] = DEFAULT_FLIGHT_PORT
    be_flight_port: int = DEFAULT_BE_FLIGHT_PORT
    be_redirect: str = "auto"
    be_probe_timeout_s: float = DEFAULT_BE_PROBE_TIMEOUT_S
    user: str = "root"
    password: str = ""
    database: str = "dldb_default"
    connect_timeout_s: float = 10.0
    read_timeout_s: float = 300.0
    group_commit_mode: str = "async_mode"
    group_commit_max_bytes: int = DEFAULT_GROUP_COMMIT_MAX_BYTES
    stream_load_format: str = "arrow"
    partial_semi_join_max_rows: int = DEFAULT_PARTIAL_SEMI_JOIN_MAX_ROWS
    visibility_timeout_s: float = DEFAULT_VISIBILITY_TIMEOUT_S
    enable_flight_sql: bool = True
    pin_db: bool = False

    @classmethod
    def from_uri(
        cls, uri: str, *, fallback_db_source: Optional[str] = None
    ) -> "DorisConnectionConfig":
        if not is_doris_uri(uri):
            raise ValueError(f"Expected doris:// URI, got {uri!r}")
        parsed = urlparse(uri)
        if not parsed.hostname:
            raise ValueError(f"Missing host in Doris URI: {uri!r}")

        user = unquote(parsed.username) if parsed.username is not None else "root"
        password = unquote(parsed.password) if parsed.password is not None else ""
        query_port = int(parsed.port) if parsed.port else DEFAULT_QUERY_PORT

        qs = parse_qs(parsed.query, keep_blank_values=True)

        def _q_int(name: str, default: Optional[int]) -> Optional[int]:
            vals = qs.get(name)
            if not vals or vals[-1] == "":
                return default
            val = int(vals[-1])
            return None if val <= 0 else val

        def _q_bool(name: str, default: bool) -> bool:
            vals = qs.get(name)
            if not vals or vals[-1] == "":
                return default
            return vals[-1].strip().lower() in {"1", "true", "yes", "on"}

        def _q_str(name: str, default: str) -> str:
            vals = qs.get(name)
            if not vals or vals[-1] == "":
                return default
            return vals[-1]

        def _q_nonneg_int(name: str, default: int) -> int:
            vals = qs.get(name)
            if not vals or vals[-1] == "":
                return default
            return max(0, int(vals[-1]))

        http_port = _q_int("http_port", DEFAULT_HTTP_PORT) or DEFAULT_HTTP_PORT
        be_http_port = _q_int("be_http_port", None)
        flight_port = _q_int("flight_port", DEFAULT_FLIGHT_PORT)
        be_flight_port = _q_int("be_flight_port", DEFAULT_BE_FLIGHT_PORT) or DEFAULT_BE_FLIGHT_PORT
        enable_flight_sql = _q_bool("enable_flight_sql", flight_port is not None)
        pin_db = _q_bool("pin_db", False)

        raw_redir = qs.get("be_redirect")
        raw_vip = qs.get("vip")
        if raw_redir and raw_redir[-1].strip() != "":
            be_redirect = raw_redir[-1].strip().lower()
            if be_redirect not in VALID_BE_REDIRECT_MODES:
                raise ValueError(
                    f"Unsupported be_redirect={be_redirect!r}; expected one of {sorted(VALID_BE_REDIRECT_MODES)}"
                )
        elif raw_vip and raw_vip[-1].strip() != "":
            be_redirect = "vip" if _q_bool("vip", False) else "direct"
        elif be_http_port is not None:
            be_redirect = "vip"
        else:
            be_redirect = "auto"

        raw_probe = qs.get("be_probe_timeout_s")
        be_probe_timeout_s = (
            float(raw_probe[-1])
            if (raw_probe and raw_probe[-1].strip() != "")
            else DEFAULT_BE_PROBE_TIMEOUT_S
        )
        if be_probe_timeout_s <= 0:
            raise ValueError(f"be_probe_timeout_s must be > 0, got {be_probe_timeout_s}")

        group_commit_mode = _q_str("group_commit", "async_mode")
        group_commit_max_bytes = _q_nonneg_int(
            "group_commit_max_bytes", DEFAULT_GROUP_COMMIT_MAX_BYTES
        )
        stream_load_format = _q_str("stream_load_format", "arrow").strip().lower()
        if stream_load_format not in {"arrow", "json"}:
            raise ValueError(f"Unsupported stream_load_format: {stream_load_format!r}")
        partial_semi_join_max_rows = (
            _q_int("partial_semi_join_max_rows", DEFAULT_PARTIAL_SEMI_JOIN_MAX_ROWS)
            or DEFAULT_PARTIAL_SEMI_JOIN_MAX_ROWS
        )
        raw_vis_timeout = qs.get("visibility_timeout_s")
        visibility_timeout_s = (
            float(raw_vis_timeout[-1])
            if (raw_vis_timeout and raw_vis_timeout[-1] != "")
            else DEFAULT_VISIBILITY_TIMEOUT_S
        )
        if visibility_timeout_s <= 0:
            raise ValueError(f"visibility_timeout_s must be > 0, got {visibility_timeout_s}")

        raw_db = parsed.path.strip("/")
        if raw_db:
            database = raw_db
        elif fallback_db_source:
            database = derive_database_name(fallback_db_source)
        else:
            database = "dldb_default"

        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", database):
            raise ValueError(f"Invalid Doris database identifier: {database!r}")

        return cls(
            host=parsed.hostname,
            query_port=query_port,
            http_port=http_port,
            be_http_port=be_http_port,
            flight_port=flight_port,
            be_flight_port=be_flight_port,
            be_redirect=be_redirect,
            be_probe_timeout_s=be_probe_timeout_s,
            user=user,
            password=password,
            database=database,
            group_commit_mode=group_commit_mode,
            group_commit_max_bytes=group_commit_max_bytes,
            stream_load_format=stream_load_format,
            partial_semi_join_max_rows=partial_semi_join_max_rows,
            visibility_timeout_s=visibility_timeout_s,
            enable_flight_sql=enable_flight_sql,
            pin_db=pin_db,
        )

    @classmethod
    def from_env_override(cls, env_doris_uri: str, legacy_db_uri: str) -> "DorisConnectionConfig":
        base = cls.from_uri(env_doris_uri, fallback_db_source=legacy_db_uri)
        parsed = urlparse(env_doris_uri)
        explicit_db = parsed.path.strip("/")
        if explicit_db and base.pin_db:
            return base
        return replace(base, database=derive_database_name(legacy_db_uri))


class DorisEndpointRouter:
    """Thread-safe VIP vs direct BE endpoint resolver shared across Stream Load, Flight, and stats."""

    def __init__(self, config: DorisConnectionConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        mode = (config.be_redirect or "auto").strip().lower()
        if mode not in VALID_BE_REDIRECT_MODES:
            raise ValueError(f"Unsupported be_redirect mode: {config.be_redirect!r}")
        self._resolved_mode: Optional[str] = None if mode == "auto" else mode

    @property
    def resolved_mode(self) -> Optional[str]:
        with self._lock:
            return self._resolved_mode

    def is_vip_mode(self) -> bool:
        with self._lock:
            return self._resolved_mode == "vip"

    def is_direct_mode(self) -> bool:
        with self._lock:
            return self._resolved_mode == "direct"

    def mark_vip(self) -> None:
        with self._lock:
            if self._resolved_mode is None:
                self._resolved_mode = "vip"

    def mark_direct(self) -> None:
        with self._lock:
            if self._resolved_mode is None:
                self._resolved_mode = "direct"

    @staticmethod
    def format_host_port(host: str, port: int) -> str:
        if ":" in host and not host.startswith("["):
            return f"[{host}]:{port}"
        return f"{host}:{port}"

    def rewrite_http_url_to_vip(self, location: str) -> str:
        parsed = urlparse(location)
        port = self.config.be_http_port or parsed.port or 8040
        return urlunparse(
            (
                parsed.scheme or "http",
                self.format_host_port(self.config.host, int(port)),
                parsed.path,
                parsed.params,
                parsed.query,
                parsed.fragment,
            )
        )

    def vip_flight_uri(self) -> str:
        return f"grpc://{self.format_host_port(self.config.host, int(self.config.be_flight_port))}"

    def probe_tcp_or_decide(self, be_host: str, be_port: int) -> str:
        cur = self.resolved_mode
        if cur is not None:
            return cur
        if not be_host or be_host == self.config.host:
            return "direct"
        timeout_s = min(self.config.connect_timeout_s, self.config.be_probe_timeout_s)
        try:
            with socket.create_connection((be_host, int(be_port)), timeout=timeout_s):
                self.mark_direct()
                return "direct"
        except OSError:
            self.mark_vip()
            return "vip"
