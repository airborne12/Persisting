from __future__ import annotations

import queue
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import pyarrow as pa
import pymysql
import pymysql.cursors
from dldb.doris.config import DorisConnectionConfig, DorisEndpointRouter
from loguru import logger


def quote_ident(name: str) -> str:
    if not name or "`" in name or "\x00" in name:
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return f"`{name}`"


def _is_flight_transport_error(exc: BaseException) -> bool:
    try:
        import pyarrow.flight as fl

        if isinstance(exc, (fl.FlightUnavailableError, fl.FlightTimedOutError)):
            return True
    except Exception:
        pass
    if isinstance(exc, OSError):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "unavailable",
            "connection refused",
            "timed out",
            "deadline exceeded",
            "failed to connect",
            "cannot connect",
            "network is unreachable",
        )
    )


class DorisClient:
    """Thread-safe dual-channel client: PyMySQL pool + VIP-aware Arrow Flight SQL readers."""

    def __init__(
        self,
        config: DorisConnectionConfig,
        *,
        pool_size: int = 24,
        auto_create_db: bool = True,
        lazy: bool = False,
        endpoint_router: Optional[DorisEndpointRouter] = None,
    ) -> None:
        self.config = config
        self.endpoint_router = endpoint_router or DorisEndpointRouter(config)
        self._pool_size = max(1, int(pool_size))
        self._auto_create_db = auto_create_db
        self._pool: "queue.LifoQueue[pymysql.connections.Connection]" = queue.LifoQueue(
            maxsize=self._pool_size
        )
        self._flight_pool: "queue.LifoQueue[Any]" = queue.LifoQueue(
            maxsize=self._pool_size
        )
        self._be_flight_lock = threading.Lock()
        self._be_flight_clients: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._db_initialized = False
        self._closed = False
        self._flight_disabled = False
        self._compaction_http_disabled = False

        if not lazy:
            self.ensure_database()

    def _new_mysql_conn(self, *, use_db: bool = True) -> pymysql.connections.Connection:
        kwargs: dict[str, Any] = {
            "host": self.config.host,
            "port": self.config.query_port,
            "user": self.config.user,
            "password": self.config.password,
            "charset": "utf8mb4",
            "autocommit": True,
            "connect_timeout": int(self.config.connect_timeout_s),
            "read_timeout": int(self.config.read_timeout_s),
            "write_timeout": int(self.config.read_timeout_s),
            "max_allowed_packet": 134217728,
        }
        if use_db:
            kwargs["database"] = self.config.database
        return pymysql.connect(**kwargs)

    def ensure_database(self) -> None:
        if self._db_initialized:
            return
        with self._lock:
            if self._db_initialized:
                return
            if self._auto_create_db:
                conn = self._new_mysql_conn(use_db=False)
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            f"CREATE DATABASE IF NOT EXISTS {quote_ident(self.config.database)}"
                        )
                finally:
                    conn.close()
            self._db_initialized = True

    @contextmanager
    def connection(self) -> Iterator[pymysql.connections.Connection]:
        self.ensure_database()
        conn: Optional[pymysql.connections.Connection] = None
        try:
            conn = self._pool.get_nowait()
            conn.ping()
        except queue.Empty:
            conn = self._new_mysql_conn(use_db=True)
        except Exception:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            conn = self._new_mysql_conn(use_db=True)

        discard = False
        try:
            yield conn
        except Exception:
            discard = True
            raise
        finally:
            if discard or self._closed:
                try:
                    conn.close()
                except Exception:
                    pass
            else:
                try:
                    self._pool.put_nowait(conn)
                except queue.Full:
                    conn.close()

    def execute(self, sql: str, params: Optional[Sequence[Any]] = None) -> int:
        with self.connection() as conn:
            with conn.cursor() as cur:
                return cur.execute(sql, params)

    def query_dicts(self, sql: str, params: Optional[Sequence[Any]] = None) -> List[dict]:
        with self.connection() as conn:
            with conn.cursor(pymysql.cursors.DictCursor) as cur:
                cur.execute(sql, params)
                return list(cur.fetchall())

    def query_tuples(
        self, sql: str, params: Optional[Sequence[Any]] = None
    ) -> Tuple[List[tuple], List[str]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = list(cur.fetchall())
                cols = [desc[0] for desc in (cur.description or [])]
                return rows, cols

    def table_exists_physical(self, table_name: str) -> bool:
        rows, _ = self.query_tuples("SHOW TABLES")
        return any(bool(r) and str(r[0]) == table_name for r in rows)

    def _new_flight_conn(self) -> Any:
        import adbc_driver_flightsql.dbapi as flight_sql

        host_port = self.endpoint_router.format_host_port(
            self.config.host, int(self.config.flight_port or 8070)
        )
        uri = f"grpc://{host_port}"
        conn = flight_sql.connect(
            uri,
            db_kwargs={
                "username": self.config.user,
                "password": self.config.password,
            },
            autocommit=True,
        )
        with conn.cursor() as cur:
            cur.execute(f"USE {quote_ident(self.config.database)}")
        return conn

    def _get_be_flight_client(self, uri: str) -> Any:
        import pyarrow.flight as fl

        with self._be_flight_lock:
            cached = self._be_flight_clients.get(uri)
            if cached is not None:
                return cached
        client = fl.FlightClient(uri)
        with self._be_flight_lock:
            existing = self._be_flight_clients.get(uri)
            if existing is not None:
                try:
                    client.close()
                except Exception:
                    pass
                return existing
            self._be_flight_clients[uri] = client
            return client

    def _evict_be_flight_client(self, uri: str) -> None:
        with self._be_flight_lock:
            client = self._be_flight_clients.pop(uri, None)
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    def _resolve_be_flight_uri(self, ep_host: str, ep_port: int) -> str:
        if self.endpoint_router.is_vip_mode():
            return self.endpoint_router.vip_flight_uri()
        if (
            not self.endpoint_router.is_direct_mode()
            and ep_host
            and ep_host != self.config.host
        ):
            mode = self.endpoint_router.probe_tcp_or_decide(ep_host, ep_port)
            if mode == "vip":
                return self.endpoint_router.vip_flight_uri()
        target_host = ep_host or self.config.host
        return f"grpc://{self.endpoint_router.format_host_port(target_host, ep_port)}"

    def _fetch_via_two_hop_flight(self, cur: Any, sql: str) -> Optional[pa.Table]:
        import pyarrow.flight as fl

        parts, schema = cur.adbc_execute_partitions(sql)
        tables: List[pa.Table] = []

        for part in parts:
            info = fl.FlightInfo.deserialize(part)
            if not info.endpoints:
                continue
            for ep in info.endpoints:
                if not ep.locations:
                    cur.adbc_read_partition(part)
                    tables.append(cur.fetch_arrow_table())
                    break

                raw_uri = ep.locations[0].uri.decode("utf-8")
                parsed = urlparse(raw_uri)
                ep_host = parsed.hostname or ""
                ep_port = parsed.port or self.config.be_flight_port

                if (
                    self.config.flight_port
                    and ep_port == self.config.flight_port
                    and (not ep_host or ep_host == self.config.host)
                ):
                    cur.adbc_read_partition(part)
                    tables.append(cur.fetch_arrow_table())
                    break

                target_uri = self._resolve_be_flight_uri(ep_host, ep_port)
                try:
                    be_client = self._get_be_flight_client(target_uri)
                    tables.append(be_client.do_get(ep.ticket).read_all())
                except Exception as exc:
                    self._evict_be_flight_client(target_uri)
                    vip_uri = self.endpoint_router.vip_flight_uri()
                    if (
                        _is_flight_transport_error(exc)
                        and target_uri != vip_uri
                        and not self.endpoint_router.is_direct_mode()
                    ):
                        self.endpoint_router.mark_vip()
                        be_client = self._get_be_flight_client(vip_uri)
                        tables.append(be_client.do_get(ep.ticket).read_all())
                    else:
                        raise

        if tables:
            return tables[0] if len(tables) == 1 else pa.concat_tables(tables)
        if schema is not None:
            return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)
        return None

    def query_arrow(self, sql: str) -> Optional[pa.Table]:
        if not self.config.enable_flight_sql or not self.config.flight_port or self._flight_disabled:
            return None
        self.ensure_database()
        conn = None
        try:
            conn = self._flight_pool.get_nowait()
        except queue.Empty:
            try:
                conn = self._new_flight_conn()
            except Exception as exc:
                logger.debug("Arrow Flight SQL unavailable, falling back to PyMySQL: {}", exc)
                self._flight_disabled = True
                return None

        discard = False
        try:
            with conn.cursor() as cur:
                if hasattr(cur, "adbc_execute_partitions"):
                    return self._fetch_via_two_hop_flight(cur, sql)
                cur.execute(sql)
                return cur.fetch_arrow_table()
        except Exception as exc:
            discard = True
            if _is_flight_transport_error(exc):
                self._flight_disabled = True
            logger.debug("Flight SQL query fallback to PyMySQL on error: {}", exc)
            return None
        finally:
            if conn is not None:
                if discard or self._closed:
                    try:
                        conn.close()
                    except Exception:
                        pass
                else:
                    try:
                        self._flight_pool.put_nowait(conn)
                    except queue.Full:
                        try:
                            conn.close()
                        except Exception:
                            pass

    def drop_database_for_test(self) -> None:
        conn = self._new_mysql_conn(use_db=False)
        try:
            with conn.cursor() as cur:
                cur.execute(f"DROP DATABASE IF EXISTS {quote_ident(self.config.database)} FORCE")
        finally:
            conn.close()

    def close(self) -> None:
        self._closed = True
        with self._be_flight_lock:
            be_clients = list(self._be_flight_clients.values())
            self._be_flight_clients.clear()
        for bc in be_clients:
            try:
                bc.close()
            except Exception:
                pass
        for pool in (self._pool, self._flight_pool):
            while True:
                try:
                    c = pool.get_nowait()
                    c.close()
                except queue.Empty:
                    break
                except Exception:
                    pass
