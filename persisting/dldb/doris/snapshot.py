from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pyarrow as pa


@dataclass(frozen=True)
class SnapshotSignature:
    table_name: str
    where_sql: str
    columns: Tuple[str, ...]
    order_by: Tuple[str, ...]
    ascending: Tuple[bool, ...]


@dataclass(frozen=True)
class CachedSnapshot:
    table: pa.Table
    is_complete: bool


class SessionSnapshotCache:
    """Session-local bounded LRU cache for ETL cross-page snapshot consistency (offset & keyset cursor)."""

    def __init__(self, max_entries: int = 8) -> None:
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._entries: "OrderedDict[SnapshotSignature, CachedSnapshot]" = OrderedDict()

    def put(self, sig: SnapshotSignature, table: pa.Table, *, is_complete: bool = True) -> None:
        with self._lock:
            stale_keys = [k for k in self._entries if k.table_name == sig.table_name]
            for k in stale_keys:
                self._entries.pop(k, None)
            self._entries[sig] = CachedSnapshot(table=table, is_complete=is_complete)
            self._entries.move_to_end(sig)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def get_entry(self, sig: SnapshotSignature) -> Optional[CachedSnapshot]:
        with self._lock:
            entry = self._entries.get(sig)
            if entry is not None:
                self._entries.move_to_end(sig)
            return entry

    def get(self, sig: SnapshotSignature) -> Optional[pa.Table]:
        entry = self.get_entry(sig)
        return entry.table if entry is not None else None

    def list_for_table(self, table_name: str) -> List[Tuple[SnapshotSignature, pa.Table]]:
        with self._lock:
            return [(k, v.table) for k, v in self._entries.items() if k.table_name == table_name]

    def invalidate_table(self, table_name: str) -> None:
        with self._lock:
            stale = [k for k in self._entries if k.table_name == table_name]
            for k in stale:
                self._entries.pop(k, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
