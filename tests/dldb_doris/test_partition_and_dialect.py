from __future__ import annotations

import pyarrow as pa
import pytest


def test_transpile_where_rejects_empty_and_rewrites_arrays_and_keywords():
    from dldb.doris.dialect import build_doris_where_clause

    with pytest.raises((AssertionError, ValueError)):
        build_doris_where_clause("")

    rewritten_any = build_doris_where_clause("array_has_any(tags, ['rl', 'sec'])")
    assert "array_contains" in rewritten_any.lower()
    assert "'rl'" in rewritten_any and "'sec'" in rewritten_any

    rewritten_all = build_doris_where_clause("array_has_all(tags, ['rl', 'sec'])")
    assert "array_contains" in rewritten_all.lower()
    assert " and " in rewritten_all.lower()

    rewritten_kw = build_doris_where_clause("role = 'assistant' AND level = 'hard'")
    assert "`role`" in rewritten_kw
    assert "`level`" in rewritten_kw


def test_composite_keyset_cursor_split_and_arrow_filtering():
    from dldb.doris.reader import (
        _filter_arrow_after_cursor,
        _try_split_cursor_predicate,
        build_order_by_clause,
        normalize_order_spec,
    )

    cols, asc = normalize_order_spec(["job_id", "id"], True)
    assert cols == ("job_id", "id")
    assert asc == (True, True)
    assert build_order_by_clause(cols, asc) == " ORDER BY `job_id` ASC, `id` ASC"

    # Expanded OR/AND lexicographic cursor
    q_expanded = (
        "(source_updated_at >= 1000) AND "
        "(job_id > 'job-a' OR (job_id = 'job-a' AND id > 'step-001'))"
    )
    split1 = _try_split_cursor_predicate(q_expanded, cols, asc)
    assert split1 is not None
    assert split1[1] == ("job-a", "step-001")

    # Tuple comparison cursor
    q_tuple = "source_updated_at >= 1000 AND (job_id, id) > ('job-a', 'step-001')"
    split2 = _try_split_cursor_predicate(q_tuple, cols, asc)
    assert split2 is not None
    assert split2[1] == ("job-a", "step-001")

    # Duplicate `id` across different `job_id`s must NOT be skipped!
    tbl = pa.table(
        {
            "job_id": ["job-a", "job-a", "job-b", "job-b"],
            "id": ["step-001", "step-002", "step-001", "step-002"],
        }
    )
    # Also verify order_by=["id", "job_id"] where two jobs share `id="step-001"`
    cols_id_first, asc_id_first = normalize_order_spec(["id", "job_id"], True)
    tbl_sorted_by_id = pa.table(
        {
            "id": ["step-001", "step-001", "step-002", "step-002"],
            "job_id": ["job-a", "job-b", "job-a", "job-b"],
        }
    )
    after_first = _filter_arrow_after_cursor(
        tbl_sorted_by_id, cols_id_first, asc_id_first, ("step-001", "job-a")
    )
    assert after_first.to_pydict() == {
        "id": ["step-001", "step-002", "step-002"],
        "job_id": ["job-b", "job-a", "job-b"],
    }
    after_job_first = _filter_arrow_after_cursor(tbl, cols, asc, ("job-a", "step-001"))
    assert after_job_first.to_pydict() == {
        "job_id": ["job-a", "job-b", "job-b"],
        "id": ["step-002", "step-001", "step-002"],
    }


def test_parse_doris_byte_size_and_compaction_rowsets():
    from dldb.doris.maintenance import _parse_compaction_rowsets, parse_doris_byte_size

    assert parse_doris_byte_size("0.000 ") == 0
    assert parse_doris_byte_size("512 B") == 512
    assert parse_doris_byte_size("2.00 KB") == 2048
    assert parse_doris_byte_size("1.5 MB") == int(1.5 * 1024 * 1024)

    total_bytes, num_frags = _parse_compaction_rowsets(
        [
            "[0-1] 0 DATA NONOVERLAPPING 0200000000000000fffffffffffffec7 0",
            "[2-2] 1 DATA NONOVERLAPPING 02000000000000055d4c19a133549a56 2.00 KB",
            "[3-4] 2 DATA OVERLAPPING 02000000000000055d4c19a133549a57 1.00 KB",
        ]
    )
    assert total_bytes == 3072
    assert num_frags == 2
