from __future__ import annotations

import pyarrow as pa
import pytest

JSON_STRING_TYPE = pa.large_string()

WT_LANDING_SCHEMA = pa.schema(
    [
        pa.field("dataset_type", pa.string(), nullable=False),
        pa.field("dt", pa.string(), nullable=False),
        pa.field("id", pa.string(), nullable=False),
        pa.field("session_id", pa.string(), nullable=True),
        pa.field("created_at", pa.int64(), nullable=False),
        pa.field("source_updated_at", pa.int64(), nullable=False),
        pa.field("serving_updated_at", pa.int64(), nullable=True),
        pa.field("step_id", pa.int32()),
        pa.field("is_terminal", pa.bool_()),
        pa.field("env_id", pa.string(), nullable=True),
        pa.field("job_id", pa.string(), nullable=True),
        pa.field("sub_job_id", pa.string(), nullable=True),
        pa.field("is_truncated", pa.bool_(), nullable=True),
        pa.field("step_reward", pa.float32()),
        pa.field("reward", pa.float32()),
        pa.field("messages", JSON_STRING_TYPE),
        pa.field("response", JSON_STRING_TYPE),
        pa.field("search_text", pa.string()),
        pa.field("tags", pa.list_(pa.string())),
        pa.field("blob_manifest", pa.list_(pa.string())),
        pa.field("role", pa.string(), nullable=True),
        pa.field("weight_version", pa.int64(), nullable=True),
    ]
)

ETL_STATE_SCHEMA = pa.schema(
    [
        pa.field("status", pa.string(), nullable=False),
        pa.field("id", pa.string(), nullable=False),
        pa.field("watermark_ms", pa.int64(), nullable=False),
    ]
)


def test_compile_ddl_explicit_keys_buckets_properties_and_not_null_keys():
    from dldb.doris.schema import compile_create_table_plan

    # Custom test table name (not in KNOWN_TABLE_INDEX_COLS) must use explicit keys and NOT NULL key columns
    plan = compile_create_table_plan(
        table_name="test_case1_landing",
        schema=WT_LANDING_SCHEMA,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id"],
        buckets=64,
        properties={"group_commit_interval_ms": "200"},
    )
    assert plan.unique_keys == ("job_id", "id")
    assert plan.distribution_keys == ("job_id",)
    assert plan.buckets == 64
    # Even though job_id is nullable=True in WT_LANDING_SCHEMA, Doris UNIQUE KEY must be NOT NULL
    assert "`job_id` VARCHAR(1024) NOT NULL" in plan.ddl_sql
    assert "`id` VARCHAR(1024) NOT NULL" in plan.ddl_sql
    assert plan.ddl_sql.index("`job_id` VARCHAR(1024)") < plan.ddl_sql.index("`dataset_type` STRING")
    assert "__dldb_bucket" not in plan.ddl_sql
    assert "`messages` STRING" in plan.ddl_sql
    assert "`tags` ARRAY<STRING>" in plan.ddl_sql
    assert "UNIQUE KEY(`job_id`, `id`)" in plan.ddl_sql
    assert "DISTRIBUTED BY HASH(`job_id`) BUCKETS 64" in plan.ddl_sql
    assert '"enable_unique_key_merge_on_write" = "true"' in plan.ddl_sql
    assert '"group_commit_interval_ms" = "200"' in plan.ddl_sql


def test_compile_ddl_dual_mode_hash_vs_native_and_keys_type():
    from dldb.doris.schema import compile_create_table_plan

    # 1. Customer §2.1 dual-mode DDL: logical HASH partitions=128 separate from physical buckets=64
    hash_plan = compile_create_table_plan(
        table_name="wt_landing",
        schema=WT_LANDING_SCHEMA,
        partition_column="sub_job_id",
        partition_type="HASH",
        partitions=128,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id", "id"],
        buckets=64,
    )
    assert hash_plan.has_dldb_bucket is True
    assert hash_plan.unique_keys == ("job_id", "id")
    assert hash_plan.distribution_keys == ("job_id", "id")
    assert hash_plan.buckets == 64
    assert '`__dldb_bucket` SMALLINT NOT NULL DEFAULT "0"' in hash_plan.ddl_sql
    # No inverted index should be created on low-cardinality __dldb_bucket
    assert "__dldb_bucket_idx" not in hash_plan.ddl_sql
    assert "idx___dldb_bucket" not in hash_plan.ddl_sql
    assert "DISTRIBUTED BY HASH(`job_id`, `id`) BUCKETS 64" in hash_plan.ddl_sql

    # 2. Known table profiles protect wt_landing and wt_env_config when unique_keys is omitted
    landing_native_default = compile_create_table_plan(
        table_name="wt_landing",
        schema=WT_LANDING_SCHEMA,
    )
    assert landing_native_default.has_dldb_bucket is False
    assert landing_native_default.unique_keys == ("job_id", "id")
    assert "__dldb_bucket" not in landing_native_default.ddl_sql

    env_schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False),
            pa.field("env_id", pa.string(), nullable=False),
            pa.field("job_id", pa.string(), nullable=False),
            pa.field("finished", pa.bool_(), nullable=False),
        ]
    )
    env_plan = compile_create_table_plan(table_name="wt_env_config", schema=env_schema)
    assert env_plan.unique_keys == ("env_id",)
    assert env_plan.distribution_keys == ("env_id",)

    # 3. keys_type support (UNIQUE / DUPLICATE / AGGREGATE) and property passthrough
    dup_plan = compile_create_table_plan(
        table_name="log_events",
        schema=ETL_STATE_SCHEMA,
        keys_type="DUPLICATE KEY",
        unique_keys=["id"],
        buckets=8,
    )
    assert dup_plan.keys_type == "DUPLICATE"
    assert "DUPLICATE KEY(`id`)" in dup_plan.ddl_sql
    assert "enable_unique_key_merge_on_write" not in dup_plan.ddl_sql

    agg_plan = compile_create_table_plan(
        table_name="agg_events",
        schema=ETL_STATE_SCHEMA,
        keys_type="AGGREGATE",
        unique_keys=["id"],
        buckets=4,
    )
    assert agg_plan.keys_type == "AGGREGATE"
    assert "AGGREGATE KEY(`id`)" in agg_plan.ddl_sql
    assert "`status` STRING REPLACE NOT NULL" in agg_plan.ddl_sql

    override_mow = compile_create_table_plan(
        table_name="custom_mow_off",
        schema=ETL_STATE_SCHEMA,
        unique_keys=["id"],
        properties={"enable_unique_key_merge_on_write": "false", "replication_num": "1"},
    )
    assert '"enable_unique_key_merge_on_write" = "false"' in override_mow.ddl_sql
    assert '"replication_num" = "1"' in override_mow.ddl_sql


def test_compile_ddl_rejects_invalid_configs():
    from dldb.doris.schema import compile_create_table_plan

    # Reject HASH without partition_column or with non-positive partitions
    with pytest.raises(ValueError, match="partition_column"):
        compile_create_table_plan(
            table_name="bad_hash",
            schema=WT_LANDING_SCHEMA,
            partition_type="HASH",
            partitions=128,
            unique_keys=["job_id", "id"],
        )
    with pytest.raises(ValueError, match="partitions"):
        compile_create_table_plan(
            table_name="bad_hash_n",
            schema=WT_LANDING_SCHEMA,
            partition_column="sub_job_id",
            partition_type="HASH",
            partitions=0,
            unique_keys=["job_id", "id"],
        )

    # Reject unsupported keys_type
    with pytest.raises(ValueError, match="keys_type"):
        compile_create_table_plan(
            table_name="bad_keys_type",
            schema=ETL_STATE_SCHEMA,
            keys_type="PRIMARY",
            unique_keys=["id"],
        )

    # Reject distribution_keys not subset of unique_keys on UNIQUE table
    with pytest.raises(ValueError, match="subset of unique_keys"):
        compile_create_table_plan(
            table_name="wt_landing",
            schema=WT_LANDING_SCHEMA,
            unique_keys=["job_id", "id"],
            distribution_keys=["sub_job_id"],
            buckets=16,
        )

    # Reject missing unique_keys when schema has no 'id' column
    no_id_schema = pa.schema(
        [
            pa.field("job_id", pa.string(), nullable=False),
            pa.field("session_id", pa.string(), nullable=False),
        ]
    )
    with pytest.raises(ValueError, match="requires explicit unique_keys"):
        compile_create_table_plan(table_name="custom_metrics", schema=no_id_schema)

    # Reject float column in unique_keys
    with pytest.raises(ValueError, match="unsupported Doris key type"):
        compile_create_table_plan(
            table_name="bad_key_tbl",
            schema=WT_LANDING_SCHEMA,
            unique_keys=["reward"],
        )


def test_offline_create_table_catalog_miss_physical_exists_never_drops():
    """P0 2.1 offline regression: physical table exists while catalog misses -> create must NEVER issue DROP."""
    from unittest.mock import MagicMock

    import dldb

    session = dldb.connect("doris://root:@127.0.0.1:9030/test_db", _lazy_connect=True)
    executed_sqls: list[str] = []
    physical_tables = {"orphan_tbl"}
    catalog_rows: list[dict] = []

    def fake_execute(sql: str, params=None) -> int:
        executed_sqls.append(sql.strip())
        if sql.strip().upper().startswith("DROP TABLE"):
            physical_tables.discard("orphan_tbl")
        elif sql.strip().upper().startswith("CREATE TABLE `ORPHAN_TBL`"):
            physical_tables.add("orphan_tbl")
        return 1

    def fake_query_tuples(sql: str, params=None):
        if sql.strip().upper().startswith("SHOW TABLES"):
            return [(t,) for t in sorted(physical_tables)], ["Tables_in_test_db"]
        return [], []

    def fake_query_dicts(sql: str, params=None):
        if "__dldb_information_schema" in sql:
            return list(catalog_rows)
        return []

    session.client.execute = MagicMock(side_effect=fake_execute)
    session.client.query_tuples = MagicMock(side_effect=fake_query_tuples)
    session.client.query_dicts = MagicMock(side_effect=fake_query_dicts)

    # 1. Default mode="create" sees physical table even when catalog is empty, raises ValueError, and NEVER drops!
    with pytest.raises(ValueError, match="already exists"):
        session.create_table("orphan_tbl", ETL_STATE_SCHEMA, mode="create")

    assert not any("DROP TABLE" in s.upper() for s in executed_sqls)
    assert "orphan_tbl" in physical_tables

    # 2. Explicit mode="overwrite" is allowed to DROP and recreate cleanly
    session.create_table(
        "orphan_tbl",
        ETL_STATE_SCHEMA,
        mode="overwrite",
        unique_keys=["id"],
        buckets=4,
    )
    drop_indices = [i for i, s in enumerate(executed_sqls) if "DROP TABLE" in s.upper()]
    create_indices = [
        i for i, s in enumerate(executed_sqls) if s.upper().startswith("CREATE TABLE `ORPHAN_TBL`")
    ]
    assert len(drop_indices) == 1
    assert len(create_indices) == 1
    assert drop_indices[0] < create_indices[0]

    # 3. Subsequent mode="create" when catalog hits also raises without issuing another DROP
    executed_sqls.clear()
    with pytest.raises(ValueError, match="already exists"):
        session.create_table("orphan_tbl", ETL_STATE_SCHEMA, mode="create")
    assert not any("DROP TABLE" in s.upper() for s in executed_sqls)


def test_compile_ddl_etl_state_defaults_to_id_when_unpartitioned():
    from dldb.doris.schema import compile_create_table_plan

    plan = compile_create_table_plan(
        table_name="wt_etl_watermark_state",
        schema=ETL_STATE_SCHEMA,
    )
    assert plan.unique_keys == ("id",)
    assert plan.distribution_keys == ("id",)
    assert "`id` VARCHAR(1024) NOT NULL" in plan.ddl_sql
    assert plan.ddl_sql.index("`id` VARCHAR(1024)") < plan.ddl_sql.index("`status` STRING")


@pytest.mark.doris_e2e
def test_e2e_create_table_never_drops_existing_physical_table_in_create_mode(doris_session):
    # Simulate an existing physical table in Doris that is NOT registered in __dldb_information_schema
    doris_session.client.execute(
        """
        CREATE TABLE `preexisting_tbl` (
            `id` VARCHAR(64) NOT NULL,
            `val` STRING NULL
        ) UNIQUE KEY(`id`)
        DISTRIBUTED BY HASH(`id`) BUCKETS 2
        PROPERTIES ("enable_unique_key_merge_on_write" = "true")
        """
    )
    doris_session.client.execute("INSERT INTO `preexisting_tbl` VALUES ('k1', 'must-survive')")

    # mode='create' MUST fail and MUST NOT drop `preexisting_tbl`!
    with pytest.raises(ValueError, match="already exists"):
        doris_session.create_table(
            "preexisting_tbl",
            ETL_STATE_SCHEMA,
            mode="create",
        )
    rows, _ = doris_session.client.query_tuples("SELECT `id`, `val` FROM `preexisting_tbl`")
    assert rows == [("k1", "must-survive")]

    # Explicit mode='overwrite' replaces the table cleanly
    doris_session.create_table(
        "preexisting_tbl",
        ETL_STATE_SCHEMA,
        mode="overwrite",
        unique_keys=["id"],
        buckets=4,
    )
    assert doris_session.get_schema("preexisting_tbl") == ETL_STATE_SCHEMA
    assert doris_session.count_rows("preexisting_tbl") == 0


@pytest.mark.doris_e2e
def test_e2e_create_table_strict_schema_roundtrip_and_modes(doris_session):
    doris_session.create_table(
        "wt_landing",
        WT_LANDING_SCHEMA,
        unique_keys=["job_id", "id"],
        distribution_keys=["job_id", "id"],
        buckets=8,
    )
    assert doris_session.table_exists("wt_landing") is True
    assert "wt_landing" in doris_session.list_tables()
    assert "__dldb_information_schema" not in doris_session.list_tables()

    # Logical Arrow schema (including nullable=True on job_id & large_string) round-trips identically
    actual_schema = doris_session.get_schema("wt_landing")
    assert actual_schema == WT_LANDING_SCHEMA

    with pytest.raises(ValueError, match="already exists"):
        doris_session.create_table(
            "wt_landing",
            WT_LANDING_SCHEMA,
            mode="create",
            unique_keys=["job_id", "id"],
        )

    # Simple state table without explicit unique_keys defaults to UNIQUE KEY(id)
    doris_session.create_table("etl_state", ETL_STATE_SCHEMA)
    assert doris_session.get_schema("etl_state") == ETL_STATE_SCHEMA
    doris_session.create_table("etl_state", ETL_STATE_SCHEMA, mode="overwrite")
    assert doris_session.get_schema("etl_state") == ETL_STATE_SCHEMA

    doris_session.add_columns("etl_state", [pa.field("extra_note", pa.large_string())])
    updated = doris_session.get_schema("etl_state")
    assert updated.field("extra_note").type == pa.large_string()

    doris_session.drop_table("etl_state")
    assert doris_session.table_exists("etl_state") is False
