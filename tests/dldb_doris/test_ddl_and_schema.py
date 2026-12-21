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


def test_compile_ddl_rejects_invalid_configs_and_legacy_logical_partitions():
    from dldb.doris.schema import compile_create_table_plan

    # Reject logical HASH / partition_column on Doris
    with pytest.raises(ValueError, match="logical partition_column"):
        compile_create_table_plan(
            table_name="wt_landing",
            schema=WT_LANDING_SCHEMA,
            partition_column="sub_job_id",
            partition_type="HASH",
            partitions=128,
            unique_keys=["job_id", "id"],
        )

    # Reject distribution_keys not subset of unique_keys
    with pytest.raises(ValueError, match="subset of unique_keys"):
        compile_create_table_plan(
            table_name="wt_landing",
            schema=WT_LANDING_SCHEMA,
            unique_keys=["job_id", "id"],
            distribution_keys=["sub_job_id"],
            buckets=16,
        )

    # Reject disabling Merge-on-Write
    with pytest.raises(ValueError, match="enable_unique_key_merge_on_write"):
        compile_create_table_plan(
            table_name="wt_landing",
            schema=WT_LANDING_SCHEMA,
            unique_keys=["job_id", "id"],
            properties={"enable_unique_key_merge_on_write": "false"},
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
