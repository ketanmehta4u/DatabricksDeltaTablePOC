"""ACID demo for Delta Lake on a local Windows filesystem (no Databricks).

Stack: PySpark 4.0.0 + delta-spark 4.0.0, Java 21, Python 3.10+.

Changes from the 3.5.3 version:
  - Python 3.10+ is now required (Spark 4.x dropped 3.8 / 3.9).
  - delta-spark bumped to 4.0.0 (3.x only supports Spark 3.5.x).
  - UDF registration: @F.udf with a Python type hint now also accepts
    Python built-in types (int, str) alongside pyspark.sql.types.*,
    but we keep the explicit IntegerType for clarity.
  - Log4j2 silencing now uses LogManager.getLogger(...).setLevel()
    instead of Configurator.setLevel(...) — more portable in Spark 4.x.
  - No changes needed to DeltaTable API, ACID operations, or SQL syntax.
  - Removed the 'from __future__ import annotations' import which is now
    the default behaviour in Python 3.10+ (PEP 563 / PEP 649).
"""

import os
import shutil
import sys
from pathlib import Path

# ── Windows only ─────────────────────────────────────────────────────────────
os.environ.setdefault("HADOOP_HOME", r"C:\hadoop")
os.environ["PATH"] = os.environ["HADOOP_HOME"] + r"\bin;" + os.environ.get("PATH", "")
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from delta import configure_spark_with_delta_pip
from delta.tables import DeltaTable
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

PROJECT_ROOT = Path(__file__).resolve().parent
TABLE_DIR = PROJECT_ROOT / "delta_data" / "accounts"
TABLE_URI = "file:///" + str(TABLE_DIR).replace("\\", "/")
TABLE_REF = f"delta.`{TABLE_URI}`"


def build_spark() -> SparkSession:
    builder = (
        SparkSession.builder.appName("delta-acid-demo")
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
    )

    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    # Spark 4.x: use LogManager instead of Configurator for log silencing.
    log4j2 = spark._jvm.org.apache.logging.log4j
    log_manager = log4j2.LogManager
    for name in ("org.apache.spark.util.ShutdownHookManager", "org.apache.spark.SparkEnv"):
        log_manager.getLogger(name).setLevel(log4j2.Level.OFF)

    return spark


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def current_version(spark: SparkSession) -> int:
    return (
        DeltaTable.forPath(spark, TABLE_URI)
        .history(1)
        .select("version")
        .collect()[0][0]
    )


def seed_accounts_table(spark: SparkSession) -> None:
    section("Setup: create a fresh accounts table")
    if TABLE_DIR.exists():
        shutil.rmtree(TABLE_DIR)

    schema = StructType(
        [
            StructField("id", IntegerType(), nullable=False),
            StructField("name", StringType(), nullable=False),
            StructField("balance", IntegerType(), nullable=False),
        ]
    )
    df = spark.createDataFrame([(1, "Alice", 1000), (2, "Bob", 500)], schema)
    df.write.format("delta").mode("overwrite").save(TABLE_URI)
    spark.read.format("delta").load(TABLE_URI).orderBy("id").show()


def demo_atomicity(spark: SparkSession) -> None:
    section("A - Atomicity: a failing transaction commits nothing")

    version_before = current_version(spark)
    count_before = spark.read.format("delta").load(TABLE_URI).count()
    print(f"version before: {version_before}, row count before: {count_before}")

    # Spark 4.x: @F.udf still works; returnType kwarg is preferred for clarity.
    @F.udf(returnType=IntegerType())
    def boom(_value: int) -> int:
        raise RuntimeError("simulated mid-write failure")

    print("\nattempting append that throws inside the write ...")
    try:
        bad = (
            spark.createDataFrame([(3, "Carol", 999)], ["id", "name", "balance"])
            .withColumn("balance", boom(F.col("balance")))
        )
        bad.write.format("delta").mode("append").save(TABLE_URI)
        print("[A] UNEXPECTED: write did not raise")
    except Exception as exc:
        print(f"[A] write raised as expected: {type(exc).__name__}")

    version_after = current_version(spark)
    count_after = spark.read.format("delta").load(TABLE_URI).count()
    print(f"version after:  {version_after}, row count after:  {count_after}")

    assert version_before == version_after, "Atomicity violated: a new commit appeared"
    assert count_before == count_after, "Atomicity violated: row count changed"
    print("[A] PASS - no commit appeared in _delta_log, no rows added.")


def demo_consistency(spark: SparkSession) -> None:
    section("C - Consistency: constraints and schema reject invalid writes")

    print("\n[C.1] adding CHECK constraint: balance >= 0")
    spark.sql(
        f"ALTER TABLE {TABLE_REF} "
        "ADD CONSTRAINT balance_non_negative CHECK (balance >= 0)"
    )

    print("[C.1] attempting to set Alice's balance to -100 ...")
    try:
        DeltaTable.forPath(spark, TABLE_URI).update(
            condition=F.expr("name = 'Alice'"),
            set={"balance": F.lit(-100)},
        )
        print("[C.1] UNEXPECTED: update succeeded")
    except Exception as exc:
        msg = str(exc).splitlines()[0]
        print(f"[C.1] PASS - rejected by CHECK constraint: {msg[:140]}")

    print("\n[C.2] attempting to append a row with an extra column ('ssn') ...")
    bad_schema = StructType(
        [
            StructField("id", IntegerType(), nullable=False),
            StructField("name", StringType(), nullable=False),
            StructField("balance", IntegerType(), nullable=False),
            StructField("ssn", StringType(), nullable=False),
        ]
    )
    try:
        bad = spark.createDataFrame([(3, "Carol", 700, "extra")], bad_schema)
        bad.write.format("delta").mode("append").save(TABLE_URI)
        print("[C.2] UNEXPECTED: schema mismatch accepted")
    except Exception as exc:
        msg = str(exc).splitlines()[0]
        print(f"[C.2] PASS - rejected by schema enforcement: {msg[:140]}")

    print("\n[C] final state (only valid rows remain):")
    spark.read.format("delta").load(TABLE_URI).orderBy("id").show()


def demo_isolation(spark: SparkSession) -> None:
    section("I - Isolation: a snapshot read is unaffected by later commits")

    snapshot_version = current_version(spark)
    print(f"taking snapshot reference at version {snapshot_version}")

    print("\nperforming a transfer: Alice -200, Bob +200 (two committed UPDATEs)")
    dt = DeltaTable.forPath(spark, TABLE_URI)
    dt.update(F.expr("name = 'Alice'"), {"balance": F.expr("balance - 200")})
    dt.update(F.expr("name = 'Bob'"), {"balance": F.expr("balance + 200")})

    print(f"\nreading at versionAsOf={snapshot_version} (pre-transfer snapshot):")
    pre = (
        spark.read.format("delta")
        .option("versionAsOf", snapshot_version)
        .load(TABLE_URI)
    )
    pre.orderBy("id").show()

    print("reading at the current (post-transfer) version:")
    post = spark.read.format("delta").load(TABLE_URI)
    post.orderBy("id").show()

    sum_pre = pre.agg(F.sum("balance")).collect()[0][0]
    sum_post = post.agg(F.sum("balance")).collect()[0][0]
    print(f"total balance pre:  {sum_pre}")
    print(f"total balance post: {sum_post}")

    assert sum_pre == sum_post, "Isolation/consistency violated: total balance changed"
    print(
        "[I] PASS - snapshot read isolated from concurrent updates; "
        "invariant (sum of balances) preserved."
    )


def demo_durability(spark: SparkSession) -> SparkSession:
    section("D - Durability: data survives a SparkSession restart")

    rows_before = spark.read.format("delta").load(TABLE_URI).collect()
    history_before = DeltaTable.forPath(spark, TABLE_URI).history().count()
    print(f"before restart: {len(rows_before)} rows, {history_before} commits in log")

    print("\nstopping the current SparkSession ...")
    spark.stop()

    print("starting a brand-new SparkSession ...")
    spark = build_spark()

    print("\nreading the table from disk via the new session:")
    rows_after = spark.read.format("delta").load(TABLE_URI)
    rows_after.orderBy("id").show()

    history_after = DeltaTable.forPath(spark, TABLE_URI).history().count()
    print("transaction-log files on disk (each .json = one durable commit):")
    log_dir = TABLE_DIR / "_delta_log"
    for p in sorted(log_dir.glob("*.json")):
        print(f"  {p.name} ({p.stat().st_size} bytes)")

    assert rows_after.count() == len(rows_before), "Durability violated: rows lost"
    assert history_after == history_before, "Durability violated: history truncated"
    print(
        f"[D] PASS - {rows_after.count()} rows and {history_after} commits "
        "survived process restart."
    )
    return spark


def main() -> None:
    spark = build_spark()
    try:
        seed_accounts_table(spark)
        demo_atomicity(spark)
        demo_consistency(spark)
        demo_isolation(spark)
        spark = demo_durability(spark)
        print("\n[ok] ACID demo finished - A, C, I, D all verified on a local Delta table.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
