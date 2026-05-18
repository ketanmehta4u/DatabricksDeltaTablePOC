"""POC: read & write a Delta Lake table locally (no Databricks, no cloud).

Stack: PySpark 4.0.0 + delta-spark 4.0.0, on Java 21, with Hadoop/winutils on Windows.

Changes from the 3.5.3 version:
  - PySpark 4.x requires Python 3.10+ (dropped 3.8/3.9 support).
  - delta-spark 4.0.0 pairs with PySpark 4.x (delta-spark 3.x only supports Spark 3.5.x).
  - configure_spark_with_delta_pip is still available and works the same way.
  - Log4j2 logger lookup via spark._jvm now uses LogManager instead of the
    Configurator shortcut, which is more reliable across Spark 4.x JVM versions.
  - Java 8 support is dropped in Spark 4.x; JAVA_HOME must point to JDK 17 or 21.
  - Scala is now locked to 2.13 (Spark 4 dropped Scala 2.12).
"""

import os
import sys
from pathlib import Path

# ── Windows only: point Spark at winutils ────────────────────────────────────
os.environ.setdefault("HADOOP_HOME", r"C:\hadoop")
os.environ["PATH"] = os.environ["HADOOP_HOME"] + r"\bin;" + os.environ.get("PATH", "")

# Force PySpark to use the current interpreter (required on Windows).
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from delta import configure_spark_with_delta_pip  # pip install delta-spark==4.0.0
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

PROJECT_ROOT = Path(__file__).resolve().parent
TABLE_DIR = PROJECT_ROOT / "delta_data" / "people"
TABLE_URI = "file:///" + str(TABLE_DIR).replace("\\", "/")


def build_spark() -> SparkSession:
    builder = (
        SparkSession.builder.appName("delta-poc")
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        # Suppress the noisy local-mode UI / network warnings.
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        # Spark 4.x: adaptive query execution is on by default; keep it.
        # No other builder changes needed vs. the 3.5 version.
    )

    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    _silence_windows_shutdown_noise(spark)
    return spark


def _silence_windows_shutdown_noise(spark: SparkSession) -> None:
    """Suppress harmless 'Failed to delete' shutdown-hook spam on Windows.

    Spark 4.x change: use LogManager.getLogger(...).setLevel() via the JVM
    instead of the Configurator helper, which is more stable across log4j2
    versions bundled with Spark 4.
    """
    log4j2 = spark._jvm.org.apache.logging.log4j
    log_manager = log4j2.LogManager

    noisy_loggers = (
        "org.apache.spark.util.ShutdownHookManager",
        "org.apache.spark.SparkEnv",
    )
    for name in noisy_loggers:
        log_manager.getLogger(name).setLevel(log4j2.Level.OFF)


def write_sample_table(spark: SparkSession) -> None:
    print(f"\n[write] creating Delta table at {TABLE_URI}")
    df = spark.createDataFrame(
        [
            (1, "Alice", "Engineering", 95000),
            (2, "Bob", "Engineering", 87000),
            (3, "Carol", "Sales", 78000),
            (4, "Dan", "Sales", 72000),
            (5, "Eve", "Marketing", 81000),
        ],
        ["id", "name", "dept", "salary"],
    )
    df.write.format("delta").mode("overwrite").save(TABLE_URI)
    print("[write] done")


def read_table(spark: SparkSession) -> None:
    print(f"\n[read] reading Delta table from {TABLE_URI}")
    df = spark.read.format("delta").load(TABLE_URI)
    df.show(truncate=False)
    print(f"[read] row count: {df.count()}")

    print("\n[read] aggregation: avg salary by dept")
    df.groupBy("dept").agg(F.round(F.avg("salary"), 0).alias("avg_salary")).show()


def demo_delta_features(spark: SparkSession) -> None:
    """Show two things Parquet can't do: ACID update + table history."""
    from delta.tables import DeltaTable

    print("\n[delta] giving everyone in Sales a 10% raise (ACID UPDATE)")
    dt = DeltaTable.forPath(spark, TABLE_URI)
    dt.update(
        condition=F.expr("dept = 'Sales'"),
        set={"salary": F.expr("CAST(salary * 1.10 AS INT)")},
    )
    spark.read.format("delta").load(TABLE_URI).orderBy("id").show()

    print("[delta] transaction history (each commit is a version):")
    dt.history().select("version", "timestamp", "operation", "operationMetrics").show(
        truncate=False
    )

    print("[delta] time travel: reading version 0 (before the raise)")
    (
        spark.read.format("delta")
        .option("versionAsOf", 0)
        .load(TABLE_URI)
        .orderBy("id")
        .show()
    )


def main() -> None:
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")
    try:
        write_sample_table(spark)
        read_table(spark)
        demo_delta_features(spark)
        print("\n[ok] POC finished — you read a Delta table without Databricks.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
