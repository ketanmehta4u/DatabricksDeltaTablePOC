# Delta Lake POC — reading Delta tables without Databricks

Proves that a Delta Lake table can be read and written from a plain local
Windows machine using PySpark + delta-spark, with no Databricks runtime.

## Environment used

| Component   | Version                                  |
|-------------|------------------------------------------|
| OS          | Windows 10                               |
| Python      | 3.9 (in `.venv/`)                        |
| Java        | 1.8 (JAVA_HOME = `C:\Program Files\Java\jdk1.8.0_202`) |
| Hadoop      | `C:\hadoop` with `winutils.exe` in `bin\` |
| PySpark     | 3.5.3                                    |
| delta-spark | 3.2.1                                    |

`HADOOP_HOME=C:\hadoop` must be set so Spark can find `winutils.exe` —
the POC script also sets it defensively at runtime.

## First-time setup

Already done, but for reproducibility:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running the POC

```powershell
.\.venv\Scripts\python.exe read_delta.py
```

First run downloads the Delta Lake JARs from Maven Central via
`configure_spark_with_delta_pip` (~30 MB, cached in `~/.ivy2/`).
Subsequent runs are offline.

## What the POC does

1. Builds a `SparkSession` with the Delta SQL extension and Delta catalog.
2. Writes a 5-row sample table to `./delta_data/people/` as a Delta table
   (`_delta_log/` + Parquet files).
3. Reads it back and runs an aggregation.
4. Performs an ACID `UPDATE` (10% raise for Sales) — something plain Parquet
   can't do.
5. Prints the transaction history.
6. Time-travels to version 0 to show the pre-update state.

## Reading an existing Delta table

Replace `TABLE_URI` in `read_delta.py` with the path to any Delta table on
disk and call `read_table(spark)`. Path format on Windows must be a URI:

```python
TABLE_URI = "file:///C:/path/to/your/delta_table"
```

## Notes

- Java 8 is deprecated in Spark 3.5 but still works. Spark 4.x would require
  Java 17.
- For Azure ADLS / S3 reads later, add the corresponding `hadoop-azure` /
  `hadoop-aws` jars via `spark.jars.packages` and provide credentials.
- A non-JVM alternative is the `deltalake` Python package (delta-rs); much
  lighter but a different API.
