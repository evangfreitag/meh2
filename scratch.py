from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import reduce

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def list_catalogs() -> list[str]:
    """Every catalog you can see, except the built-in ones that don't hold your data."""
    names = [r[0] for r in spark.sql("show catalogs").collect()]
    skip = ["system", "samples", "__databricks_internal", "hive_metastore"]
    return [n for n in names if n not in skip]


def find_column_names(catalogs: list[str], pattern: str) -> DataFrame:
    """Columns (any type) whose name matches the pattern, in every table and view you can see."""
    pieces = []
    for catalog in catalogs:
        try:
            pieces.append(spark.sql(f"""
                select table_catalog, table_schema, table_name, column_name, data_type
                from `{catalog}`.information_schema.columns
                where table_schema != 'information_schema'
                  and column_name rlike '(?i){pattern}'
            """))
        except Exception as e:
            print(f"skipped catalog {catalog}: {str(e)[:150]}")
    return reduce(DataFrame.unionByName, pieces)


def list_string_columns(catalogs: list[str]) -> dict[str, list[str]]:
    """Dict of full table name -> its string columns. Views are left out so nothing is scanned twice."""
    out: dict[str, list[str]] = {}
    for catalog in catalogs:
        try:
            rows = spark.sql(f"""
                select c.table_catalog, c.table_schema, c.table_name, c.column_name
                from `{catalog}`.information_schema.columns c
                join `{catalog}`.information_schema.tables t
                  on c.table_catalog = t.table_catalog
                 and c.table_schema = t.table_schema
                 and c.table_name = t.table_name
                where c.table_schema != 'information_schema'
                  and c.data_type = 'STRING'
                  and t.table_type not in ('VIEW', 'FOREIGN')
            """).collect()
        except Exception as e:
            print(f"skipped catalog {catalog}: {str(e)[:150]}")
            continue
        for r in rows:
            full_name = f"`{r['table_catalog']}`.`{r['table_schema']}`.`{r['table_name']}`"
            out.setdefault(full_name, []).append(r["column_name"])
    return out


def scan_table(
    full_name: str, string_cols: list[str], pattern: str, max_rows: int
) -> list[tuple[str, str, int, str]]:
    """For one table: (table, column, number of matching rows, one example value) for each column that has a match."""
    df = spark.table(full_name).select(*string_cols).limit(max_rows)
    aggs = []
    for i, c in enumerate(string_cols):
        match = F.col(f"`{c}`").rlike(f"(?i){pattern}")
        aggs.append(F.sum(match.cast("int")).alias(f"hits_{i}"))
        aggs.append(F.first(F.when(match, F.col(f"`{c}`")), ignorenulls=True).alias(f"example_{i}"))
    row = df.agg(*aggs).collect()[0]
    return [
        (full_name, c, int(row[f"hits_{i}"]), row[f"example_{i}"])
        for i, c in enumerate(string_cols)
        if row[f"hits_{i}"]
    ]


def find_values(
    tables: dict[str, list[str]], pattern: str, max_rows: int, workers: int
) -> tuple[list[tuple[str, str, int, str]], list[tuple[str, str]]]:
    """Scan every table, several at a time. Returns (matches, tables that failed with the reason)."""
    hits: list[tuple[str, str, int, str]] = []
    failed: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(scan_table, full_name=name, string_cols=cols, pattern=pattern, max_rows=max_rows): name
            for name, cols in tables.items()
        }
        for i, future in enumerate(as_completed(futures), start=1):
            try:
                hits += future.result()
            except Exception as e:
                failed.append((futures[future], str(e)[:200]))
            if i % 100 == 0:
                print(f"scanned {i} of {len(tables)} tables, {len(hits)} matching columns so far, {len(failed)} failed")
    return hits, failed


# ---------- run it ----------

pattern = "subro(?!ut)|s[uo]?b+[ _-]?r[aiou]{0,2}g"   # subrogation, subro, SubroIQ, Subro IQ, sub-rogation, plus common misspellings (ignores upper/lower case)
workers = 8                # how many tables are scanned at the same time
max_rows = 1_000_000       # looks at the first 1 million rows of each table

catalogs = list_catalogs()

# 1. columns with subrogation in the name (you already have this one, so you can comment it out)
display(find_column_names(catalogs=catalogs, pattern=pattern))

# 2. string columns with subrogation in the values
tables = list_string_columns(catalogs=catalogs)
print(f"scanning {len(tables)} tables")
hits, failed = find_values(tables=tables, pattern=pattern, max_rows=max_rows, workers=workers)

display(spark.createDataFrame(hits, "table string, column string, matching_rows long, example_value string"))
display(spark.createDataFrame(failed, "table string, reason string"))
