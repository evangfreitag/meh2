import pandas as pd
from pyspark.sql import functions as F


def quote(c):
    return F.col("`" + c.replace("`", "``") + "`")


def empty_or_constant_columns(df):
    dtypes = dict(df.dtypes)
    cols = [c for c in df.columns if not dtypes[c].startswith("map")]
    safe = {c: f"c{i}" for i, c in enumerate(cols)}

    def cleaned(c):
        if dtypes[c] == "string":
            return F.when(F.trim(quote(c)) == "", F.lit(None)).otherwise(quote(c))
        if dtypes[c] in ("float", "double"):
            return F.when(F.isnan(quote(c)), F.lit(None)).otherwise(quote(c))
        return quote(c)

    exprs = [F.count(F.lit(1)).alias("n_rows")]
    for c in cols:
        exprs.append(F.sum(cleaned(c).isNull().cast("int")).alias(f"{safe[c]}__nulls"))
        exprs.append(F.countDistinct(cleaned(c)).alias(f"{safe[c]}__distinct"))
    stats = df.agg(*exprs).first().asDict()

    n_rows = stats["n_rows"]
    rows = []
    for c in cols:
        n_null = stats[f"{safe[c]}__nulls"] or 0
        n_distinct = stats[f"{safe[c]}__distinct"]
        if n_null == n_rows:
            reason = "all null"
        elif n_distinct == 1 and n_null == 0:
            reason = "constant"
        elif n_distinct == 1:
            reason = "constant plus nulls"
        else:
            continue
        rows.append((c, dtypes[c], n_rows, n_null, n_distinct, reason))
    return pd.DataFrame(rows, columns=["column", "dtype", "n_rows", "n_null", "n_distinct", "reason"])


dead = empty_or_constant_columns(df=df)
display(dead.sort_values(by="reason"))
print(dead["reason"].value_counts().to_string())
