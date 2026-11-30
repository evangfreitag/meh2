import pandas as pd
from pyspark.sql import functions as F, Window


def quote(c):
    return F.col("`" + c.replace("`", "``") + "`")


def auc_all_columns(df, label_col, max_rows=500_000, smoothing=20):
    dtypes = dict(df.dtypes)
    feature_cols = [c for c in df.columns if c != label_col]
    safe = {c: f"c{i}" for i, c in enumerate(feature_cols)}

    def kind_of(dtype):
        if dtype.startswith(("date", "timestamp")):
            return "numeric"
        if dtype in ("tinyint", "smallint", "int", "bigint", "float", "double", "boolean") or dtype.startswith("decimal"):
            return "numeric"
        if dtype == "string":
            return "categorical"
        return "skipped"

    kinds = {c: kind_of(dtypes[c]) for c in feature_cols}
    numeric_cols = [c for c in feature_cols if kinds[c] == "numeric"]
    cat_cols = [c for c in feature_cols if kinds[c] == "categorical"]

    def nan_to_null(c):
        if dtypes[c] in ("float", "double"):
            return F.when(F.isnan(quote(c)), F.lit(None)).otherwise(quote(c)).alias(safe[c])
        return quote(c).alias(safe[c])

    if dtypes[label_col] == "string":
        text = F.lower(F.trim(quote(label_col)))
        value_counts = df.groupBy(text.alias("v")).count().filter(F.col("v").isNotNull()).orderBy("count").collect()
        values = [r["v"] for r in value_counts]
        true_values = ["1", "1.0", "true", "t", "y", "yes"]
        false_values = ["0", "0.0", "false", "f", "n", "no"]
        if all(v in true_values + false_values for v in values):
            label = F.when(text.isin(*true_values), 1.0).when(text.isin(*false_values), 0.0)
        elif len(values) == 2:
            positive = values[0]
            print(f"label '{label_col}': treating '{positive}' as 1 (the rarer value) and '{values[1]}' as 0")
            label = F.when(text.isNull(), F.lit(None)).when(text == positive, 1.0).otherwise(0.0)
        else:
            raise ValueError(f"Label '{label_col}' needs exactly two values, found: {values[:10]}")
    else:
        label = quote(label_col).cast("double")

    base = df.select(label.alias("label"), *[nan_to_null(c) for c in feature_cols])
    base = base.filter(F.col("label").isin(0.0, 1.0))
    n_rows = base.count()
    if n_rows == 0:
        seen = [r[0] for r in df.select(quote(label_col)).distinct().limit(10).collect()]
        raise ValueError(f"No rows with a usable 0/1 label in '{label_col}'. Values seen: {seen}")
    if n_rows > max_rows:
        base = base.sample(fraction=max_rows / n_rows, seed=0)
    base = base.withColumn("fold", (F.rand(seed=1) < 0.5).cast("int")).cache()
    n_rows = base.count()
    prior = base.agg(F.mean(F.col("label")).alias("prior")).first()[0]

    # null rate and approx distinct for every column, one pass
    stat_exprs = []
    for c in feature_cols:
        stat_exprs.append(F.mean(F.col(safe[c]).isNull().cast("int")).alias(f"{safe[c]}__null"))
        stat_exprs.append(F.approx_count_distinct(F.col(safe[c])).alias(f"{safe[c]}__nd"))
    stats = base.agg(*stat_exprs).first().asDict()
    stats_df = spark.createDataFrame(
        [(c, kinds[c], stats[f"{safe[c]}__null"], stats[f"{safe[c]}__nd"] / n_rows) for c in feature_cols],
        schema="column string, kind string, null_rate double, unique_ratio double",
    )

    def to_long(cols, value_expr):
        pairs = F.array(*[F.struct(F.lit(c).alias("column"), value_expr(c).alias("value")) for c in cols])
        long_df = base.select("label", "fold", F.explode(pairs).alias("p"))
        return long_df.select("label", "fold", F.col("p.column").alias("column"), F.col("p.value").alias("value"))

    def numeric_value(c):
        if dtypes[c].startswith(("date", "timestamp")):
            return F.col(safe[c]).cast("timestamp").cast("double")
        return F.col(safe[c]).cast("double")

    pos = F.sum(F.col("label")).alias("pos")
    neg = F.sum(1 - F.col("label")).alias("neg")
    parts = []

    if numeric_cols:
        long_num = to_long(cols=numeric_cols, value_expr=numeric_value).filter(F.col("value").isNotNull())
        parts.append(long_num.groupBy("column", F.col("value").alias("score")).agg(pos, neg))

    if cat_cols:
        long_cat = to_long(cols=cat_cols, value_expr=lambda c: F.col(safe[c])).filter(F.col("value").isNotNull())
        counts = long_cat.groupBy("column", "value", "fold").agg(pos, neg)
        other = counts.select(
            "column", "value", (1 - F.col("fold")).alias("fold"),
            F.col("pos").alias("o_pos"), F.col("neg").alias("o_neg"),
        )
        joined = counts.join(other, on=["column", "value", "fold"], how="left")
        o_pos = F.coalesce(F.col("o_pos"), F.lit(0.0))
        o_neg = F.coalesce(F.col("o_neg"), F.lit(0.0))
        score = (o_pos + smoothing * prior) / (o_pos + o_neg + smoothing)
        encoded = joined.select("column", score.alias("score"), "pos", "neg")
        parts.append(encoded.groupBy("column", "score").agg(F.sum("pos").alias("pos"), F.sum("neg").alias("neg")))

    if not parts:
        base.unpersist()
        return stats_df.toPandas().assign(n_used=None, auc=None, strength=None)

    scored = parts[0]
    for p in parts[1:]:
        scored = scored.unionByName(p)

    w = Window.partitionBy("column").orderBy("score").rowsBetween(Window.unboundedPreceding, -1)
    scored = scored.withColumn("neg_below", F.coalesce(F.sum(F.col("neg")).over(w), F.lit(0.0)))
    per_col = scored.groupBy("column").agg(
        F.sum("pos").alias("P"),
        F.sum("neg").alias("N"),
        F.sum(F.col("pos") * (F.col("neg_below") + 0.5 * F.col("neg"))).alias("U"),
    )
    per_col = per_col.select(
        "column",
        (F.col("P") + F.col("N")).alias("n_used"),
        (F.col("U") / F.when(F.col("P") * F.col("N") > 0, F.col("P") * F.col("N"))).alias("auc"),
    )

    out = stats_df.join(per_col, on="column", how="left")
    out = out.withColumn(
        "strength",
        F.when(F.col("kind") == "numeric", F.greatest(F.col("auc"), 1 - F.col("auc"))).otherwise(F.col("auc")),
    )
    result = out.orderBy(F.col("strength").desc_nulls_last()).toPandas()
    base.unpersist()
    return result


def auc_in_chunks(df, label_col, chunk_size=50, max_rows=500_000, smoothing=20):
    feature_cols = [c for c in df.columns if c != label_col]
    results = []
    for i in range(0, len(feature_cols), chunk_size):
        chunk = feature_cols[i:i + chunk_size]
        result = auc_all_columns(df=df.select(quote(label_col), *[quote(c) for c in chunk]), label_col=label_col, max_rows=max_rows, smoothing=smoothing)
        print(f"columns {i + 1} to {i + len(chunk)} of {len(feature_cols)} done")
        display(result)
        results.append(result)
    final = pd.concat(results).sort_values(by="strength", ascending=False, na_position="last")
    return final


final = auc_in_chunks(df=df, label_col="label", chunk_size=50)
display(final)
