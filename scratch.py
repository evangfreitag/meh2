from pyspark.sql.types import NumericType, BooleanType, IntegralType

def candidate_cols(df, label_col, max_unique_share):
    cols = [
        f.name for f in df.schema.fields
        if isinstance(f.dataType, (NumericType, BooleanType)) and f.name != label_col
    ]
    stats = df.agg(
        F.count("*").alias("n"),
        *[F.approx_count_distinct(c).alias(c) for c in cols],
    ).first().asDict()
    integer_cols = {f.name for f in df.schema.fields if isinstance(f.dataType, IntegralType)}
    return [
        c for c in cols
        if stats[c] >= 2 and not (c in integer_cols and stats[c] / stats["n"] >= max_unique_share)
    ]

def auc_all(df, label_col, max_unique_share):
    rows = [
        (c, auc(df=df, prob_col=c, label_col=label_col))
        for c in candidate_cols(df=df, label_col=label_col, max_unique_share=max_unique_share)
    ]
    out = spark.createDataFrame(rows, schema="column string, auc double")
    return (
        out.filter(~F.isnan("auc"))
        .withColumn("strength", F.abs(F.col("auc") - 0.5))
        .orderBy(F.desc("strength"))
    )

display(auc_all(df=df, label_col="ai_flagged", max_unique_share=0.9))
