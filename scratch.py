from pyspark.sql import functions as F


def add_match_flag(df, col_a, col_b, new_col):
    def clean(c):
        return F.regexp_replace(F.lower(F.trim(F.col(c))), r"\s+", " ")

    return df.withColumn(
        colName=new_col,
        col=F.when(F.col(col_a).isNull() | F.col(col_b).isNull(), F.lit(None)).otherwise(clean(col_a) == clean(col_b)),
    )

df = add_match_flag(df=df, col_a="full_name", col_b="other_name", new_col="names_match")

display(
    df.groupBy("names_match").count().orderBy("names_match")
)
