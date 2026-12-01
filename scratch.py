from pyspark.sql import functions as F


def add_full_name(df, first_col, last_col, new_col):
    first = F.when(F.size(F.col(first_col)) > 0, F.col(first_col).getItem(0))
    last = F.when(F.size(F.col(last_col)) > 0, F.col(last_col).getItem(0))
    full = F.concat_ws(" ", first, last)
    return df.withColumn(
        colName=new_col,
        col=F.when(full == "", F.lit(None)).otherwise(full),
    )

df = add_full_name(df=df, first_col="first_names", last_col="last_names", new_col="full_name")
display(df.select("first_names", "last_names", "full_name"))
