from functools import reduce

from pyspark.ml.feature import Bucketizer
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


# ---------- helpers ----------

def melt(df: DataFrame, run_col: str, value_cols: list[str]) -> DataFrame:
    """Turn one column per metric into rows of (run_id, metric, value)."""
    pairs = ", ".join(f"'{c}', `{c}`" for c in value_cols)
    expr = f"stack({len(value_cols)}, {pairs}) as (metric, value)"
    return df.selectExpr(run_col, expr).withColumnRenamed(run_col, "run_id")


def make_baseline(df: DataFrame, bin_col: str) -> DataFrame:
    """Percent (as a fraction) of baseline rows in each bin or cluster."""
    total = df.count()
    return df.groupBy(bin_col).count().select(
        bin_col, (F.col("count") / total).alias("base_pct")
    )


def make_bins(build_df: DataFrame, col: str, num_bins: int) -> list[float]:
    """Cut points for a numeric column, taken from the baseline data."""
    probs = [i / num_bins for i in range(1, num_bins)]
    cuts = build_df.approxQuantile(col=col, probabilities=probs, relativeError=0.001)
    return [float("-inf")] + sorted(set(cuts)) + [float("inf")]


def add_bin(df: DataFrame, col: str, splits: list[float]) -> DataFrame:
    bucketizer = Bucketizer(
        splits=splits, inputCol=col, outputCol=col + "_bin", handleInvalid="keep"
    )
    return bucketizer.transform(df)


def psi_by_run(
    df: DataFrame, run_col: str, bin_col: str, base: DataFrame, metric_name: str
) -> DataFrame:
    """PSI each run against the baseline percents in `base`."""
    eps = 0.0001
    totals = df.groupBy(run_col).agg(F.count(F.lit(1)).alias("total"))
    cur = (
        df.groupBy(run_col, bin_col).count()
        .join(totals, on=run_col)
        .select(run_col, bin_col, (F.col("count") / F.col("total")).alias("cur_pct"))
    )
    grid = df.select(run_col).distinct().crossJoin(base)
    joined = grid.join(cur, on=[run_col, bin_col], how="left").fillna(0, subset=["cur_pct"])
    cur_p = F.greatest(F.col("cur_pct"), F.lit(eps))
    base_p = F.greatest(F.col("base_pct"), F.lit(eps))
    return (
        joined.withColumn("term", (cur_p - base_p) * F.log(cur_p / base_p))
        .groupBy(run_col).agg(F.sum("term").alias("value"))
        .select(F.col(run_col).alias("run_id"), F.lit(metric_name).alias("metric"), "value")
    )


# ---------- distances to the cluster centers ----------

def centers_from_build(
    build_df: DataFrame, cluster_col: str, feature_cols: list[str]
) -> list[list[float]]:
    """Only needed if you don't have the saved centers. A center is the average of its cluster's rows."""
    rows = (
        build_df.groupBy(cluster_col)
        .agg(*[F.avg(c).alias(c) for c in feature_cols])
        .orderBy(cluster_col)
        .collect()
    )
    return [[r[c] for c in feature_cols] for r in rows]


def add_center_distances(
    df: DataFrame, feature_cols: list[str], centers: list[list[float]]
) -> DataFrame:
    """Adds cluster, dist (to the closest center) and dist2 (to the second-closest).
    centers is a list with one row per cluster, cluster 0 first."""
    dists = []
    for center in centers:
        squares = [(F.col(c) - float(v)) ** 2 for c, v in zip(feature_cols, center)]
        dists.append(F.sqrt(sum(squares)))
    all_dists = F.array(*dists)
    sorted_dists = F.array_sort(all_dists)
    return (
        df.withColumn("cluster", F.array_position(all_dists, F.array_min(all_dists)) - 1)
        .withColumn("dist", sorted_dists[0])
        .withColumn("dist2", sorted_dists[1])
    )


# ---------- clustering metrics ----------

def cluster_size_pct(df: DataFrame, run_col: str, cluster_col: str) -> DataFrame:
    """Percent of rows in each cluster, each run."""
    totals = df.groupBy(run_col).agg(F.count(F.lit(1)).alias("total"))
    return (
        df.groupBy(run_col, cluster_col).count()
        .join(totals, on=run_col)
        .select(
            F.col(run_col).alias("run_id"),
            F.concat(F.lit("cluster_size_pct_"), F.col(cluster_col).cast("string")).alias("metric"),
            (100 * F.col("count") / F.col("total")).alias("value"),
        )
    )


def distance_metrics(
    df: DataFrame, build_df: DataFrame, run_col: str, cluster_col: str, dist_col: str
) -> DataFrame:
    """Average distance per cluster, and percent of rows beyond the baseline 99th percentile."""
    p99 = build_df.groupBy(cluster_col).agg(
        F.percentile_approx(col=dist_col, percentage=0.99).alias("p99")
    )
    out = (
        df.join(p99, on=cluster_col)
        .withColumn("far", (F.col(dist_col) > F.col("p99")).cast("int"))
        .groupBy(run_col, cluster_col)
        .agg(F.avg(dist_col).alias("avg_dist"), (100 * F.avg("far")).alias("far_pct"))
    )
    avg = out.select(
        F.col(run_col).alias("run_id"),
        F.concat(F.lit("avg_dist_"), F.col(cluster_col).cast("string")).alias("metric"),
        F.col("avg_dist").alias("value"),
    )
    far = out.select(
        F.col(run_col).alias("run_id"),
        F.concat(F.lit("far_pct_"), F.col(cluster_col).cast("string")).alias("metric"),
        F.col("far_pct").alias("value"),
    )
    return avg.unionByName(far)


def border_pct(
    df: DataFrame, build_df: DataFrame, run_col: str, dist_col: str, dist2_col: str
) -> DataFrame:
    """Percent of rows sitting on a border between two clusters.
    Border = gap between closest and second-closest is in the smallest 10% in the baseline."""
    gap = (F.col(dist2_col) - F.col(dist_col)) / F.col(dist2_col)
    cutoff = build_df.select(gap.alias("gap")).approxQuantile(
        col="gap", probabilities=[0.10], relativeError=0.001
    )[0]
    return (
        df.groupBy(run_col)
        .agg((100 * F.avg((gap < cutoff).cast("int"))).alias("value"))
        .select(F.col(run_col).alias("run_id"), F.lit("border_pct").alias("metric"), "value")
    )


def feature_drift(
    df: DataFrame,
    build_df: DataFrame,
    run_col: str,
    feature_cols: list[str],
    num_bins: int,
    label: str,
) -> DataFrame:
    """PSI per feature column each run. Call once for all rows, and once per cluster."""
    pieces = []
    for c in feature_cols:
        splits = make_bins(build_df=build_df, col=c, num_bins=num_bins)
        base = make_baseline(df=add_bin(build_df, c, splits), bin_col=c + "_bin")
        pieces.append(
            psi_by_run(
                df=add_bin(df, c, splits),
                run_col=run_col,
                bin_col=c + "_bin",
                base=base,
                metric_name=f"{label}_psi_{c}",
            )
        )
    return reduce(DataFrame.unionByName, pieces)


# ---------- rules metrics ----------
# These expect one row per record, one 0/1 column per rule (1 = rule fired).

def firing_rates(df: DataFrame, run_col: str, rule_cols: list[str]) -> DataFrame:
    """Percent of records each rule fires on, each run."""
    aggs = [(100 * F.avg(F.col(r).cast("int"))).alias(f"fire_pct_{r}") for r in rule_cols]
    wide = df.groupBy(run_col).agg(*aggs)
    return melt(df=wide, run_col=run_col, value_cols=[f"fire_pct_{r}" for r in rule_cols])


def coverage_metrics(df: DataFrame, run_col: str, rule_cols: list[str]) -> DataFrame:
    """Percent of records matching no rule, and percent matching more than one."""
    n_fired = sum(F.col(r).cast("int") for r in rule_cols)
    wide = df.groupBy(run_col).agg(
        (100 * F.avg((n_fired == 0).cast("int"))).alias("no_rule_pct"),
        (100 * F.avg((n_fired > 1).cast("int"))).alias("multi_rule_pct"),
    )
    return melt(df=wide, run_col=run_col, value_cols=["no_rule_pct", "multi_rule_pct"])


def outcome_gap(
    df: DataFrame, run_col: str, rule_cols: list[str], outcome_col: str
) -> DataFrame:
    """Average outcome when a rule fired minus average outcome when it didn't.
    Pass only records old enough that the outcome is known."""
    aggs = []
    for r in rule_cols:
        fired = F.avg(F.when(condition=F.col(r) == 1, value=F.col(outcome_col)))
        not_fired = F.avg(F.when(condition=F.col(r) == 0, value=F.col(outcome_col)))
        aggs.append((fired - not_fired).alias(f"outcome_gap_{r}"))
    wide = df.groupBy(run_col).agg(*aggs)
    return melt(df=wide, run_col=run_col, value_cols=[f"outcome_gap_{r}" for r in rule_cols])


# ---------- rolling 4 runs, thresholds, alerts ----------
# All metrics end up in one table with columns: run_id, metric, value.

def rolling_4_runs(metrics: DataFrame, metric_names: list[str]) -> DataFrame:
    """For rare metrics: average of the last 4 runs, under a new name ending in _4runs."""
    w = Window.partitionBy("metric").orderBy("run_id").rowsBetween(-3, 0)
    return (
        metrics.filter(F.col("metric").isin(metric_names))
        .withColumn("value", F.avg("value").over(w))
        .withColumn("n", F.count("value").over(w))
        .filter(F.col("n") == 4)
        .withColumn("metric", F.concat(F.col("metric"), F.lit("_4runs")))
        .select("run_id", "metric", "value")
    )


def calc_thresholds(df: DataFrame, metric_col: str, value_col: str) -> DataFrame:
    """Yellow and red alert thresholds per metric from the history of past runs.
    yellow/red use average +/- 2 and 3 standard deviations.
    p05/p95 and p01/p99 are the percentile versions for lopsided metrics."""
    return (
        df.groupBy(metric_col)
        .agg(
            F.count(col=value_col).alias("runs"),
            F.avg(col=value_col).alias("avg"),
            F.stddev(col=value_col).alias("sd"),
            F.percentile_approx(col=value_col, percentage=0.01).alias("p01"),
            F.percentile_approx(col=value_col, percentage=0.05).alias("p05"),
            F.percentile_approx(col=value_col, percentage=0.95).alias("p95"),
            F.percentile_approx(col=value_col, percentage=0.99).alias("p99"),
        )
        .withColumn("yellow_low", F.col("avg") - 2 * F.col("sd"))
        .withColumn("yellow_high", F.col("avg") + 2 * F.col("sd"))
        .withColumn("red_low", F.col("avg") - 3 * F.col("sd"))
        .withColumn("red_high", F.col("avg") + 3 * F.col("sd"))
    )


def check_alerts(metrics: DataFrame, thresholds: DataFrame) -> DataFrame:
    """Yellow alert: past the yellow threshold 3 runs in a row.
    Red alert: past the red threshold 2 runs in a row."""
    newest_first = Window.partitionBy("metric").orderBy(F.col("run_id").desc())
    recent = (
        metrics.join(thresholds, on="metric")
        .withColumn("rank", F.row_number().over(newest_first))
        .filter(F.col("rank") <= 3)
        .withColumn(
            "past_yellow",
            ((F.col("value") < F.col("yellow_low")) | (F.col("value") > F.col("yellow_high"))).cast("int"),
        )
        .withColumn(
            "past_red",
            ((F.col("value") < F.col("red_low")) | (F.col("value") > F.col("red_high"))).cast("int"),
        )
    )
    return (
        recent.groupBy("metric")
        .agg(
            F.count(F.lit(1)).alias("runs_checked"),
            F.sum("past_yellow").alias("yellow_runs"),
            F.sum(F.when(condition=F.col("rank") <= 2, value=F.col("past_red")).otherwise(0)).alias("red_runs"),
        )
        .withColumn("yellow_alert", (F.col("runs_checked") == 3) & (F.col("yellow_runs") == 3))
        .withColumn("red_alert", (F.col("runs_checked") >= 2) & (F.col("red_runs") == 2))
    )


# ---------- looking at one run at a time ----------

def record_counts(df: DataFrame, run_col: str) -> dict[int, int]:
    """Number of records in each run, as a dict of run_id -> count."""
    rows = df.groupBy(run_col).count().collect()
    return {r[run_col]: r["count"] for r in rows}


def show_run(
    metrics: DataFrame, thresholds: DataFrame, counts: dict[str, dict[int, int]], run_id: int
) -> None:
    """Print how many records were in one run, then display its metrics with the thresholds.
    counts is a dict like {"scored": scored_counts, "rules": rules_counts}."""
    for name, c in counts.items():
        print(f"run {run_id}: {c.get(run_id, 0)} records in {name}")
    out = (
        metrics.filter(F.col("run_id") == run_id)
        .join(thresholds, on="metric", how="left")
        .withColumn("past_yellow", (F.col("value") < F.col("yellow_low")) | (F.col("value") > F.col("yellow_high")))
        .withColumn("past_red", (F.col("value") < F.col("red_low")) | (F.col("value") > F.col("red_high")))
        .select("metric", "value", "yellow_low", "yellow_high", "red_low", "red_high", "past_yellow", "past_red")
        .orderBy("metric")
    )
    display(out)


# ---------- run it ----------
# Fill in: scored, rules, matured_rules, feature_cols, rule_cols, centers,
# first_baseline_run_id, last_baseline_run_id, last_history_run_id, bad_run_ids

baseline_filter = (F.col("run_id") >= first_baseline_run_id) & (F.col("run_id") <= last_baseline_run_id)

# No saved centers? Uncomment this (scored needs a cluster column from production):
# centers = centers_from_build(build_df=scored.filter(baseline_filter), cluster_col="cluster", feature_cols=feature_cols)

scored = add_center_distances(df=scored, feature_cols=feature_cols, centers=centers)
build = scored.filter(baseline_filter)

pieces = [
    cluster_size_pct(df=scored, run_col="run_id", cluster_col="cluster"),
    psi_by_run(df=scored, run_col="run_id", bin_col="cluster",
               base=make_baseline(df=build, bin_col="cluster"), metric_name="cluster_size_psi"),
    distance_metrics(df=scored, build_df=build, run_col="run_id", cluster_col="cluster", dist_col="dist"),
    border_pct(df=scored, build_df=build, run_col="run_id", dist_col="dist", dist2_col="dist2"),
    feature_drift(df=scored, build_df=build, run_col="run_id", feature_cols=feature_cols, num_bins=10, label="all"),
    firing_rates(df=rules, run_col="run_id", rule_cols=rule_cols),
    coverage_metrics(df=rules, run_col="run_id", rule_cols=rule_cols),
    outcome_gap(df=matured_rules, run_col="run_id", rule_cols=rule_cols, outcome_col="claim_cost"),
]
metrics = reduce(DataFrame.unionByName, pieces)

# rare rules: add the rolling 4 run version
metrics = metrics.unionByName(rolling_4_runs(metrics=metrics, metric_names=["fire_pct_rule_12"]))

# thresholds from the runs after the baseline, with known-broken runs removed
history = (
    metrics.filter(F.col("run_id") > last_baseline_run_id)
    .filter(F.col("run_id") <= last_history_run_id)
    .filter(~F.col("run_id").isin(bad_run_ids))
)
thresholds = calc_thresholds(df=history, metric_col="metric", value_col="value")

# alerts for the latest runs
display(check_alerts(metrics=metrics, thresholds=thresholds))

# look at each run, oldest to newest
counts = {
    "scored": record_counts(df=scored, run_col="run_id"),
    "rules": record_counts(df=rules, run_col="run_id"),
}
for run_id in sorted(counts["scored"]):
    show_run(metrics=metrics, thresholds=thresholds, counts=counts, run_id=run_id)
