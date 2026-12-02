1. Cluster size distribution

Track the share of rows assigned to each cluster per period (daily, weekly, whatever matches the data's cadence). Compare to the training-time shares using PSI or Jensen-Shannon divergence. A cluster that suddenly grows or shrinks means the population is changing or the boundaries no longer fit it. This is the easiest metric to explain to the business, so it should be the headline chart. Alert when divergence crosses a threshold agreed on with the business, and review the thresholds after the first few months of real data.

2. Distance to assigned centroid

For each row, compute the distance to its assigned centroid. Track the mean and upper quantiles (p90, p99) per cluster, plus the share of rows beyond the training-time p95 or p99 distance. This is the most k-means-specific signal. If the data drifts away from where the centroids sit, distances rise even when cluster sizes look stable. A rising out-of-range share also flags new kinds of records the model never saw.

3. Assignment margin

For each row, compare the distance to its nearest centroid against the second nearest (a ratio or difference works). Rows with a small margin sit near a boundary. Track the share of ambiguous rows against baseline. Because the data reportedly has more structure than k allows, many rows will be borderline from the start, so what matters is change. Rising ambiguity means clusters are blurring. This metric also keeps you from over-reading individual rows flipping clusters, which is expected when k is forced.

4. Feature drift, overall and within cluster

Run PSI or KS tests per input feature against the training distribution, both on the whole dataset and inside each cluster. The within-cluster view matters because the centroids are frozen. A feature can drift inside one cluster without moving the global numbers, and that cluster quietly degrades. Prioritize the features that carry the most weight in the clustering.

5. Silhouette on a sample

Compute silhouette on a random sample each period, or use the cheaper centroid-based simplified version, since the full version scales quadratically. Treat it as a relative metric only. The absolute value is not informative here, but a sustained drop from baseline means separation is getting worse.

6. Scheduled stability check

Periodically refit k-means on a recent window, match the new clusters to the originals (for example with the Hungarian algorithm on centroid distances), and measure how far the centroids moved. Also compute the adjusted Rand index between the production assignments and the refit assignments on the same rows. This answers the question "would we get the same clusters if we built this today?" A low score is the strongest evidence that a refresh is due.

7. Downstream outcomes by cluster

If the clusters feed any decision or report, track the relevant business outcomes per cluster, such as severity, loss ratio, or whatever the consumers care about. If the relationship between cluster and outcome shifts, that matters more than any geometry metric, because it means the clusters stopped meaning what people think they mean.

8. Data quality

Monitor missingness, null rates, out-of-range values, and new or unexpected categories. These are the most common cause of sudden changes in the metrics above, and checking them first saves time when an alert fires.

9. Informational k review (optional)

Once a month or quarter, rerun a sweep over k (silhouette or gap statistic) on recent data and log the result. This won't trigger alerts. It builds a record you can use if the business reopens the question of whether k is appropriate.
