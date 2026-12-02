How to set thresholds from the weekly runs

Every threshold below uses the same recipe, called the normal-week range.

Pull the weekly value of the metric from past runs. 26 weeks is a decent minimum, and a full year is better if the business has seasons.
Drop weeks you know were broken (outages, bad data loads), so they don't stretch the range.
Work out the average, and how much the metric bounces around week to week (the standard deviation).
Warning line: average plus or minus 2 standard deviations. Alert line: average plus or minus 3. If the metric is lopsided or has odd spikes, use percentiles of the history instead: the 95th for warning and the 99th for alert.
Only alert when the metric is past the line two weeks in a row. One bad week just gets logged.
For the first 4 to 8 weeks after turning it on, log only and don't notify anyone. Then check the lines against what actually happened and adjust.

Anything that only fires a few times a week (a rare rule, a tiny cluster) is too noisy to judge weekly, so use a rolling 4 weeks for those.

Part 1: Clustering
1. Cluster size distribution

What it is: Each week, count how many rows land in each cluster and turn it into a percentage of all rows. Compare to the percentages from when the model was built. If a cluster used to hold 20% of rows and now holds 35%, the population changed or the clusters no longer fit.
Threshold: Two checks. First, one overall score (PSI) comparing this week's cluster percentages to the build-time ones, with a normal-week range from your history. As a sanity check, the common rule of thumb is that PSI under 0.1 is fine, 0.1 to 0.25 is worth watching, and over 0.25 is a real change. Second, a normal-week range on each cluster's own weekly percentage, since small clusters bounce around more and need wider bands.

2. Distance to assigned centroid

What it is: Every row sits some distance from the center of its cluster. Track the average distance per cluster, and the percent of rows that are farther out than 99% of rows were at build time. By construction that percent should be about 1%, so anything well above it means new data doesn't look like what the model was built on.
Threshold: Normal-week range on the average distance per cluster. For the percent of far-out rows, use the normal-week range too, and treat anything near double the expected 1% as an alert regardless.

3. Assignment margin

What it is: For each row, compare the distance to its closest cluster with the distance to its second-closest. If they're nearly equal, the row sits on a border and the assignment is basically a coin flip. Track the percent of border rows each week.
Threshold: Define "border" using the build data, for example the 10% of rows with the smallest gap at build time, so the expected rate starts at 10%. Then use the normal-week range on the weekly percent. Since the clusters are forced, expect plenty of border rows from the start. The thing to catch is that percent creeping up.

4. Feature drift, overall and within cluster

What it is: For each input column, check whether this week's values look different from the build-time values, using PSI. Do it for all rows together and again inside each cluster, because the cluster centers are fixed and one cluster can go bad while the overall numbers look fine.
Threshold: Normal-week range per column, with the 0.1 and 0.25 PSI rules of thumb as a fallback when you don't have much history. Put the strictest limits on the columns that matter most to the clustering. Several columns drifting in the same week is more serious than a single column.

5. Scheduled stability check (monthly)

What it is: Every so often, rebuild the clusters from recent data, line them up with the originals, and see how far the centers moved and how many rows would get a different cluster (the adjusted Rand index, or ARI, scores that). A low score means a refresh is due.
Threshold: Run it monthly on the last 4 to 8 weeks of data. To find the natural score, rebuild the model several times on random resamples of your training data and compare those to each other, which shows how much the clusters wobble even when nothing changed. Alert when the current ARI falls below the low end of that range. The same trick works for how far the centers move.

6. Downstream outcomes by cluster (only if outcome data is available weekly)

What it is: If the clusters feed a decision or report, track the business number for each one (average claim cost, loss ratio, whatever matters). If a cluster's numbers start acting differently, it has stopped meaning what people think it means.
Threshold: Normal-week range per cluster on the business number. If outcomes take time to develop (claims often do), only use weeks where the numbers have matured, and accept that this alert will lag.

7. Data quality on the model's inputs

What it is: Data engineering already watches the raw tables (schema changes, freshness, general null rates), so this only covers what they can't see: the final columns the model actually reads, after any cleaning or feature building on your side. Check for missing values, impossible values, and categories the model has never seen.
Threshold: Impossible values and brand-new categories are hard rules: any occurrence gets flagged. For the percent of missing values per column, use the normal-week range. Also have a simple check that fails loudly if the input table is empty or stale, since an upstream alert may not reach you.

Part 2: Rules-based algorithm
1. Per-rule firing rates

What it is: For each rule, count how many records it fires on each week, and what percent of all records that is. A rule that suddenly stops firing or fires way more often is almost always an upstream problem: a column renamed, text formatted differently, a new code.
Threshold: Normal-week range per rule, using the weekly percent. Rules that only fire a few times a week should use a rolling 4 weeks, or the weekly count with a wide range. Add a separate "gone quiet" check: if a rule that usually fires a bunch every week hits zero for two weeks, alert.

2. Input health for the fields the rules read

What it is: Check the columns the rules depend on: how many are missing, whether the values still look like they used to, and whether anything new shows up. For text-matching rules, that includes changes in wording or formatting. Like the clustering inputs, skip what data engineering already covers and focus on the fields as the rules see them.
Threshold: Hard rules for structural problems: a missing column, a wrong data type, or a value outside the allowed list is an immediate alert. For missing percent and value distributions, use the normal-week range.

3. Coverage and overlap

What it is: What percent of records match no rule, exactly one rule, or several. Also which rules fire together or give conflicting answers. This finds dead rules (never fire), redundant rules (always fire alongside another), and gaps where records fall to the default.
Threshold: Normal-week range on the percent that match nothing and the percent that match several. If the business has a requirement like "no more than X% of records can end up on the default route," that becomes a hard ceiling on top.

4. Outcome quality per rule (only if labels or a review sample exist)

What it is: Of the records a rule flagged, what percent turned out to be right (precision). This needs labels or a human review sample. When labels are thin, review a random sample of records the rule fired on, plus a sample it didn't, which also shows what it misses.
Threshold: This one is a business decision, not a statistics one. Ask the business what a wrong flag costs compared with a miss, and work out the lowest precision at which the rule is still worth keeping. Because review samples are small, calculate a range around the measured precision (a Wilson interval) and only alert when even the optimistic end of that range is below the minimum. Use your weekly history to see each rule's usual precision and flag meaningful drops.

5. Decision-level metrics

What it is: Look at the final outputs: what percent of records go to each route, flag, or score bucket. If overrides or rework are recorded, track how often people override or redo the decision too, since that's often the first sign a rule is going stale. If nobody records overrides, skip that part.
Threshold: Normal-week range on each output percent. For override and rework rates, alert when they stay above the normal range for two to three weeks in a row.
