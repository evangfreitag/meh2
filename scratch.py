Part 1: Clustering
1. Cluster size distribution

What it is: Each week, count how many rows land in each cluster and turn it into a percentage of all rows. Compare to the percentages from when the model was built. If a cluster used to hold 20% of rows and now holds 35%, the population changed or the clusters no longer fit.
Threshold: Two checks. First, one overall score (PSI) comparing this week's cluster percentages to the build-time ones, with the normal-week range from your history. As a sanity check, the common rule of thumb is that PSI under 0.1 is fine, 0.1 to 0.25 is worth watching, and over 0.25 is a real change. Second, a normal-week range on each cluster's own weekly percentage, because small clusters bounce around more and need wider bands.

2. Distance to assigned centroid

What it is: Every row sits some distance from the center of its cluster. Track the average distance per cluster, and the percent of rows that are farther out than 99% of rows were at build time. By construction that percent should be about 1%, so anything well above means new data doesn't look like what the model was built on.
Threshold: Normal-week range on the average distance per cluster. For the percent of far-out rows, use the normal-week range too, and treat anything near double the expected 1% as an alert regardless.

3. Assignment margin

What it is: For each row, compare the distance to its closest cluster with the distance to its second-closest. If they're nearly equal, the row sits on a border and the assignment is basically a coin flip. Track the percent of border rows each week.
Threshold: Define "border" using the build data, for example the 10% of rows with the smallest gap at build time, so the expected rate starts at 10%. Then use the normal-week range on the weekly percent. Given the clusters are already forced, expect a lot of border rows from the start. The thing to catch is that percent creeping up.

4. Feature drift, overall and within cluster

What it is: For each input column, check whether this week's values look different from the build-time values, using PSI. Do it for all rows together and again inside each cluster, because the cluster centers are fixed and one cluster can go bad while the overall numbers look fine.
Threshold: Normal-week range per column, with the 0.1 and 0.25 PSI rules of thumb as a fallback when you don't have much history. Put the strictest limits on the columns that matter most to the clustering. An alert where several columns drift in the same week is more serious than a single column drifting.

5. Silhouette on a sample

What it is: Silhouette is a score for how well each row fits its own cluster compared with the neighboring ones. Run it on a random sample each week, since the full version is slow.
Threshold: The score itself won't mean much because k was forced, so only look at changes. Use the normal-week range of past weekly scores and alert on a drop below the low end for two weeks. To know how much of the wiggle is just sampling noise, rerun it a few times on the same week with different random samples and see how much the score moves.

6. Scheduled stability check

What it is: Every so often, rebuild the clusters from recent data, line them up with the originals, and see how far the centers moved and how many rows would get a different cluster (the adjusted Rand index, or ARI, scores that). A low score means a refresh is due.
Threshold: Run it monthly on the last 4 to 8 weeks of data. To find the natural score, rebuild the model several times on random resamples of your training data and compare those to each other, which shows how much the clusters wobble even with no change in the world. Alert when the current ARI falls below the low end of that range. The same trick works for how far the centers move.

7. Downstream outcomes by cluster

What it is: If the clusters feed a decision or report, track the business number for each one (average claim cost, loss ratio, whatever matters). If a cluster's numbers start acting differently, it has stopped meaning what people think it means.
Threshold: Normal-week range per cluster on the business number. If outcomes take time to develop (claims often do), only use weeks where the numbers have matured, and accept that this alert will lag.

8. Data quality

What it is: Missing values, impossible values, and categories that didn't exist before. This is the most common reason the other numbers suddenly jump, so check it first when something fires.
Threshold: Impossible values and unexpected new categories are hard rules: any occurrence gets flagged, no statistics needed. For the percent of missing values per column, use the normal-week range.

9. Is this still the right number of clusters? (optional)

What it is: Once a month or quarter, test a range of cluster counts on recent data and record which looks best.
Threshold: None. It's an informational record, so you have something to point to if the business ever reopens the question.

Part 2: Rules-based algorithm
1. Per-rule firing rates

What it is: For each rule, count how many records it fires on each week, and what percent of all records that is. A rule that suddenly stops firing or fires way more often is almost always an upstream problem: a column renamed, text formatted differently, a new code.
Threshold: Normal-week range per rule, using the weekly percent. Rules that only fire a few times a week are too noisy for that, so use a rolling 4 weeks, or the weekly count with a wide range. Add a separate "gone quiet" check: if a rule that usually fires a bunch every week hits zero for two weeks, alert.

2. Input health for the fields the rules read

What it is: Check the columns the rules depend on: how many are missing, whether the values still look like they used to, and whether anything new shows up. For text-matching rules, that includes changes in wording or formatting.
Threshold: Hard rules for structural problems: a missing column, a wrong data type, or a value outside the allowed list is an immediate alert. For missing percent and value distributions, use the normal-week range.

3. Coverage and overlap

What it is: What percent of records match no rule, exactly one rule, or several. Also which rules fire together or give conflicting answers. This finds dead rules (never fire), redundant rules (always fire alongside another), and gaps where records fall to the default.
Threshold: Normal-week range on the percent that match nothing and the percent that match several. If the business has a requirement like "no more than X% of records can end up on the default route," that becomes a hard ceiling on top.

4. Outcome quality per rule

What it is: Of the records a rule flagged, what percent turned out to be right (precision). This needs labels or a human review sample. When labels are thin, review a random sample of records the rule fired on, plus a sample it didn't, which also tells you what it misses.
Threshold: This one is a business decision, not a statistics one. Ask the business what a wrong flag costs compared with a miss, and work out the lowest precision at which the rule is still worth keeping. Because review samples are small, calculate a range around the measured precision (a Wilson interval) and only alert when even the optimistic end of that range is below the minimum. Use your weekly history to see each rule's usual precision and flag meaningful drops.

5. Decision-level metrics

What it is: Look at the final outputs: what percent of records go to each route, flag, or score bucket, plus how often people override or redo the decision. If people keep overriding a rule, that's a warning sign even without labels.
Threshold: Normal-week range on each output percent. For override and rework rates, alert when it stays above the normal range for two to three weeks in a row, since people usually notice problems before the metrics do.

6. Change governance

What it is: Keep a version of the rule set and a change log. When a rule is edited, its firing rate legitimately changes, so you need to know the date to tell a rule edit from real drift. Before shipping a change, test it on historical data or run it side by side with the live version.
Threshold: No statistical limit here, it's process. When a rule changes, start its normal-week range over and treat alerts on that rule as warnings only for the first 4 weeks. Mark the change date on every chart.

7. Periodic rule review

What it is: On a regular schedule, go through each rule and decide whether it still earns its place. Without this, rule sets only grow.
Threshold: Review quarterly. Flag a rule for retirement or rewrite if its precision is below the business minimum, if it hasn't fired for 8 to 12 weeks, or if it always fires alongside another rule and adds nothing.
