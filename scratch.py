Monitoring plan: clustering model and rules-based algorithm

Everything runs weekly unless noted. "Build-time" means the numbers from when the model was built.

How we'll set the thresholds

We have weekly runs to look at, so we can set the thresholds from our own history and skip guessing. The same method works for every metric below. I'm calling it the normal-week range.

Pull the weekly values of the metric from past runs. 26 weeks is about the minimum. A full year is better if the business has seasons.
Take out any weeks we know were broken, like outages or bad data loads, so they don't stretch the range.
Calculate the average and the standard deviation, which tells us how much the metric normally bounces around from week to week.
Set a warning line at the average plus or minus 2 standard deviations, and an alert line at plus or minus 3. If a metric is lopsided or has odd spikes, use percentiles of the history instead: the 95th for the warning and the 99th for the alert.
Only send an alert when the metric is past the line two weeks in a row. A single bad week gets logged and nothing else.
For the first 4 to 8 weeks after launch, log everything and notify nobody. Then compare the lines to what actually happened and adjust.

Anything that only happens a few times a week, like a rare rule or a tiny cluster, is too noisy to judge week by week. For those, use a rolling 4 weeks.

Part 1: Clustering
1. Cluster size distribution

Each week we count how many rows land in each cluster and turn that into a percent of all rows. Then we compare it to the percentages from build time. If a cluster used to hold 20% of the rows and now holds 35%, either the population changed or the clusters don't fit anymore.

For thresholds, we use two checks. One is a single score (PSI) that compares this week's cluster percentages to the build-time ones, judged against the normal-week range. As a rough guide, PSI under 0.1 is fine, 0.1 to 0.25 deserves a look, and over 0.25 is a real change. The other is a normal-week range on each cluster's own weekly percent. Small clusters bounce around more, so they need wider limits.

2. Distance to assigned centroid

Each row sits some distance from the center of its cluster. We track the average distance for each cluster, and the percent of rows that are farther out than 99% of rows were at build time. That percent should be about 1% when nothing has changed, so a number well above 1% means the new data doesn't look like what the model was built on.

For thresholds, use the normal-week range on the average distance per cluster and on the percent of far-out rows. Anything near double the expected 1% should be an alert no matter what the history says.

3. Assignment margin

For each row, we compare its distance to the closest cluster against its distance to the second-closest. When the two are nearly equal, the row sits on a border and the assignment is close to a coin flip. We track the percent of border rows each week.

To define "border," take the build-time data and call the 10% of rows with the smallest gap border rows. That makes the expected rate 10% to start. Then use the normal-week range on the weekly percent. Since the number of clusters was forced, there will be plenty of border rows from day one. What we care about is that percent going up over time.

4. Feature drift, overall and within cluster

For each input column, we check whether this week's values look different from the build-time values, using PSI. We do it on all rows together, and again inside each cluster. The within-cluster check matters because the cluster centers are fixed, so one cluster can go bad while the overall numbers still look fine.

The threshold is a normal-week range for each column, with the 0.1 and 0.25 PSI guide as a fallback if we don't have much history. The columns that matter most to the clustering should get the tightest limits. Several columns drifting in the same week is more serious than one column drifting.

5. Scheduled stability check (monthly)

Once a month, we rebuild the clusters from the last 4 to 8 weeks of data, match them up with the current ones, and see how far the centers moved and how many rows would end up in a different cluster. The adjusted Rand index (ARI) is the standard score for that second part. A low score means it's time to refresh the model.

To set the threshold, rebuild the model several times on random resamples of the training data and compare those rebuilds to each other. That shows how much the clusters wiggle even when nothing has changed. We alert when the current ARI drops below the low end of that range. The same approach works for how far the centers move.

6. Downstream outcomes by cluster (only if outcome data is available weekly)

If the clusters feed a decision or a report, we track the business number for each cluster, like average claim cost or loss ratio. If a cluster starts behaving differently from how it used to, it no longer means what people think it means.

The threshold is a normal-week range on the business number for each cluster. If outcomes take a while to develop, which is common with claims, only use weeks where the numbers have matured. That also means this alert will come late.

7. Data quality on the model's inputs

Data engineering already watches the raw tables, including schema changes, freshness, and general null rates. This check only covers what they can't see, which is the final columns the model reads after any cleaning or feature building on our side. We look for missing values, impossible values, and categories the model has never seen before.

Impossible values and brand new categories are hard rules, so any one of them gets flagged. For the percent of missing values in each column, use the normal-week range. We also want a simple check that fails loudly if the input table is empty or stale, since an alert from the data engineering team may not reach us.

Part 2: Rules-based algorithm
1. Per-rule firing rates

For each rule, we count how many records it fires on each week and what percent of all records that is. When a rule suddenly stops firing, or starts firing a lot more, it's almost always an upstream problem like a renamed column, text formatted differently, or a new code.

The threshold is the normal-week range on each rule's weekly percent. Rules that only fire a few times a week should use a rolling 4 weeks, or the weekly count with a wide range. We also add a "gone quiet" check, so that if a rule that normally fires plenty hits zero for two weeks in a row, it alerts.

2. Input health for the fields the rules read

We check the columns the rules depend on: how many values are missing, whether the values still look like they used to, and whether anything new shows up. For rules that match text, that includes changes in wording or formatting. As with the clustering inputs, we skip what data engineering already covers and look at the fields the way the rules see them.

Structural problems are hard rules. A missing column, a wrong data type, or a value outside the allowed list triggers an alert right away. For missing percent and the spread of values, use the normal-week range.

3. Coverage and overlap

Here we look at what percent of records match no rule, exactly one rule, or more than one. We also look at which rules fire together and which give conflicting answers. This turns up dead rules that never fire, redundant rules that always fire alongside another one, and gaps where records fall through to the default.

The threshold is the normal-week range on the percent that match nothing and the percent that match several. If the business has a requirement, like "no more than X% of records can end up on the default route," that becomes a hard ceiling on top of it.

4. Outcome quality per rule (only if labels or a review sample exist)

For the records a rule flagged, what percent turned out to be right? That's the rule's precision. It needs labels or a human review sample. If labels are thin, review a random sample of records the rule fired on, plus a sample it didn't fire on, which also shows what the rules are missing.

The business has to decide the threshold here. Ask them what a wrong flag costs compared to a miss, and work out the lowest precision where the rule is still worth keeping. Review samples are small, so calculate a range around the measured precision (a Wilson interval works) and only alert when even the high end of that range is below the minimum. Our weekly history will show each rule's usual precision, so we can also flag big drops.

5. Decision-level metrics

We look at the final outputs, meaning what percent of records go to each route, flag, or score bucket. If overrides or rework get recorded, we also track how often people override or redo the decision. That's often the first sign a rule has gone stale. If nobody records overrides, skip that part.

The threshold is a normal-week range on each output percent. For override and rework rates, alert when they stay above the normal range for two to three weeks in a row.
