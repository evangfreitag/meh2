## Inputs

**`scored`** (Spark DataFrame): one row per record scored by the clustering model.
- `run_id`: integer
- the feature columns, one numeric column each (the names in `feature_cols`)
- `cluster`: integer, 0, 1, 2, and so on. This is only needed if you use `centers_from_build`. Otherwise the code creates it.

**`rules`** (Spark DataFrame): one row per record from the rules-based algorithm.
- `run_id`: integer
- one column per rule (the names in `rule_cols`), with 1 if the rule fired and 0 if it didn't

**`matured_rules`** (Spark DataFrame): the same as `rules`, with one extra column and fewer rows.
- all the columns from `rules`
- `claim_cost`: a number, the outcome being compared. If the column has a different name, change it in the `outcome_gap` call.
- only records old enough that the outcome has settled

**`feature_cols`** (list of strings): the names of the numeric columns in `scored` that the clustering uses, like `["col_a", "col_b", "col_c"]`. They have to be in the same order the model was trained on.

**`rule_cols`** (list of strings): the names of the 0/1 rule columns, like `["rule_1", "rule_2", "rule_3"]`. The same names have to exist in `rules` and `matured_rules`.

**`centers`** (list of lists of numbers): one inner list for each cluster, in cluster order (cluster 0 first). Each inner list has one number per feature, in the same order as `feature_cols`. For 3 clusters and 2 features, it looks like `[[0.1, 5.2], [3.4, 1.0], [8.8, 2.5]]`. If the features were scaled before clustering, these are the scaled values, so the same scaling has to be applied to the columns first.

**`first_baseline_run_id`** (integer): the oldest run ID in the baseline period.

**`last_baseline_run_id`** (integer): the newest run ID in the baseline period.

**`last_history_run_id`** (integer): the newest run ID used when calculating thresholds. It has to be larger than `last_baseline_run_id`.

**`bad_run_ids`** (list of integers): run IDs to leave out of the threshold history because they were broken, like `[412, 415]`. Use `[]` if there aren't any.

## One thing to adjust in the code

The `rolling_4_runs` call has `"fire_pct_rule_12"` in it. That's the metric name for a rare rule (`fire_pct_` plus the rule's column name). Change it to the real rare rules, as a list, or use `[]` if there aren't any.
