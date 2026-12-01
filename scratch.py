Variable Ranking

column: the variable name.
kind: numeric (numbers, booleans, dates), categorical (text), or skipped (a type that couldn't be scored, like a list).
n_used: how many rows had a value for that column and went into its rank score.
null_rate: the share of rows where the column is empty. Blank text counts as empty.
rank_strength: the single-column AUC. 0.5 means no signal and 1.0 means perfect separation. Numeric columns are flipped if needed so a strongly inverse column also scores above 0.5. Text columns are scored by out-of-sample category averages, so IDs can't cheat.
tree_auc: the validation AUC of a small boosted tree fit on that one column. It catches nonlinear patterns and "the field being empty is the signal," which rank_strength misses.
best: the higher of rank_strength and tree_auc.
best_from: which of the two produced best (rank or tree).
group: strong means best is 0.54 or higher, weak means between 0.5 and 0.54, and flat means 0.5 or no score.

Empty or Constant

dtype: the column's data type.
n_rows, n_null, n_distinct: total rows, empty rows, and distinct non-empty values.
reason: all null, constant (one value everywhere), or constant plus nulls (one value where filled in, empty elsewhere).

Feature Sets and Cumulative Curve

set: which variables the model was allowed to see (strong, weak, flat, or a combination). For the curve, it's the first N variables in order.
n_features: how many variables were in that set.
valid_auc: the AUC of a boosted model fit on only those variables and scored on your validation set.
