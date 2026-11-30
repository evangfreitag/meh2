import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def label_to_binary(train_label, valid_label):
    if pd.api.types.is_bool_dtype(train_label) or pd.api.types.is_numeric_dtype(train_label):
        return train_label.astype(float), valid_label.astype(float)
    train_text = train_label.astype("string").str.strip().str.lower()
    valid_text = valid_label.astype("string").str.strip().str.lower()
    true_values = ["1", "1.0", "true", "t", "y", "yes"]
    false_values = ["0", "0.0", "false", "f", "n", "no"]
    values = train_text.dropna().unique().tolist()
    if all(v in true_values + false_values for v in values):
        return train_text.isin(true_values).astype(float), valid_text.isin(true_values).astype(float)
    positive = train_text.value_counts().idxmin()
    print(f"label: treating '{positive}' as 1 (the rarer value)")
    return (train_text == positive).astype(float), (valid_text == positive).astype(float)


def column_to_float(train_col, valid_col):
    if pd.api.types.is_datetime64_any_dtype(train_col):
        to_seconds = lambda s: (s - pd.Timestamp(0)).dt.total_seconds()
        return to_seconds(train_col), to_seconds(valid_col), False
    if pd.api.types.is_bool_dtype(train_col) or pd.api.types.is_numeric_dtype(train_col):
        return train_col.astype(float), valid_col.astype(float), False
    top = train_col.astype("string").value_counts().index[:254]
    to_codes = lambda s: pd.Series(pd.Categorical(s.astype("string"), categories=top).codes, index=s.index).replace(-1, np.nan)
    return to_codes(train_col), to_codes(valid_col), True


def tree_auc_per_column(train, valid, label_col, max_depth=3, max_iter=100):
    y_train, y_valid = label_to_binary(train_label=train[label_col], valid_label=valid[label_col])
    feature_cols = [c for c in train.columns if c != label_col]
    rows = []
    for i, c in enumerate(feature_cols):
        try:
            x_train, x_valid, is_categorical = column_to_float(train_col=train[c], valid_col=valid[c])
            model = HistGradientBoostingClassifier(
                max_depth=max_depth, max_iter=max_iter, early_stopping=False,
                categorical_features=[0] if is_categorical else None, random_state=0,
            )
            model.fit(X=x_train.to_frame(), y=y_train)
            auc = roc_auc_score(y_true=y_valid, y_score=model.predict_proba(X=x_valid.to_frame())[:, 1])
            rows.append((c, auc, "ok"))
        except Exception as e:
            rows.append((c, None, f"error: {str(e)[:80]}"))
        if (i + 1) % 50 == 0:
            print(f"{i + 1} of {len(feature_cols)} columns done")
    return pd.DataFrame(rows, columns=["column", "tree_auc", "status"]).sort_values(by="tree_auc", ascending=False, na_position="last")


train_pdf = train_df.toPandas()
valid_pdf = valid_df.toPandas()
tree = tree_auc_per_column(train=train_pdf, valid=valid_pdf, label_col="label")

compare = tree.merge(final[["column", "strength", "n_used", "null_rate"]], on="column", how="left")
compare["gap"] = compare["tree_auc"] - compare["strength"]
display(compare.sort_values(by="tree_auc", ascending=False))
