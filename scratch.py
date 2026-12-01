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


def prepare_model_frames(train, valid, label_col, keep):
    y_train, y_valid = label_to_binary(train_label=train[label_col], valid_label=valid[label_col])
    train_cols, valid_cols, is_cat = {}, {}, {}
    for c in keep:
        if c in train.columns:
            train_cols[c], valid_cols[c], is_cat[c] = column_to_float(train_col=train[c], valid_col=valid[c])
    return pd.DataFrame(train_cols), pd.DataFrame(valid_cols), is_cat, y_train, y_valid


def fit_and_score(columns, X_train, X_valid, y_train, y_valid, is_cat):
    mask = [is_cat[c] for c in columns]
    model = HistGradientBoostingClassifier(
        max_iter=200, early_stopping=False, random_state=0,
        categorical_features=mask if any(mask) else None,
    )
    model.fit(X=X_train[columns], y=y_train)
    auc = roc_auc_score(y_true=y_valid, y_score=model.predict_proba(X=X_valid[columns])[:, 1])
    return model, auc


def compare_named_sets(sets, X_train, X_valid, y_train, y_valid, is_cat):
    rows, models = [], {}
    for name, cols in sets.items():
        cols = [c for c in cols if c in X_train.columns]
        if not cols:
            continue
        model, auc = fit_and_score(columns=cols, X_train=X_train, X_valid=X_valid, y_train=y_train, y_valid=y_valid, is_cat=is_cat)
        models[name] = model
        rows.append((name, len(cols), auc))
        print(f"{name} ({len(cols)} columns) AUC {auc:.3f}")
    return pd.DataFrame(rows, columns=["set", "n_features", "valid_auc"]), models


# ---- run it: strong_cols, weak_cols, flat_cols are your three lists of names ----
all_cols = strong_cols + weak_cols + flat_cols
X_train, X_valid, is_cat, y_train, y_valid = prepare_model_frames(train=train_pdf, valid=valid_pdf, label_col="label", keep=all_cols)

curve, models = compare_named_sets(
    sets={
        "strong": strong_cols,
        "weak": weak_cols,
        "flat": flat_cols,
        "strong + weak": strong_cols + weak_cols,
        "strong + weak + flat": strong_cols + weak_cols + flat_cols,
    },
    X_train=X_train, X_valid=X_valid, y_train=y_train, y_valid=y_valid, is_cat=is_cat,
)
display(curve)
