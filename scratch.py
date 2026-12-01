import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def prepare_model_frames(train, valid, label_col):
    y_train, y_valid = label_to_binary(train_label=train[label_col], valid_label=valid[label_col])
    train_cols, valid_cols, is_cat = {}, {}, {}
    for c in train.columns:
        if c == label_col:
            continue
        try:
            train_cols[c], valid_cols[c], is_cat[c] = column_to_float(train_col=train[c], valid_col=valid[c])
        except Exception:
            pass
    return pd.DataFrame(train_cols), pd.DataFrame(valid_cols), is_cat, y_train, y_valid


def validation_auc(columns, X_train, X_valid, y_train, y_valid, is_cat):
    mask = [is_cat[c] for c in columns]
    model = HistGradientBoostingClassifier(
        max_iter=200, early_stopping=False, random_state=0,
        categorical_features=mask if any(mask) else None,
    )
    model.fit(X=X_train[columns], y=y_train)
    return roc_auc_score(y_true=y_valid, y_score=model.predict_proba(X=X_valid[columns])[:, 1])


def feature_set_curve(combined, X_train, X_valid, y_train, y_valid, is_cat, ks=(5, 10, 15, 25, 50, 100), band_size=15):
    ranked_table = combined.sort_values(by="best", ascending=False)
    ranked = [c for c in ranked_table["column"] if c in X_train.columns]
    in_model = set(ranked)
    group_cols = lambda groups: [c for c in ranked if c in set(combined.loc[combined["group"].isin(groups), "column"]) & in_model]

    sets = []
    for k in ks:
        if k < len(ranked):
            sets.append(("cumulative top-k", f"top {k}", ranked[:k]))
    sets.append(("cumulative top-k", f"all {len(ranked)}", ranked))
    sets.append(("group", "strong only", group_cols(["strong"])))
    sets.append(("group", "strong + weak", group_cols(["strong", "weak"])))
    for start in range(0, len(ranked), band_size):
        sets.append(("band alone", f"rank {start + 1} to {min(start + band_size, len(ranked))}", ranked[start:start + band_size]))

    rows = []
    for kind, name, cols in sets:
        if not cols:
            continue
        auc = validation_auc(columns=cols, X_train=X_train, X_valid=X_valid, y_train=y_train, y_valid=y_valid, is_cat=is_cat)
        rows.append((kind, name, len(cols), auc))
        print(f"{kind}: {name} ({len(cols)} columns) AUC {auc:.3f}")
    return pd.DataFrame(rows, columns=["kind", "set", "n_features", "valid_auc"])


X_train, X_valid, is_cat, y_train, y_valid = prepare_model_frames(train=train_pdf, valid=valid_pdf, label_col="label")
curve = feature_set_curve(combined=combined, X_train=X_train, X_valid=X_valid, y_train=y_train, y_valid=y_valid, is_cat=is_cat)
display(curve)
