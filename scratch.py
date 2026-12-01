def compare_banded(groups, X_train, X_valid, y_train, y_valid, is_cat, band_size=15):
    ordered = []
    for cols in groups.values():
        ordered += [c for c in cols if c in X_train.columns and c not in ordered]

    sets = []
    boundary = 0
    for name, cols in groups.items():
        boundary += len([c for c in cols if c in X_train.columns])
        sets.append(("cumulative", f"through end of {name}", ordered[:boundary]))
    for end in range(band_size, len(ordered), band_size):
        sets.append(("cumulative", f"first {end}", ordered[:end]))
    sets.append(("cumulative", f"all {len(ordered)}", ordered))

    for name, cols in groups.items():
        cols = [c for c in cols if c in X_train.columns]
        for start in range(0, len(cols), band_size):
            sets.append(("band alone", f"{name} {start + 1} to {min(start + band_size, len(cols))}", cols[start:start + band_size]))

    rows = []
    for kind, name, cols in sets:
        if not cols:
            continue
        model, auc = fit_and_score(columns=cols, X_train=X_train, X_valid=X_valid, y_train=y_train, y_valid=y_valid, is_cat=is_cat)
        rows.append((kind, name, len(cols), auc))
        print(f"{kind}: {name} ({len(cols)} columns) AUC {auc:.3f}")
    return pd.DataFrame(rows, columns=["kind", "set", "n_features", "valid_auc"]).drop_duplicates(subset=["kind", "n_features", "valid_auc"])


banded = compare_banded(
    groups={"strong": strong_cols, "weak": weak_cols, "flat": flat_cols},
    X_train=X_train, X_valid=X_valid, y_train=y_train, y_valid=y_valid, is_cat=is_cat,
    band_size=15,
)
display(banded)
