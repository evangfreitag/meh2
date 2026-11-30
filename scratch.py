import numpy as np
import pandas as pd


def combine_auc_tables(rank, tree, strong_cutoff=0.54):
    combined = rank[["column", "kind", "n_used", "null_rate", "strength"]].merge(
        tree[["column", "tree_auc"]], on="column", how="outer"
    )
    combined = combined.rename(columns={"strength": "rank_strength"})
    combined["best"] = combined[["rank_strength", "tree_auc"]].max(axis=1)
    combined["best_from"] = np.where(combined["tree_auc"] > combined["rank_strength"].fillna(0), "tree", "rank")

    best = combined["best"].round(6)
    combined["group"] = np.select(
        condlist=[best >= strong_cutoff, best > 0.5],
        choicelist=["strong", "weak"],
        default="flat",
    )
    combined = combined.sort_values(by="best", ascending=False, na_position="last")
    print(combined["group"].value_counts().to_string())
    return combined


combined = combine_auc_tables(rank=final, tree=tree)

strong = combined[combined["group"] == "strong"]    # best >= 0.54
weak = combined[combined["group"] == "weak"]        # 0.5 < best < 0.54
flat = combined[combined["group"] == "flat"]        # best is 0.5 (or no score at all)

display(strong)
