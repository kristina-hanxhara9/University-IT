# Evaluating the rule classifier 
# Reports macro F1, coverage by tier, per-class metrics, confusion matrix.

import os
import sys
from collections import Counter

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from load_data import N_SPLITS, OUTPUT_DIR, RANDOM_STATE, channels, load_dataset
from logging_setup import get_logger
from rules import RuleClassifier, build_sic_prob_table

log = get_logger(__file__)

FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")


def plot_confusion_matrix(cm, labels, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        cbar=False, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Rule classifier - Confusion matrix (5-fold CV)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    df = load_dataset()
    y = df["channel"].to_numpy()
    chans = channels()

    log.info(f"Dataset: {len(df)} rows, {len(chans)} channels ({', '.join(chans)})")
    log.info(f"CV: {N_SPLITS}-fold stratified, random_state={RANDOM_STATE}")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    fold_f1s = []
    # Coverage counter - 3 tiers + uncertain
    coverage = Counter({"sic+keyword": 0, "sic": 0, "keyword": 0, "uncertain": 0})
    all_y_true = []
    all_y_pred = []

    fold_idx = 0
    for train_idx, test_idx in skf.split(df, y):
        fold_idx += 1

        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        y_test = y[test_idx]

        # Build SIC table from training data only (no leakage)
        table = build_sic_prob_table(train_df)
        rules = RuleClassifier(table)

        # Run the rules on the test fold
        preds, confident, source = rules.predict_with_uncertain(test_df)

        # When the rules uncertain, fall back to the majority class
        # (Temporary - in the full pipeline, the ML model handles these)
        majority_class = Counter(y[train_idx]).most_common(1)[0][0]
        final = preds.copy()
        final[~confident] = majority_class

        # Count which tier fired for each company
        for src in source:
            coverage[src] += 1

        fold_f1 = f1_score(y_test, final, labels=chans, average="macro",
                           zero_division=0)
        fold_f1s.append(fold_f1)

        all_y_true.extend(y_test)
        all_y_pred.extend(final)

        log.info(f"Fold {fold_idx}: macro_f1 = {fold_f1:.3f}")

    # Summary
    log.info("=" * 60)
    log.info("RULE CLASSIFIER - Stage 1 results")
    log.info("=" * 60)

    mean_f1 = np.mean(fold_f1s)
    std_f1 = np.std(fold_f1s)
    log.info(f"Macro F1 (5-fold CV): {mean_f1:.3f} +/- {std_f1:.3f}")

    total = sum(coverage.values())
    log.info("Coverage by tier:")
    for src in ["sic+keyword", "sic", "keyword", "uncertain"]:
        pct = coverage[src] / total * 100
        log.info(f"  {src:<12} {coverage[src]:>3}/{total} ({pct:.1f}%)")

    # Per-class precision/recall/F1
    report = classification_report(all_y_true, all_y_pred,
                                   labels=chans, zero_division=0)
    log.info(f"Per-class report:\n{report}")

    # Confusion matrix - text + heatmap
    cm = confusion_matrix(all_y_true, all_y_pred, labels=chans)
    log.info("Confusion matrix (rows=actual, cols=predicted):")
    header = "  ".join(c[:6] for c in chans)
    log.info(f"            {header}")
    for ch, row in zip(chans, cm):
        log.info(f"  {ch[:6]:<6}    {row}")

    cm_path = os.path.join(FIGURES_DIR, "confusion_matrix_rules.png")
    plot_confusion_matrix(cm, chans, cm_path)
    log.info(f"Saved {cm_path}")

    log.info("Done.")


if __name__ == "__main__":
    main()