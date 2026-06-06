# EDA - work out what's predictive of each channel.
# Outputs:
#   output/sic_conditional.csv     -> P(channel | SIC), used by the rule classifier
#   output/keyword_candidates.csv  -> top words per channel, I pick keywords from this
#   output/figures/*.png           -> heatmap + bar charts for the dissertation

import os
import re
import sys
from collections import defaultdict

# Add src/ to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from load_data import OUTPUT_DIR, channels, load_dataset, sic_list
from logging_setup import get_logger

log = get_logger(__file__)

FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

# Words to ignore - they appear in every channel
STOPWORDS = {
    "the", "and", "of", "ltd", "limited", "co", "company", "uk", "great",
    "british", "england", "london", "services", "service", "group", "holdings",
    "plc", "llp", "international", "inc", "corp",
}


def build_sic_probability_table(df):
    # For each SIC code, count occurrences per channel, then normalise
    counts = defaultdict(lambda: defaultdict(int))
    for _, row in df.iterrows():
        ch = row["channel"]
        for sic in sic_list(row["sic_codes"]):
            counts[sic][ch] += 1

    chans = channels()
    rows = []
    for sic, ch_counts in counts.items():
        total = sum(ch_counts.values())
        probs = {ch: ch_counts.get(ch, 0) / total for ch in chans}
        dominant = max(probs, key=probs.get)
        row = {"sic": sic, "n_companies": total}
        for ch in chans:
            row[f"p_{ch}"] = probs[ch]
        row["dominant"] = dominant
        row["max_p"] = probs[dominant]
        rows.append(row)

    return pd.DataFrame(rows).sort_values("n_companies", ascending=False)


def tokenize(name):
    # Lowercase, letters only, drop short/stopword tokens
    words = re.findall(r"[a-zA-Z]+", name.lower())
    return [w for w in words if len(w) >= 3 and w not in STOPWORDS]


def build_keyword_candidates(df, min_freq=3):
    # Same idea as the SIC table but for words in company names
    counts = defaultdict(lambda: defaultdict(int))
    for _, row in df.iterrows():
        ch = row["channel"]
        for w in tokenize(row["company_name"]):
            counts[w][ch] += 1

    chans = channels()
    rows = []
    for word, ch_counts in counts.items():
        total = sum(ch_counts.values())
        if total < min_freq:
            continue
        probs = {ch: ch_counts.get(ch, 0) / total for ch in chans}
        dominant = max(probs, key=probs.get)
        row = {"word": word, "total_count": total}
        for ch in chans:
            row[f"n_{ch}"] = ch_counts.get(ch, 0)
        for ch in chans:
            row[f"p_{ch}"] = probs[ch]
        row["dominant_channel"] = dominant
        row["discrimination_score"] = probs[dominant]
        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        ["dominant_channel", "discrimination_score", "total_count"],
        ascending=[True, False, False],
    )


def plot_channel_distribution(df, out_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df["channel"].value_counts()
    counts.plot(kind="bar", ax=ax, color=["#2196F3", "#FF9800", "#4CAF50"])
    ax.set_title("Channel distribution (300 labelled companies)")
    ax.set_ylabel("Number of companies")
    ax.set_xlabel("")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_sic_heatmap(sic_table, out_path, top_n=20):
    # Heatmap of top-N SIC codes - shows P(channel | SIC) as colour intensity
    top = sic_table.head(top_n)
    chans = channels()
    matrix = top[[f"p_{c}" for c in chans]].values

    fig, ax = plt.subplots(figsize=(7, 9))
    sns.heatmap(
        matrix,
        xticklabels=chans,
        yticklabels=top["sic"].tolist(),
        annot=True,
        fmt=".2f",
        cmap="Blues",
        cbar_kws={"label": "P(channel | SIC)"},
        ax=ax,
    )
    ax.set_title(f"Top {top_n} SIC codes - P(channel | SIC)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_top_keywords(kw_table, out_path, top_n=10):
    chans = channels()
    fig, axes = plt.subplots(1, len(chans), figsize=(15, 5), sharey=False)
    for ax, ch in zip(axes, chans):
        top = kw_table[kw_table["dominant_channel"] == ch].head(top_n)
        ax.barh(top["word"][::-1], top["total_count"][::-1])
        ax.set_title(ch)
        ax.set_xlabel("Frequency")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    df = load_dataset()
    log.info(f"Loaded {len(df)} companies, {df['channel'].nunique()} channels")
    for ch, n in df["channel"].value_counts().items():
        log.info(f"  {ch}: {n}")

    # SIC table
    sic_table = build_sic_probability_table(df)
    sic_path = os.path.join(OUTPUT_DIR, "sic_conditional.csv")
    sic_table.to_csv(sic_path, index=False)
    log.info(f"Wrote {sic_path} ({len(sic_table)} unique SIC codes)")

    # Signal summary
    unique = (sic_table["max_p"] >= 0.999).sum()
    strong = ((sic_table["max_p"] >= 0.80) & (sic_table["max_p"] < 0.999)).sum()
    weak = (sic_table["max_p"] < 0.80).sum()
    log.info("SIC signal strength:")
    log.info(f"  unique to one channel:  {unique}")
    log.info(f"  strong (0.80 <= P < 1): {strong}")
    log.info(f"  weak (P < 0.80):        {weak}")

    # Keywords
    kw_table = build_keyword_candidates(df, min_freq=3)
    kw_path = os.path.join(OUTPUT_DIR, "keyword_candidates.csv")
    kw_table.to_csv(kw_path, index=False)
    log.info(f"Wrote {kw_path} ({len(kw_table)} candidate words)")

    # Print top candidates so I can paste them into the YAML
    log.info("TOP DISCRIMINATIVE KEYWORDS per channel (P >= 0.85, freq >= 3):")
    log.info("Copy the good ones into config/config_uk.yaml")
    strong_kw = kw_table[kw_table["discrimination_score"] >= 0.85]
    for ch in channels():
        ch_kw = strong_kw[strong_kw["dominant_channel"] == ch].head(15)
        log.info(f"  {ch}  (showing top {len(ch_kw)})")
        for _, r in ch_kw.iterrows():
            word = r["word"]
            freq = int(r["total_count"])
            score = r["discrimination_score"]
            log.info(f"    {word:<20}  freq={freq:>3}  P({ch}|word)={score:.2f}")

    # Plots
    log.info("Generating plots...")
    plot_channel_distribution(df, os.path.join(FIGURES_DIR, "channel_distribution.png"))
    plot_sic_heatmap(sic_table, os.path.join(FIGURES_DIR, "sic_heatmap.png"))
    plot_top_keywords(kw_table, os.path.join(FIGURES_DIR, "top_keywords.png"))
    log.info(f"Plots saved to {FIGURES_DIR}/")

    log.info("EDA done.")


if __name__ == "__main__":
    main()