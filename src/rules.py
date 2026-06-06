# Stage 1 - Rule-based classifier (3-tier).
# Order is highest precision first:
#   Tier 1 (HIGH)   - SIC + keyword AGREE on same channel (both signals confirm)
#   Tier 2 (MEDIUM) - SIC alone is strong (P >= sic_confidence_threshold)
#   Tier 3 (LOW)    - Keyword match (only one channel's words matched)
#   Else: -> Stage 2 ML handles these later

from collections import defaultdict

import numpy as np

from load_data import channels as get_channels
from load_data import load_config, sic_list


def build_sic_prob_table(train_df):
    # Build P(channel | SIC) from training data
    counts = defaultdict(lambda: defaultdict(int))
    for _, row in train_df.iterrows():
        ch = row["channel"]
        for sic in sic_list(row["sic_codes"]):
            counts[sic][ch] += 1

    chans = get_channels()
    table = {}
    for sic, ch_counts in counts.items():
        total = sum(ch_counts.values())
        probs = {ch: ch_counts.get(ch, 0) / total for ch in chans}
        table[sic] = probs
    return table


class RuleClassifier:

    def __init__(self, sic_prob_table, sic_strict=None, sic_lenient=None):
        cfg = load_config()

        # Tier 2 threshold - SIC alone must be strong
        if sic_strict is None:
            self.sic_strict = cfg["rules"]["sic_confidence_threshold"]
        else:
            self.sic_strict = sic_strict

        # Tier 1 threshold - SIC + keyword combined, can be lower since
        # the keyword provides independent supporting evidence
        if sic_lenient is None:
            self.sic_lenient = cfg["rules"].get("sic_lenient_threshold", 0.50)
        else:
            self.sic_lenient = sic_lenient

        # Per-channel keyword lists from YAML
        self.keywords_per_channel = {}
        for ch, data in cfg["channels"].items():
            self.keywords_per_channel[ch] = data["keywords"]

        self.table = sic_prob_table
        self.channels = get_channels()

    def _sic_vote(self, sics):
        # Average P(channel | SIC) across all the company's SIC codes
        # Returns (top_channel, top_score) or (None, 0.0) if no usable SIC
        score = {ch: 0.0 for ch in self.channels}
        n_seen = 0
        for s in sics:
            probs = self.table.get(s)
            if probs is None:
                continue
            for ch in self.channels:
                score[ch] += probs[ch]
            n_seen += 1

        if n_seen == 0:
            return None, 0.0

        for ch in self.channels:
            score[ch] = score[ch] / n_seen

        best = max(score, key=score.get)
        return best, score[best]

    def _keyword_hits(self, name):
        # Returns dict {channel: count_of_keyword_matches}
        name_lower = name.lower()
        hits = {}
        for ch, keywords in self.keywords_per_channel.items():
            for kw in keywords:
                if kw.lower() in name_lower:
                    hits[ch] = hits.get(ch, 0) + 1
        return hits

    def predict_with_uncertain(self, df):
        # Returns: predictions, confident (bool), source ("sic+keyword"/"sic"/"keyword"/"uncertain")
        n = len(df)
        preds = np.array([""] * n, dtype=object)
        confident = np.zeros(n, dtype=bool)
        source = np.array(["uncertain"] * n, dtype=object)

        for i, row in enumerate(df.itertuples(index=False)):
            name = getattr(row, "company_name", "")
            sics = sic_list(getattr(row, "sic_codes", ""))

          
            sic_ch, sic_score = self._sic_vote(sics)
            hits = self._keyword_hits(name)

            # --- Tier 1 (HIGH): SIC + keyword AGREE on same channel ---
            # Two independent signals pointing to the same channel = highest confidence
            if (
                sic_ch is not None
                and sic_score >= self.sic_lenient
                and sic_ch in hits
            ):
                preds[i] = sic_ch
                confident[i] = True
                source[i] = "sic+keyword"
                continue

            # --- Tier 2 (MEDIUM): SIC alone (strict threshold) ---
            # No keyword backup, so SIC needs to be very confident on its own
            if sic_ch is not None and sic_score >= self.sic_strict:
                preds[i] = sic_ch
                confident[i] = True
                source[i] = "sic"
                continue

            # --- Tier 3 (LOW): Keyword unambiguous match ---
            # No SIC confidence, but the keyword evidence is clear
            if len(hits) > 0:
                best = max(hits.values())
                winners = [ch for ch, c in hits.items() if c == best]
                if len(winners) == 1:
                    preds[i] = winners[0]
                    confident[i] = True
                    source[i] = "keyword"
                    continue

            # Else: uncertain (preds[i] stays as "")

        return preds, confident, source