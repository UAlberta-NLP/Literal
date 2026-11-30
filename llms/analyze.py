#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""Summarize entailment results across versions and compare with human rankings.

For every res/results/<ENG>_<GRK>.tsv, labels are recomputed from the stored
raw model outputs (never trusting the stored labels), then reported as:
per-direction entailment rates and the mutual-entailment rate.
With 2+ versions, agreement with the gold literalness rankings is computed:
Goodman-Kruskal Gamma against the combined partial order, and Spearman
against the Fee & Strauss full ordering.
"""

import csv
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from entailmenttest import compute_rates, unescape_field  # noqa: E402
from src.llmhelper import parse_true_false  # noqa: E402

RESULTS_DIR = os.path.join("res", "results")

# Gold literalness orderings from the literature (most literal first).
GOLD_CHAINS = [
    ["ASV", "KJV", "WEB", "BBE"],                          # Whissell
    ["KJV", "NIV", "GW", "NCV", "NLT", "GNT", "CEV"],      # Fee & Strauss
    ["ASV", "KJV", "NIV", "GNT", "CEV"],                   # Decker (+F&S tiebreak)
]
FEE_STRAUSS = ["KJV", "NIV", "GW", "NCV", "NLT", "GNT", "CEV"]


def gold_pairs():
    """All (more_literal, less_literal) pairs implied by the gold chains."""
    pairs = set()
    for chain in GOLD_CHAINS:
        for i, hi in enumerate(chain):
            for lo in chain[i + 1:]:
                pairs.add((hi, lo))
    return pairs


def version_stats(path):
    """Recompute rates for one entailment results file from its raw outputs.

    Returns (n, stats, verse_set) so callers can check verse compatibility."""
    res = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, dtype=str)
    grk2eng = [parse_true_false(unescape_field(v)) for v in res["GRK_ENTAIL_ENG_RAW"]]
    eng2grk = [parse_true_false(unescape_field(v)) for v in res["ENG_ENTAIL_GRK_RAW"]]
    return len(res), compute_rates(grk2eng, eng2grk), set(res["VERSE CODE"])


def literal_rate(path, english, greek):
    """Recompute the literal rate for one literal results file, after verifying
    the file is what its name claims: expected columns for this language pair,
    and a provenance sidecar recording the literal prompt and same columns.

    Returns (rate, verse_set); raises SystemExit on an identity mismatch so a
    renamed, stale, or custom-output file can never silently join the table."""
    res = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, dtype=str)
    expected = ["VERSE CODE", english, greek, "LITERAL_RAW", "LITERAL"]
    if list(res.columns) != expected:
        raise SystemExit(
            f"Error: {path} has columns {list(res.columns)}, expected {expected}. "
            "Refusing to join a file whose content does not match its name."
        )

    meta_path = path + ".meta.json"
    if not os.path.exists(meta_path):
        raise SystemExit(f"Error: {path} has no provenance sidecar {meta_path}; refusing to join.")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    problems = [
        (key, meta.get(key), want)
        for key, want in [
            ("prompt_template", "literal/literal_binary"),
            ("english_column", english),
            ("greek_column", greek),
            ("columns", expected),
        ]
        if meta.get(key) != want
    ]
    if problems:
        raise SystemExit(f"Error: {meta_path} does not match this file's claimed identity: {problems}")

    vals = [parse_true_false(unescape_field(v)) for v in res["LITERAL_RAW"]]
    valid = [v for v in vals if v is not None]
    rate = (sum(valid) / len(valid)) if valid else None
    return rate, set(res["VERSE CODE"])


def gamma_correlation(scores):
    """Goodman-Kruskal Gamma between metric scores and the gold partial order."""
    concordant = discordant = 0
    for hi, lo in gold_pairs():
        if hi in scores and lo in scores:
            if scores[hi] > scores[lo]:
                concordant += 1
            elif scores[hi] < scores[lo]:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else None, total


def spearman_correlation(scores):
    """Spearman rho between metric ranking and the Fee & Strauss full order."""
    common = [v for v in FEE_STRAUSS if v in scores]
    n = len(common)
    if n < 3:
        return None, n
    gold_rank = {v: i for i, v in enumerate(common)}
    metric_order = sorted(common, key=lambda v: -scores[v])
    metric_rank = {v: i for i, v in enumerate(metric_order)}
    d2 = sum((gold_rank[v] - metric_rank[v]) ** 2 for v in common)
    return 1 - 6 * d2 / (n * (n**2 - 1)), n


def main():
    entail_paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "entail", "*.tsv")))
    if not entail_paths:
        print(f"No result files found under {RESULTS_DIR}/entail/")
        return

    literal = {}
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "literal", "*.tsv"))):
        name = os.path.basename(p)[: -len(".tsv")]
        english, greek = name.split("_", 1)
        literal[name] = literal_rate(p, english, greek)

    print(f"{'Version':<10} {'Greek':<10} {'N':>6} "
          f"{'GRK entail ENG':>15} {'ENG entail GRK':>15} {'Mutual Entail':>14} "
          f"{'Literal':>8}")
    for path in entail_paths:
        name = os.path.basename(path)[: -len(".tsv")]
        english, greek = name.split("_", 1)
        n, stats, verses = version_stats(path)
        lit_str = f"{'-':>8}"
        if name in literal:
            lit, lit_verses = literal[name]
            if lit_verses != verses:
                raise SystemExit(
                    f"Error: literal and entailment files for {name} cover different "
                    f"verses ({len(lit_verses)} vs {len(verses)}); refusing to join."
                )
            if lit is not None:
                lit_str = f"{lit:>8.3f}"
        print(f"{english:<10} {greek:<10} {n:>6} "
              f"{stats['GRK_ENTAIL_ENG']['rate']:>15.3f} {stats['ENG_ENTAIL_GRK']['rate']:>15.3f} "
              f"{stats['MUTUAL_ENTAIL']['rate']:>14.3f} {lit_str}")


if __name__ == "__main__":
    main()
