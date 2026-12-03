from __future__ import annotations

import argparse
import csv
import importlib
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import src.utils as utils
from evaluation.eval_rankings import get_gamma, get_spearman

REF_COLS_PER_VERSION = {
    "WEB": "GRE_MAJO",
    "ASV": "GRE_CRIT",
    "RSV": "GRE_CRIT",
    "ESV": "GRE_CRIT",
    "HCSB": "GRE_CRIT",
    "NASB": "GRE_CRIT",
    "MESSAGE": "GRE_CRIT",
    "BBE": "GRE_CRIT",
    "KJV": "GRE_RECE",
    "NKJV": "GRE_RECE",
    "CEV": "GRE_CRIT",
    "GNT": "GRE_CRIT",
    "NCV": "GRE_CRIT",
    "NIV": "GRE_CRIT",
    "NLT": "GRE_CRIT",
    "NET": "GRE_CRIT",
    "GW": "GRE_CRIT",
}

DEFAULT_DB_ALIGN_ARGS = {
    "batch_spacy": False,
    "cognates": True,
    "transliteration": True,
    "cognate_dictionary": True,
    "lemmatization_provided": False,
    "writing": False,
    "src_only": False,
}

# Maps measure name -> (module_path, function_name, aligner, align_args, pass_version)
MEASURE_REGISTRY = {
    # Proposed & composite metrics
    "MONO": ("src.literalnessmeasures", "get_literalness_mono", "db", DEFAULT_DB_ALIGN_ARGS, False),
    "CM": ("src.literalnessmeasures", "get_literalness_cm", "db", DEFAULT_DB_ALIGN_ARGS, False),
    "ENT": ("src.literalnessmeasures", "entbin", "db", DEFAULT_DB_ALIGN_ARGS, True),
    "COMPOSITE": ("src.literalnessmeasures", "composite", "db", DEFAULT_DB_ALIGN_ARGS, True),
    # Lexical & syntax comparison baselines
    "LENGTHWORD": ("src.comparisonmeasures", "length_word_baseline", "none", {}, False),
    "LENGTHCHAR": ("src.comparisonmeasures", "length_char_baseline", "none", {}, False),
    "USW": ("src.comparisonmeasures", "asw", "sim", {}, False),
    "ASW": ("src.comparisonmeasures", "asw", "sim", {}, False),
    "NM": ("src.comparisonmeasures", "tmt", "sim", {}, False),
    "TMT": ("src.comparisonmeasures", "tmt", "sim", {}, False),
    "NWD": ("src.comparisonmeasures", "nwc", "sim", {}, False),
    "NWC": ("src.comparisonmeasures", "nwc", "sim", {}, False),
    "NAD": ("src.comparisonmeasures", "nac", "sim", {}, False),
    "NAC": ("src.comparisonmeasures", "nac", "sim", {}, False),
    "LWD": ("src.comparisonmeasures", "lwc", "sim", {}, False),
    "LWC": ("src.comparisonmeasures", "lwc", "sim", {}, False),
    "LAD": ("src.comparisonmeasures", "lac", "sim", {}, False),
    "LAC": ("src.comparisonmeasures", "lac", "sim", {}, False),
}


def parse_args():
    available = "MONO, CM, ENT, COMPOSITE, LengthWord, LengthChar, USW, NM, NWD, NAD, LWD, LAD"
    parser = argparse.ArgumentParser(description="Paired Bootstrap Significance Test for Literalness Measures.")
    parser.add_argument(
        "--measure_one",
        type=str,
        default="MONO",
        help=f"First measure name (default: MONO), module:func, or path to results. Options: {available}.",
    )
    parser.add_argument(
        "--measure_two",
        "--measure",
        dest="measure_two",
        type=str,
        required=True,
        help=f"Second measure name to compare against, module:func, or path to results. Options: {available}.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset/dataset.tsv",
        help="Path to the parallel verse dataset TSV.",
    )
    parser.add_argument(
        "--dictionary",
        type=str,
        default="dictionaries/grc-en.tsv",
        help="Path to the Greek-English dictionary TSV.",
    )
    parser.add_argument(
        "--gold",
        type=str,
        default="example/goldmatrixtransitive.tsv",
        help="Path to the gold reference pairwise matrix TSV.",
    )
    parser.add_argument(
        "--block_size",
        type=str,
        default="1",
        help="Either 'chapter' or an integer block size (default: 1).",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=10000,
        help="Number of bootstrap resamples (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducibility.",
    )
    return parser.parse_args()


def resolve_measure(spec: str):
    """
    Dynamically imports and returns (func, aligner, align_args, pass_version)
    for a registered measure name or 'module.path:func_name' string.
    """
    key = spec.strip().upper()
    if key in MEASURE_REGISTRY:
        mod_path, fn_name, aligner, align_args, pass_version = MEASURE_REGISTRY[key]
    elif ":" in spec:
        mod_path, fn_name = spec.split(":", 1)
        aligner, align_args, pass_version = "db", DEFAULT_DB_ALIGN_ARGS, False
    else:
        valid = ", ".join(sorted(MEASURE_REGISTRY.keys()))
        raise ValueError(f"Unknown measure '{spec}'. Choose from: {valid}, or pass 'module:func' or a file/folder path.")

    module = importlib.import_module(mod_path)
    func = getattr(module, fn_name)
    return func, aligner, align_args, pass_version


def load_table_from_path(addr: str, ref_verses: list[str]):
    """Fallback loader when a precomputed .tsv file or LLM results folder is passed."""
    n_verses = len(ref_verses)

    if addr.endswith(".tsv"):
        df = pd.read_csv(addr, sep="\t", quoting=csv.QUOTE_NONE)
        assert len(df) == n_verses, f"Expected {n_verses} rows, got {len(df)}"
        model_names = list(df.columns)
        scores = df.to_numpy(dtype=np.float64).T
        return model_names, scores

    model_names = []
    score_rows = []
    expected_verse_codes = None

    for name in sorted(os.listdir(addr)):
        if not name.endswith(".tsv"):
            continue
        english = name[: -len(".tsv")].split("_", 1)[0]
        df = pd.read_csv(
            os.path.join(addr, name),
            sep="\t",
            quoting=csv.QUOTE_NONE,
            usecols=["VERSE CODE", "LITERAL"],
            dtype=str,
        )
        v_codes = df["VERSE CODE"].tolist()
        if expected_verse_codes is None:
            expected_verse_codes = v_codes
            assert len(expected_verse_codes) == n_verses
        elif v_codes != expected_verse_codes:
            raise SystemExit(f"{name}: verse order differs from the other LLM files.")

        model_names.append(english)
        score_rows.append((df["LITERAL"].to_numpy() == "True").astype(np.float64))

    return model_names, np.vstack(score_rows)


def compute_verse_scores(df: pd.DataFrame, measure_spec: str, dict_path: str, ref_col_part="GRE", id_col="VERSE CODE"):
    """
    Runs a measure across all 17 translations and returns:
        model_names: list[str] of length K
        scores: np.ndarray of shape (K, N_verses), dtype float64
    """
    if os.path.exists(measure_spec):
        return load_table_from_path(measure_spec, df[id_col].tolist())

    func, aligner, al_args, pass_version = resolve_measure(measure_spec)
    assert aligner in ("sim", "db", "none")

    al_args_real = al_args.copy()
    al_args_real.pop("batch_spacy", None)
    writing = al_args_real.pop("writing", False)
    source_only = al_args_real.pop("src_only", None)
    dict_key = utils.hash_dict(al_args_real)

    target_cols = [c for c in df.columns if c != id_col and ref_col_part not in c]
    model_names = []
    score_rows = []
    start_time = time.monotonic()

    for idx, col in enumerate(target_cols, start=1):
        ref_col = REF_COLS_PER_VERSION.get(col)
        if ref_col is None:
            continue

        print(f"[{measure_spec}] Version {idx}/{len(target_cols)}: {col}")
        src_lines = df[ref_col].tolist()
        tgt_lines = df[col].tolist()
        assert len(src_lines) == len(tgt_lines)

        verse_scores = np.full(len(src_lines), np.nan, dtype=np.float64)
        for i, (src_line, tgt_line) in enumerate(
            tqdm(zip(src_lines, tgt_lines), total=len(src_lines), leave=False)
        ):
            if utils.has_text(src_line) and utils.has_text(tgt_line):
                base_args = (
                    src_line,
                    tgt_line,
                    i,
                    dict_path,
                    "grc",
                    "en",
                    None,
                    aligner,
                    al_args_real,
                    source_only,
                    dict_key,
                    writing,
                )
                verse_scores[i] = func(*base_args, col) if pass_version else func(*base_args)

        model_names.append(col)
        score_rows.append(verse_scores)

        if time.monotonic() - start_time > 180:
            utils.save_caches()

    utils.save_caches()
    return model_names, np.vstack(score_rows)


def get_block_slices(verse_codes: list[str], block_size: str):
    """Returns start indices and lengths of each contiguous block."""
    n = len(verse_codes)
    if block_size.lower() == "chapter":
        print("Block size: chapter")
        starts = [0]
        prev_ch = verse_codes[0].split(":", 1)[0]
        for i in range(1, n):
            ch = verse_codes[i].split(":", 1)[0]
            if ch != prev_ch:
                starts.append(i)
                prev_ch = ch
        starts = np.array(starts, dtype=np.int64)
    else:
        b_size = int(block_size)
        print(f"Block size: {b_size}")
        starts = np.arange(0, n, b_size, dtype=np.int64)

    ends = np.append(starts[1:], n)
    lengths = (ends - starts).astype(np.float64)
    return starts, lengths


@lru_cache(maxsize=None)
def cached_gamma(gold_path: str, ranking_tuple: tuple[str, ...]):
    return get_gamma(gold_path, list(ranking_tuple))


@lru_cache(maxsize=None)
def cached_spearman(ranking_tuple: tuple[str, ...]):
    return get_spearman(4, list(ranking_tuple))


def get_default_metrics(scores: np.ndarray, model_names: list[str], gold_path: str):
    """Computes un-bootstrapped corpus-level Gamma, Spearman, and model ranking."""
    mean_scores = np.nanmean(scores, axis=1)
    order_indices = np.argsort(-mean_scores, kind="stable")
    ranking = tuple(model_names[i] for i in order_indices)
    return cached_gamma(gold_path, ranking), cached_spearman(ranking), ranking


def bootstrap_rankings(scores: np.ndarray, block_starts: np.ndarray, counts_T: np.ndarray, model_names: list[str]):
    """
    Vectorized bootstrap over all repetitions simultaneously.
    scores: (K, N_verses)
    counts_T: (N_blocks, repetitions)
    """
    valid_mask = ~np.isnan(scores)
    scores_zeroed = np.where(valid_mask, scores, 0.0)

    block_sums = np.add.reduceat(scores_zeroed, block_starts, axis=1)                     # (K, N_blocks)
    block_counts = np.add.reduceat(valid_mask.astype(np.float64), block_starts, axis=1)    # (K, N_blocks)

    boot_sums = block_sums @ counts_T        # (K, repetitions)
    boot_denoms = block_counts @ counts_T    # (K, repetitions)
    boot_means = boot_sums / boot_denoms     # (K, repetitions)

    order_indices = np.argsort(-boot_means, axis=0, kind="stable")  # (K, repetitions)
    return [tuple(model_names[i] for i in col) for col in order_indices.T]


def main():
    args = parse_args()

    df = pd.read_csv(args.dataset, sep="\t", quoting=csv.QUOTE_NONE)
    ref_verses = df["VERSE CODE"].tolist()

    first_models, first_scores = compute_verse_scores(df, args.measure_one, args.dictionary)
    second_models, second_scores = compute_verse_scores(df, args.measure_two, args.dictionary)

    assert first_scores.shape[1] == len(ref_verses)
    assert second_scores.shape[1] == len(ref_verses)

    first_default_gamma, first_default_spearman, _ = get_default_metrics(first_scores, first_models, args.gold)
    second_default_gamma, second_default_spearman, _ = get_default_metrics(second_scores, second_models, args.gold)

    block_starts, _ = get_block_slices(ref_verses, args.block_size)
    n_blocks = len(block_starts)

    rng = np.random.default_rng(args.seed)
    counts_T = rng.multinomial(
        n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=args.repetitions
    ).T.astype(np.float64)

    first_rankings = bootstrap_rankings(first_scores, block_starts, counts_T, first_models)
    second_rankings = bootstrap_rankings(second_scores, block_starts, counts_T, second_models)

    first_bs_gammas = np.empty(args.repetitions, dtype=np.float64)
    second_bs_gammas = np.empty(args.repetitions, dtype=np.float64)
    first_bs_spearmans = np.empty(args.repetitions, dtype=np.float64)
    second_bs_spearmans = np.empty(args.repetitions, dtype=np.float64)

    for i in tqdm(range(args.repetitions), desc="Evaluating bootstrap samples"):
        r1 = first_rankings[i]
        r2 = second_rankings[i]

        first_bs_gammas[i] = cached_gamma(args.gold, r1)
        second_bs_gammas[i] = cached_gamma(args.gold, r2)
        first_bs_spearmans[i] = cached_spearman(r1)
        second_bs_spearmans[i] = cached_spearman(r2)

    gamma_diffs = first_bs_gammas - second_bs_gammas
    p_gamma_one_sided = np.mean(gamma_diffs <= 0)
    p_gamma_two_sided = min(1.0, 2.0 * min(np.mean(gamma_diffs <= 0), np.mean(gamma_diffs >= 0)))
    gamma_ci_lower, gamma_ci_upper = np.percentile(gamma_diffs, [2.5, 97.5])
    gamma_ci_1s_lower = np.percentile(gamma_diffs, 5.0)

    spearman_diffs = first_bs_spearmans - second_bs_spearmans
    p_spearman_one_sided = np.mean(spearman_diffs <= 0)
    p_spearman_two_sided = min(1.0, 2.0 * min(np.mean(spearman_diffs <= 0), np.mean(spearman_diffs >= 0)))
    spearman_ci_lower, spearman_ci_upper = np.percentile(spearman_diffs, [2.5, 97.5])
    spearman_ci_1s_lower = np.percentile(spearman_diffs, 5.0)

    print(f"\n\nComparison: {args.measure_one} vs. {args.measure_two}")
    print(f"Default {args.measure_one} Gamma (no bootstrap): {first_default_gamma:.5f}")
    print(f"Default {args.measure_two} Gamma (no bootstrap): {second_default_gamma:.5f}")
    print(f"Default Gamma Difference:              {first_default_gamma - second_default_gamma:.5f}")
    print(f"1-SIDED P-VALUE (GAMMA):               {p_gamma_one_sided:.4f}")
    print(f"2-SIDED P-VALUE (GAMMA):               {p_gamma_two_sided:.4f}")
    print(f"2-SIDED 95% CI Difference (Gamma):     [{gamma_ci_lower:.3f}, {gamma_ci_upper:.3f}]")
    print(f"1-SIDED 95% CI Difference (Gamma):     [{gamma_ci_1s_lower:.3f}, +inf)")
    print()
    print(f"Default {args.measure_one} Spearman:             {first_default_spearman:.5f}")
    print(f"Default {args.measure_two} Spearman:             {second_default_spearman:.5f}")
    print(f"Default Spearman Difference:           {first_default_spearman - second_default_spearman:.5f}")
    print(f"1-SIDED P-VALUE (SPEARMAN):            {p_spearman_one_sided:.4f}")
    print(f"2-SIDED P-VALUE (SPEARMAN):            {p_spearman_two_sided:.4f}")
    print(f"2-SIDED 95% CI Difference (Spearman):  [{spearman_ci_lower:.3f}, {spearman_ci_upper:.3f}]")
    print(f"1-SIDED 95% CI Difference (Spearman):  [{spearman_ci_1s_lower:.3f}, +inf)")

    if p_gamma_two_sided < 0.05:
        print("Gamma difference is statistically significant (2-sided p < 0.05)")
    elif p_gamma_one_sided < 0.05:
        print("Gamma improvement is statistically significant (1-sided p < 0.05 only)")


if __name__ == "__main__":
    main()