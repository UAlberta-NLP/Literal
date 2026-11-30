import argparse
import csv
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.comparisonmeasures as comparisons
import src.literalnessmeasures as measures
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


def save_caches():
    utils.save_caches()


def get_average_literalness(
    src_lines, tgt_lines, dict_path, source_l, target_l, logfile, aligner, al_args, func, version=None
):
    assert len(src_lines) == len(tgt_lines)

    al_args_real = al_args.copy()
    al_args_real.pop("batch_spacy", None)
    writing = al_args_real.pop("writing", False)
    source_only = al_args_real.pop("src_only", None)
    dict_key = utils.hash_dict(al_args_real)

    all_scores = []
    for i, (src_line, tgt_line) in enumerate(tqdm(zip(src_lines, tgt_lines), total=len(src_lines))):
        if utils.has_text(src_line) and utils.has_text(tgt_line):
            base_args = (
                src_line, tgt_line, i, dict_path, source_l, target_l,
                logfile, aligner, al_args_real, source_only, dict_key, writing,
            )
            curr_score = func(*base_args) if version is None else func(*base_args, version)
            all_scores.append(curr_score)

    return utils.mean(all_scores)


def _make_averager(name, measure_fn, pass_version=False):
    def wrapper(src_l, tgt_l, d_p, s_l, t_l, lf, a, a_args, ver=None):
        return get_average_literalness(
            src_l, tgt_l, d_p, s_l, t_l, lf, a, a_args,
            measure_fn, ver if pass_version else None,
        )

    wrapper.__name__ = f"get_average_{name}"
    return wrapper


get_average_length_words = _make_averager("LengthWord", comparisons.length_word_baseline)
get_average_length_chars = _make_averager("LengthChar", comparisons.length_char_baseline)
get_average_entbin = _make_averager("ENT", measures.entbin, pass_version=True)
get_average_cm = _make_averager("CM", measures.get_literalness_cm)
get_average_composite = _make_averager("composite", measures.composite, pass_version=True)
get_average_lwc = _make_averager("LWD", comparisons.lwc)
get_average_nwc = _make_averager("NWD", comparisons.nwc)
get_average_lac = _make_averager("LAD", comparisons.lac)
get_average_nac = _make_averager("NAD", comparisons.nac)
get_average_asw = _make_averager("USW", comparisons.asw)
get_average_tmt = _make_averager("NM", comparisons.tmt)
get_average_our_literalness = _make_averager("MONO", measures.get_literalness_mono)


def parse_args():
    parser = argparse.ArgumentParser(description="Ranking Experiment.")
    parser.add_argument(
        "--dictionary",
        type=str,
        default="dictionaries/grc-en.tsv",
        help="Path to the Dictionary file.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset.tsv",
        help="Path to the Dictionary file.",
    )
    return parser.parse_args()


def get_ranking_based_on(func, addr, al, string_loc, align_args, args, ref_col_part="GRE", id_col="VERSE CODE"):
    assert al in ("sim", "db", "none")

    start_time = time.monotonic()
    df = pd.read_csv(addr, sep="\t", quoting=csv.QUOTE_NONE)
    target_cols = [c for c in df.columns if c != id_col and ref_col_part not in c]

    scores = {}
    for idx, col in enumerate(target_cols, start=1):
        print(f"{string_loc}Version: {idx}/{len(target_cols)} Column: {col}")

        ref_col = REF_COLS_PER_VERSION.get(col)
        if ref_col is None:
            scores[col] = 0
        else:
            scores[col] = func(
                df[ref_col].tolist(),
                df[col].tolist(),
                args.dictionary,
                "grc",
                "en",
                None,
                al,
                align_args,
                col,
            )
        print("\n")

        if time.monotonic() - start_time > 180:
            save_caches()

    ranking = pd.Series(scores).sort_values(ascending=False)
    return ranking.index.tolist(), ranking.tolist()


def main():
    args = parse_args()

    all_funcs = [
        (get_average_length_words, "none", {}),
        (get_average_length_chars, "none", {}),
        (get_average_asw, "sim", {}),
        (get_average_tmt, "sim", {}),
        (get_average_nwc, "sim", {}),
        (get_average_nac, "sim", {}),
        (get_average_lwc, "sim", {}),
        (get_average_lac, "sim", {}),
        (get_average_entbin, "db", DEFAULT_DB_ALIGN_ARGS),
        (get_average_cm, "db", DEFAULT_DB_ALIGN_ARGS),
        (get_average_our_literalness, "db", DEFAULT_DB_ALIGN_ARGS),
        (get_average_composite, "db", DEFAULT_DB_ALIGN_ARGS),
    ]

    n_to_do = len(REF_COLS_PER_VERSION)
    rank_headers = "\t".join(f"Ranking {i}" for i in range(1, n_to_do + 1))
    lines = [f" Measure\tAligner\t{rank_headers}\tGAMMA\tSPEARMAN"]

    for idx, (func, al, alargs) in enumerate(all_funcs, start=1):
        progress_prefix = f"FUNCTION: {idx}/{len(all_funcs)} {func.__name__} ALIGNER: {al}\t"
        ranking, scores = get_ranking_based_on(func, args.dataset, al, progress_prefix, alargs, args)

        assert len(ranking) == len(scores)
        measure_name = func.__name__.replace("get_average_", "")
        ranked_pairs = "".join(f"{name}\t" for name, _ in zip(ranking, scores))
        gamma_score = get_gamma("example/goldmatrixtransitive.tsv", ranking)
        spearman_scores = "".join(f"{round(get_spearman(x, ranking), 3)}\t" for x in [4])

        lines.append(f"{measure_name}\t{al}\t{ranked_pairs}{round(gamma_score, 3)}\t{spearman_scores}")

    save_caches()
    print("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()