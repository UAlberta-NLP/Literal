import argparse
import csv
import pickle
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import spacy
from babelnet import get_synsets
from babelnet.language import Language
from tqdm import tqdm

# Source for Dickinson Greek Core List: https://dcc.dickinson.edu/greek-core-list

STOP_WORDS = {"to", "a", "an", "the"}
DO_NOT_CALL_BABELNET = {
    "«", "»", "¿", "?", "°", "¡", "¬", ".", ",", "!", ":", ";", "*", " ", "-", "·",
}

GREEK_CHAR_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
LATIN_CHAR_RE = re.compile(r"[a-zA-Z]")
TERM_SPLIT_RE = re.compile(r"[,;/|]")


def is_greek(word: str) -> bool:
    """Return True if word contains Greek characters and no Latin letters (e.g., 'aor', 'mid')."""
    return bool(GREEK_CHAR_RE.search(word)) and not bool(LATIN_CHAR_RE.search(word))


def clean_english(text: str) -> str:
    """Remove English stop words and return cleaned string (empty if nothing remains)."""
    filtered = [w for w in text.split() if w.lower() not in STOP_WORDS]
    return " ".join(filtered).strip()


def split_terms(raw: str):
    """Split a lexicon field on common delimiters and return stripped non-empty terms."""
    if not raw or not isinstance(raw, str):
        return []
    return [term.strip() for term in TERM_SPLIT_RE.split(raw) if term.strip()]


def load_core_list(core_list_path: Path, eng_to_greek) -> None:
    """Populate English -> Greek mappings from the Dickinson Greek Core List CSV."""
    with open(core_list_path, "r", encoding="utf8") as inf:
        for row in csv.reader(inf):
            if not row or row[0] == "Headword":
                continue
            greek_words = [w.strip(",") for w in row[0].split()]
            for raw_eng in row[1].split():
                if "(" in raw_eng or ")" in raw_eng or "." in raw_eng:
                    continue
                eng_word = raw_eng.strip(",;")
                if eng_word:
                    eng_to_greek[eng_word].update(greek_words)


def load_step_lexicon(step_dir: Path, eng_to_greek) -> None:
    """Populate English -> Greek mappings from STEPBible's TBESG.tsv lexicon."""
    tbesg_path = step_dir if step_dir.is_file() else step_dir / "Lexicons" / "TBESG - Translators Brief lexicon of Extended Strongs for Greek - STEPBible.org CC BY.txt"
    header_row = 0
    with open(tbesg_path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if line.startswith("eStrong	dStrong	uStrong	Greek"):
                header_row = idx
                break
    df = pd.read_csv(tbesg_path, sep="\t", skiprows=header_row)

    for _, row in df.iterrows():
        
        greek_raw = str(row["Greek"]) if pd.notnull(row["Greek"]) else ""
        english_raw = str(row["Gloss"]) if pd.notnull(row["Gloss"]) else ""

        greek_lemmas = split_terms(greek_raw)
        for eng in split_terms(english_raw):
            cleaned = clean_english(eng)
            if cleaned:
                eng_to_greek[cleaned.lower()].update(greek_lemmas)


def build_greek_to_english_dict(eng_to_greek) -> defaultdict:
    """Filter to valid Greek lemmas, normalize whitespace/punctuation, and invert to Greek -> English."""
    greek_to_eng = defaultdict(set)

    for eng_key, greek_set in eng_to_greek.items():
        eng_norm = eng_key.strip().replace(" ", "_")
        if not eng_norm:
            continue

        for gk in greek_set:
            if not is_greek(gk):
                continue
            gk_norm = (
                gk.replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("-", "")
                .strip()
            )
            if gk_norm:
                greek_to_eng[gk_norm].add(eng_norm)

    return greek_to_eng


def load_cache(cache_path: Path) -> dict:
    if cache_path.exists():
        print(f"Loading cache from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    print("Initializing new cache")
    return {}


def save_cache(cache: dict, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)


def get_bn_translations(word: str, cache: dict) -> list:
    """Retrieve English -> Greek lemma translations from BabelNet with caching."""
    key = (word, "bn_trans")
    if key not in cache:
        if word in DO_NOT_CALL_BABELNET:
            cache[key] = []
        else:
            lemmas = {
                str(lemma)
                for synset in get_synsets(word, from_langs=[Language.EN], to_langs=[Language.EL])
                for lemma in synset.lemmas(Language.EL)
            }
            cache[key] = list(lemmas)
    return cache[key]


def lemmatize_with_cache(sentence: str, nlp, cache: dict) -> tuple:
    """Tokenize and lemmatize an English verse with caching."""
    key = (sentence, "lemmatizin")
    if key not in cache:
        doc = nlp(sentence)
        cache[key] = ([tok.text for tok in doc], [tok.lemma_ for tok in doc])
    return cache[key]


def load_english_verses(dataset_path: Path) -> list:
    """Extract all non-Greek verse strings from the parallel dataset TSV."""
    headers = []
    verses = []

    with open(dataset_path, "r", encoding="utf8") as inf:
        for raw_line in inf:
            vals = raw_line.rstrip("\r\n").split("\t")
            if vals[0] == "VERSE CODE":
                headers = vals
            else:
                assert len(headers) == len(vals)
                for header, val in zip(headers, vals):
                    if "GRE" not in header and "VERSE CODE" not in header:
                        verses.append(val)

    return verses


def write_dictionary(greek_to_eng: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf8") as outf:
        for greek_word, eng_words in greek_to_eng.items():
            outf.write(f"{greek_word}\t{' '.join(eng_words)}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the Greek-English lexicon from STEPBible, Dickinson Core List, and BabelNet."
    )
    parser.add_argument(
        "--step-dir",
        type=Path,
        default=Path("STEPBible-Data"),
        help="Path to the STEPBible-Data directory (or directly to TBESG.tsv).",
    )
    parser.add_argument(
        "--core-list",
        type=Path,
        default=Path("greek-core-list.csv"),
        help="Path to the Dickinson Greek Core List CSV file.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("dataset/dataset.tsv"),
        help="Path to the parallel verse dataset TSV used to query BabelNet.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dictionaries/grc-en-new.tsv"),
        help="Output path for the generated Greek-English dictionary TSV.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("pickles/gettingdict.pkl"),
        help="Path to the BabelNet/spaCy pickle cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Build base Greek-English lexicon in memory from Core List + STEP TBESG
    eng_to_greek = defaultdict(set)
    load_core_list(args.core_list, eng_to_greek)
    load_step_lexicon(args.step_dir, eng_to_greek)
    full_dict = build_greek_to_english_dict(eng_to_greek)

    # Add BabelNet English-Greek translations over dataset verses
    cache = load_cache(args.cache)
    nlp = spacy.load("en_core_web_lg")
    all_verses = load_english_verses(args.dataset)
    print("Beginning BabelNet query (should speed up as cache fills)")
    for i, verse in enumerate(tqdm(all_verses)):
        toks, lems = lemmatize_with_cache(verse, nlp, cache)
        for token in set(toks + lems):
            translations = get_bn_translations(token, cache)
            lower_tok = token.lower()
            for greek_trans in translations:
                full_dict[greek_trans].add(lower_tok)

        if i % 3000 == 2:
            write_dictionary(full_dict, args.output)
            save_cache(cache, args.cache)

    write_dictionary(full_dict, args.output)
    save_cache(cache, args.cache)


if __name__ == "__main__":
    main()