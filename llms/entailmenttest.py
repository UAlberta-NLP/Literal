import argparse
import csv
import hashlib
import json
import os

import pandas as pd
from tqdm import tqdm

from pathlib import Path

parent = Path(__file__).resolve().parent.parent
DATASET_PATH = parent / "dataset.tsv"

# Per-task output layout: label columns (RAW/parsed pairs) and file suffix.
TASKS = {
    "entail": {
        "columns": [
            "GRK_ENTAIL_ENG_RAW",
            "GRK_ENTAIL_ENG",
            "ENG_ENTAIL_GRK_RAW",
            "ENG_ENTAIL_GRK",
        ],
    },
    "literal": {
        "columns": ["LITERAL_RAW", "LITERAL"],
    },
}


def escape_field(text):
    """Reversibly escape a value for a tab/newline-delimited TSV cell."""
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def unescape_field(text):
    """Invert escape_field."""
    out, i = [], 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            out.append({"\\": "\\", "t": "\t", "n": "\n", "r": "\r"}.get(text[i + 1], text[i + 1]))
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def label_to_bool(value):
    """Map a stored label cell ('True'/'False'/'None' or bool) back to True/False/None."""
    if isinstance(value, bool):
        return value
    text = str(value).strip()
    if text == "True":
        return True
    if text == "False":
        return False
    return None


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fingerprint(model_path):
    """Content hashes of the checkpoint's identity files AND weight shards, so
    provenance detects if the model at a fixed filesystem path is ever swapped.

    A model whose content cannot be verified (non-local identifier, or a
    directory with nothing to hash) aborts the run: results without verifiable
    model provenance must not be produced."""
    if not os.path.isdir(model_path):
        raise SystemExit(
            f"Error: model path '{model_path}' is not a local directory, so its "
            "content cannot be fingerprinted. Use a local checkpoint directory "
            "(set LITERALEVAL_MODEL) so provenance is verifiable."
        )

    names = [
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    ]
    names += sorted(
        f for f in os.listdir(model_path) if f.endswith(".safetensors")
    )
    fingerprint = {}
    for name in names:
        path = os.path.join(model_path, name)
        if os.path.exists(path):
            fingerprint[name] = _sha256_file(path)
    if not any(name.endswith(".safetensors") for name in fingerprint):
        raise SystemExit(
            f"Error: no weight shards (*.safetensors) found under '{model_path}'; "
            "model content cannot be verified. Refusing to run without provenance."
        )
    return fingerprint


def build_metadata(args, header):
    from src.llmhelper import (
        ENTAILMENT_TEMPLATE,
        GEN_KWARGS,
        LITERAL_TEMPLATE,
        MODEL_PATH,
        load_prompt_template,
    )

    template_name = LITERAL_TEMPLATE if args.task == "literal" else ENTAILMENT_TEMPLATE
    template = load_prompt_template(template_name)
    return {
        "dataset_sha256": _sha256_file(DATASET_PATH),
        "model_path": MODEL_PATH,
        "model_fingerprint": model_fingerprint(MODEL_PATH),
        "prompt_template": template_name,
        "prompt_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "gen_kwargs": GEN_KWARGS,
        "english_column": args.english,
        "greek_column": args.greek,
        "columns": header,
    }


def read_resume_state(output_path, header):
    """Inspect an existing output file WITHOUT modifying it.

    Returns (rows, have_header, tail_truncated) where rows are the well-formed
    data lines. Raises SystemExit on a mismatched header or on malformed rows
    anywhere except the final line (only an interrupted append is recoverable;
    internal corruption must not be papered over).
    """
    with open(output_path, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    if not lines:
        return [], False, False  # empty file: rewrite header

    if lines[0].split("\t") != header:
        raise SystemExit(
            f"Error: existing output {output_path} has header\n  {lines[0]}\n"
            f"but this run expects\n  {chr(9).join(header)}\n"
            "Refusing to mix experiments; use a different --output path."
        )

    rows = lines[1:]
    malformed = [i for i, line in enumerate(rows) if len(line.split("\t")) != len(header)]

    if malformed and malformed != [len(rows) - 1]:
        raise SystemExit(
            f"Error: {output_path} has malformed row(s) at data line(s) "
            f"{[i + 2 for i in malformed]} (not just a truncated tail). "
            "Refusing to auto-repair internal corruption; inspect the file manually."
        )

    if malformed:
        return rows[:-1], True, True
    return rows, True, False


def repair_tail(output_path, header, rows):
    """Rewrite the file with the truncated final row dropped (call only after
    provenance has been validated)."""
    print(f"Repairing truncated final row in {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(["\t".join(header)] + rows) + "\n")


def validate_resume_rows(rows, df, english, greek, header):
    """Validate resumed rows by CONTENT, not just shape. Returns the set of
    completed verse codes.

    Checks: verse codes exist in the dataset and are not duplicated; stored
    English/Greek text matches the current dataset; stored labels are valid;
    stored labels agree with re-parsing the stored raw outputs.

    header defines the layout: three fixed columns (verse, english, greek)
    followed by (RAW, label) column pairs.
    """
    from src.llmhelper import parse_true_false

    lookup = {
        str(v): (str(e), str(g))
        for v, e, g in zip(df["VERSE CODE"], df[english], df[greek])
    }
    done, errors = set(), []
    for i, line in enumerate(rows):
        lineno = i + 2  # 1-based, after header
        fields = [unescape_field(c) for c in line.split("\t")]
        verse, eng, grk = fields[0], fields[1], fields[2]
        if verse not in lookup:
            errors.append(f"line {lineno}: unknown verse code {verse!r}")
            continue
        if verse in done:
            errors.append(f"line {lineno}: duplicate verse code {verse!r}")
            continue
        if (eng, grk) != lookup[verse]:
            errors.append(f"line {lineno}: stored text for {verse!r} does not match dataset.tsv")
        for j in range(3, len(header), 2):
            name, raw, label = header[j + 1], fields[j], fields[j + 1]
            if label not in ("True", "False", "None"):
                errors.append(f"line {lineno}: invalid {name} label {label!r}")
            elif label != str(parse_true_false(raw)):
                errors.append(
                    f"line {lineno}: {name} label {label!r} disagrees with its raw output"
                )
        done.add(verse)

    if errors:
        shown = "\n  ".join(errors[:10])
        more = f"\n  ... and {len(errors) - 10} more" if len(errors) > 10 else ""
        raise SystemExit(
            f"Error: existing output failed content validation:\n  {shown}{more}\n"
            "Refusing to resume; inspect the file or use a different --output path."
        )
    return done


def check_metadata(meta_path, metadata, has_existing_rows):
    """Verify or create the provenance sidecar.

    Creating metadata is only allowed when the output has no data rows yet:
    a non-empty file without a sidecar has unproven provenance and must not
    be retroactively stamped with the current configuration.
    """
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing != metadata:
            raise SystemExit(
                f"Error: {meta_path} records a different configuration than this run:\n"
                f"  recorded: {json.dumps(existing, sort_keys=True)}\n"
                f"  current:  {json.dumps(metadata, sort_keys=True)}\n"
                "Refusing to mix experiments; use a different --output path."
            )
    elif has_existing_rows:
        raise SystemExit(
            f"Error: output has existing rows but no {meta_path} sidecar, so its "
            "provenance cannot be verified. Refusing to resume; use a different "
            "--output path, or write the sidecar manually if you are certain the "
            "rows used the current configuration."
        )
    else:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, sort_keys=True)


def compute_rates(grk2eng, eng2grk):
    """Entailment rates over VALID labels only; invalid (None) rows are excluded
    from denominators, not counted as negatives.

    Inputs are sequences of True/False/None. Returns a dict with per-direction
    and mutual-entailment rates (None when there are no valid rows) plus counts.
    """
    stats = {}
    for name, vals in [("GRK_ENTAIL_ENG", grk2eng), ("ENG_ENTAIL_GRK", eng2grk)]:
        valid = [v for v in vals if v is not None]
        stats[name] = {
            "rate": (sum(valid) / len(valid)) if valid else None,
            "n_valid": len(valid),
            "n_invalid": len(vals) - len(valid),
        }
    both_valid = [(a, b) for a, b in zip(grk2eng, eng2grk) if a is not None and b is not None]
    stats["MUTUAL_ENTAIL"] = {
        "rate": (sum(a and b for a, b in both_valid) / len(both_valid)) if both_valid else None,
        "n_valid": len(both_valid),
        "n_invalid": len(grk2eng) - len(both_valid),
    }
    return stats


def rate_over_valid(vals):
    """Rate of True over valid (non-None) labels, plus counts."""
    valid = [v for v in vals if v is not None]
    return {
        "rate": (sum(valid) / len(valid)) if valid else None,
        "n_valid": len(valid),
        "n_invalid": len(vals) - len(valid),
    }


def summarize(output_path, task="entail"):
    res = pd.read_csv(output_path, sep="\t", quoting=csv.QUOTE_NONE, dtype=str)
    if task == "literal":
        stats = {"LITERAL": rate_over_valid([label_to_bool(v) for v in res["LITERAL"]])}
    else:
        stats = compute_rates(
            [label_to_bool(v) for v in res["GRK_ENTAIL_ENG"]],
            [label_to_bool(v) for v in res["ENG_ENTAIL_GRK"]],
        )
    for name, s in stats.items():
        rate = "n/a" if s["rate"] is None else f"{s['rate']:.3f}"
        note = f", {s['n_invalid']} invalid excluded" if s["n_invalid"] else ""
        print(f"{name}: {rate} ({s['n_valid']} valid verses{note})")


def main():
    # 1. Set up the parser
    parser = argparse.ArgumentParser(
        description="Judge mutual entailment between two translation columns."
    )
    parser.add_argument("-e", "--english", default="WEB", help="Name of the English column")
    parser.add_argument("-g", "--greek", default="GRE_MAJO", help="Name of the Greek column")
    parser.add_argument(
        "-t", "--task", default="entail", choices=sorted(TASKS),
        help="entail: mutual entailment (two questions per verse); "
             "literal: direct literal-translation question (one per verse)",
    )
    parser.add_argument(
        "-n", "--limit", type=int, default=None,
        help="Only process the first N verses (for pilot runs)",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output TSV path (default: res/results/<task>/<english>_<greek>.tsv)",
    )
    args = parser.parse_args()

    # 2. Load your DataFrame
    df = pd.read_csv(DATASET_PATH, sep="\t", quoting=csv.QUOTE_NONE)

    # 3. Validation check
    if args.english not in df.columns or args.greek not in df.columns:
        print("Error: One or both columns do not exist in the DataFrame.")
        print(f"Available columns: {list(df.columns)}")
        return

    task = TASKS[args.task]
    output_path = args.output or (
        f"res/results/{args.task}/{args.english}_{args.greek}.tsv"
    )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Full record per verse: inputs, raw model outputs, and parsed labels,
    # so analysis never requires re-running the model.
    header = ["VERSE CODE", args.english, args.greek] + task["columns"]

    # 4. Resume safety: inspect (read-only) → provenance → repair → content check.
    # No modification of the existing file may happen before provenance passes.
    rows, have_header, tail_truncated = [], False, False
    if os.path.exists(output_path):
        rows, have_header, tail_truncated = read_resume_state(output_path, header)

    metadata = build_metadata(args, header)
    # A truncated tail is still physical pre-existing data: a file holding only
    # a truncated row must not be treated as fresh and silently overwritten.
    check_metadata(
        output_path + ".meta.json",
        metadata,
        has_existing_rows=bool(rows) or tail_truncated,
    )

    # Validate the retained rows BEFORE any repair: if a complete row is
    # corrupt, the file must be rejected without having been modified.
    done = validate_resume_rows(rows, df, args.english, args.greek, header)

    if tail_truncated:
        repair_tail(output_path, header, rows)

    if done:
        print(f"Resuming: {len(done)} verses already in {output_path}")

    rows = df[["VERSE CODE", args.english, args.greek]]
    if args.limit is not None:
        rows = rows.head(args.limit)

    from src.llmhelper import literal_query, parse_true_false, prompt_query

    with open(output_path, "a", encoding="utf-8") as f:
        if not have_header:
            f.write("\t".join(header) + "\n")
            f.flush()
        for verse, eng, grk in tqdm(rows.itertuples(index=False), total=len(rows)):

            if 'serpent?' in eng.lower():
                print(eng)
            else:
                continue
            # if verse in done:
            #     continue
            if args.task == "literal":
                raw = literal_query(source_sentence=grk, target_sentence=eng)
                record = [verse, eng, grk, raw, parse_true_false(raw)]
            else:
                grk2eng_raw = prompt_query(premise=grk, hypothesis=eng)
                eng2grk_raw = prompt_query(premise=eng, hypothesis=grk)
                record = [
                    verse,
                    eng,
                    grk,
                    grk2eng_raw,
                    parse_true_false(grk2eng_raw),
                    eng2grk_raw,
                    parse_true_false(eng2grk_raw),
                ]
            f.write("\t".join(escape_field(v) for v in record) + "\n")
            f.flush()

    # 5. Summary
    summarize(output_path, args.task)


if __name__ == "__main__":
    main()
