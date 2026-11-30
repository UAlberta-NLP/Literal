import argparse
import difflib
import json
from pathlib import Path

NT_START_LINE = 26281

TARGUM_REL_PATHS = {
    "CEV": "corpus/biblegateway.com/eng/Contemporary-English-Version-CEV-Bible.jsonl",
    "GNT": "corpus/biblestudytools.com/eng/gnt.jsonl",
    "KJV": "corpus/biblestudytools.com/eng/kjv.jsonl",
    "NCV": "corpus/biblestudytools.com/eng/ncv.jsonl",
    "NIV": "corpus/biblestudytools.com/eng/niv.jsonl",
    "NLT": "corpus/biblestudytools.com/eng/nlt.jsonl",
    "ASV": "corpus/biblestudytools.com/eng/asv.jsonl",
    "BBE": "corpus/biblestudytools.com/eng/bbe.jsonl",
    # "CPDV": "corpus/biblehub.com/eng/cpdv.jsonl",
    "WEB": "corpus/biblestudytools.com/eng/web.jsonl",
    "NET": "corpus/biblegateway.com/eng/New-English-Translation-NET-Bible.jsonl",
    "GW": "corpus/biblestudytools.com/eng/gw.jsonl",
    "ESV": "corpus/biblestudytools.com/eng/esv.jsonl",
    "HCSB": "corpus/biblegateway.com/eng/Holman-Christian-Standard-Bible-HCSB.jsonl",
    "NASB": "corpus/biblestudytools.com/eng/nas.jsonl",
    "NKJV": "corpus/biblestudytools.com/eng/nkjv.jsonl",
    # "PHILLIPS": "corpus/biblegateway.com/eng/JB-Phillips-New-Testament.jsonl",
    "RSV": "corpus/biblestudytools.com/eng/rsv.jsonl",
    "MESSAGE": "corpus/biblestudytools.com/eng/msg.jsonl",
}

JHU_REL_PATHS = {
    "GRE_CRIT": "grc-x-bible-wescotthortVAR1-v1.txt",
    "GRE_MAJO": "grc-x-bible-byzantine-v1.txt",
    "GRE_RECE": "grc-x-bible-textusreceptusVAR1-v1.txt",
}

INT_LOCATIONS = {
    # "INT_ENG": [
    #     "STEPBible-Data/Translators Amalgamated OT+NT/TAGNT Act-Rev - Translators Amalgamated Greek NT - STEPBible.org CC-BY.txt",
    #     "STEPBible-Data/Translators Amalgamated OT+NT/TAGNT Mat-Jhn - Translators Amalgamated Greek NT - STEPBible.org CC-BY.txt",
    # ],
    # "INT_GRE": [
    #     "STEPBible-Data/Translators Amalgamated OT+NT/TAGNT Act-Rev - Translators Amalgamated Greek NT - STEPBible.org CC-BY.txt",
    #     "STEPBible-Data/Translators Amalgamated OT+NT/TAGNT Mat-Jhn - Translators Amalgamated Greek NT - STEPBible.org CC-BY.txt",
    # ],
}


def verse_string(obj):
    return f"{obj['book']} {obj['chapter']}:{obj['verse']}"


def cut_pilcrow(text):
    if "¶" not in text:
        return text
    assert text.count("¶") == 1
    return text.split("¶")[0]


def simplify(text):
    text = cut_pilcrow(text)
    return "".join(ch.lower() for ch in text if ch.isalpha())


def find_mapping(path_to_targum, path_to_jhu, search_window=2):
    jhu_corresp = []
    with open(path_to_jhu, "r", encoding="utf8") as f:
        for line_idx, line in enumerate(f):
            stripped = line.strip()
            if line_idx >= NT_START_LINE and len(stripped) > 1:
                jhu_corresp.append((line_idx, stripped))

    tar_corresp = []
    with open(path_to_targum, "r", encoding="utf8") as f:
        for line in f:
            entry = json.loads(line)
            if len(entry["text"]) > 1:
                tar_corresp.append((verse_string(entry), entry["text"]))

    mapping_results = []
    jhu_search_start = 0

    for tar_verse, tar_text in tar_corresp:
        best_score = -1.0
        best_jhu_match = None
        best_jhu_pos = jhu_search_start

        search_end = min(len(jhu_corresp), jhu_search_start + search_window)
        simplified_tar = simplify(tar_text)

        for j in range(jhu_search_start, search_end):
            _, jhu_text = jhu_corresp[j]
            score = difflib.SequenceMatcher(None, simplified_tar, simplify(jhu_text)).ratio()
            if score > best_score:
                best_score = score
                best_jhu_match = jhu_corresp[j]
                best_jhu_pos = j

        assert best_jhu_match is not None
        mapping_results.append(
            {
                "tar_verse": tar_verse,
                "jhu_index": best_jhu_match[0],
                "similarity": best_score,
                "tar_text": tar_text,
                "jhu_text": best_jhu_match[1],
            }
        )
        jhu_search_start = best_jhu_pos + 1

    return mapping_results


def no_text_in_round_parentheses(text):
    in_parenth = False
    for ch in text:
        if ch == "(":
            in_parenth = True
        elif ch == ")":
            in_parenth = False
        elif in_parenth and ch.isalpha():
            return False
    return True


def cut_parentheticals(text):
    if not any(ch in text for ch in "<>[]()"):
        return text

    if "(" in text and no_text_in_round_parentheses(text):
        opening, closing = {"<", "[", "("}, {">", "]", ")"}
    else:
        opening, closing = {"<", "["}, {">", "]"}

    ans = []
    in_parenth = False
    for ch in text:
        if ch in opening:
            in_parenth = True
        elif ch in closing:
            in_parenth = False
        elif not in_parenth:
            ans.append(ch)

    return "".join(ans)


def get_jhu_verses(file_addr, mapping_dict):
    verse_set = set()
    verse_texts = {}
    books_seen = set()

    with open(file_addr, "r", encoding="utf8") as inf:
        for line_idx, line in enumerate(inf):
            cleaned = cut_parentheticals(line.strip())
            if len(cleaned) > 2 and cleaned != "BLANK" and line_idx >= NT_START_LINE and line_idx in mapping_dict:
                verse_code = mapping_dict[line_idx]
                verse_set.add(verse_code)
                verse_texts[verse_code] = cleaned
                books_seen.add(verse_code.split()[0])
                assert "¶" not in cleaned

    assert "PHP" in books_seen or "ecumenical" in str(file_addr), f"{file_addr} doesn't have Philippians"
    return verse_set, verse_texts


def get_targum_verses(file_addr):
    verse_set = set()
    verse_texts = {}
    books_seen = set()

    with open(file_addr, "r", encoding="utf8") as f:
        for line in f:
            entry = json.loads(line)
            verse_code = verse_string(entry)
            books_seen.add(entry["book"])
            assert "¶" not in entry["text"]

            cleaned = cut_parentheticals(entry["text"])
            if len(cleaned) > 2:
                assert "( , ; )" not in cleaned, entry["text"]
                verse_set.add(verse_code)
                verse_texts[verse_code] = cleaned

    assert "PHP" in books_seen
    return verse_set, verse_texts


def get_targum_verses_list(file_addr):
    verses = []
    books_seen = set()

    with open(file_addr, "r", encoding="utf8") as f:
        for line in f:
            entry = json.loads(line)
            books_seen.add(entry["book"])
            if len(entry["text"]) > 2:
                verses.append(verse_string(entry))

    assert "PHP" in books_seen
    return verses


def similar_length(texts):
    max_score = 0.0
    for x in texts:
        for y in texts:
            score = abs(len(x) - len(y)) / (len(x) + len(y))
            if score > max_score:
                max_score = score
    return True


def get_book_and_convert(line, valid_books):
    header = line.split("\t")[0]
    parts = header.split(".")
    book = parts[0].split()[1].upper()
    assert book in valid_books, f"{book} not in valid books"
    return f"{book} {parts[1]}:{parts[2]}"


def no_parentheticals(tokens):
    brackets = set("()<>[]")
    return [
        word
        for entry in tokens
        for word in entry.split()
        if not any(ch in word for ch in brackets)
    ]


def get_int_verses(file_addrs, key, valid_books):
    first_after = True
    verse_set = set()
    verse_texts = {}
    curr_verse = None

    for file_addr in file_addrs:
        with open(file_addr, "r", encoding="utf8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not (line.startswith("# ") or (line.startswith("#_Translation") and first_after)):
                    continue

                line = line.replace("¶", "")
                if line.startswith("# "):
                    curr_verse = get_book_and_convert(line, valid_books)
                    verse_set.add(curr_verse)

                if "ENG" in key and first_after and line.startswith("#_Translation"):
                    verse_texts[curr_verse] = " ".join(no_parentheticals(line.split("\t")[1:]))
                elif "GRE" in key and line.startswith("# "):
                    verse_texts[curr_verse] = " ".join(no_parentheticals(line.split("\t")[1:]))
                else:
                    assert "ENG" not in key or not line.startswith("#_Translation"), f"Unexpected line for ENG: {line}"

                first_after = line.startswith("# ")

    return verse_set, verse_texts


def get_row_values(data_by_version, versions, verse):
    row = []
    for version in versions:
        try:
            row.append(data_by_version[version][verse].replace("\t", " ").replace("\n", " "))
        except KeyError:
            row.append(" ")
    return row

KJV_ALIGN_REL_PATH = "corpus/ebible.org/eng/engkjvcpb.jsonl"

def parse_args():
    parser = argparse.ArgumentParser(description="Construct the 7,668-verse parallel NT dataset from Targum and JHU.")
    parser.add_argument(
        "--targum-dir",
        type=Path,
        default=Path("targum-corpus"),
        help="Path to the Targum corpus directory.",
    )
    parser.add_argument(
        "--jhu-dir",
        type=Path,
        default=Path("JHUBC/Bibles"),
        help="Path to the JHU Bible corpus directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset.tsv"),
        help="Output path for the parallel verse corpus TSV.",
    )

    parser.add_argument(
        "--mapping-out",
        type=Path,
        default=Path("find-mapping-out-1.tsv"),
        help="Output path for the Targum-to-JHU line mapping TSV.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Align Targum verse codes to JHU line indices using KJV
    mapping = find_mapping(
        args.targum_dir / KJV_ALIGN_REL_PATH,
        args.jhu_dir / "parallelModernBibles/eng-x-bible-kingjames-v1.modern",
    )
    verse_ind_map = {}
    with open(args.mapping_out, "w", encoding="utf8") as f:
        for entry in mapping:
            if entry["similarity"] < 0.5:
                print(entry)
            f.write(f"{entry['tar_verse']}\t{entry['jhu_index']}\n")
            verse_ind_map[entry["jhu_index"]] = entry["tar_verse"]

    all_verse_sets = []
    all_data = {}

    # 2. Load Greek source texts from JHU
    for jhu_key, rel_path in JHU_REL_PATHS.items():
        verse_set, verse_texts = get_jhu_verses(args.jhu_dir / rel_path, verse_ind_map)
        all_verse_sets.append(verse_set)
        all_data[jhu_key] = verse_texts

    # 3. Load optional interlinear texts
    valid_books = {v.split()[0] for v in verse_ind_map.values()}
    for int_key, paths in INT_LOCATIONS.items():
        verse_set, verse_texts = get_int_verses(paths, int_key, valid_books)
        all_verse_sets.append(verse_set)
        all_data[int_key] = verse_texts

    # 4. Load the 17 English translations from Targum
    targum_paths = {key: args.targum_dir / rel_path for key, rel_path in TARGUM_REL_PATHS.items()}
    for targum_key, path in targum_paths.items():
        verse_set, verse_texts = get_targum_verses(path)
        all_verse_sets.append(verse_set)
        all_data[targum_key] = verse_texts
        print(len(verse_set), path)

    # 5. Intersect verse coverage across all versions and write outputs
    common_verses = set.intersection(*all_verse_sets)
    ordered_verses = [v for v in get_targum_verses_list(targum_paths["MESSAGE"]) if v in common_verses]

    # with open(args.verses_out, "w", encoding="utf8") as f:
    #     for verse in ordered_verses:
    #         f.write(f"{verse}\n")

    version_cols = list(TARGUM_REL_PATHS.keys()) + list(JHU_REL_PATHS.keys()) + list(INT_LOCATIONS.keys())
    with open(args.output, "w", encoding="utf8") as outf:
        outf.write("\t".join(["VERSE CODE"] + version_cols) + "\n")
        for verse in ordered_verses:
            row_vals = get_row_values(all_data, version_cols, verse)
            line = "\t".join([verse] + row_vals)
            assert "( , ; )" not in line
            assert similar_length(row_vals)
            outf.write(line + "\n")

    print(len(common_verses))


if __name__ == "__main__":
    main()