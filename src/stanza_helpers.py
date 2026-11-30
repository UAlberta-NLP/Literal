import pickle
from collections import Counter
from typing import Dict, List

import stanza

# SIMALI = SentenceAligner(model="xlmr", layer=8, token_type="bpe", matching_methods="i")
# FUNCTION_WORDS['zh'] = []

PARSE_CACHE_PATH = "pickles/parse_stuff.pkl"

try:
    with open(PARSE_CACHE_PATH, "rb") as f:
        print("loading parse cache")
        PARSE_CACHE = pickle.load(f)
except FileNotFoundError:
    print("new parse cache!")
    PARSE_CACHE = {}

STANZAMODS = {}

CONTENT_UPOS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}

POS_MAPPING = {
    "NOUN": "n",
    "PROPN": "n",
    "NUM": "n",
    "VERB": "v",
    "AUX": "v",
    "ADJ": "a",
    "ADV": "r",
    "PART": "r",
    "CCONJ": "x",
    "INTJ": "x",
    "SYM": "x",
    "PUNCT": "x",
    "DET": "x",
    "X": "x",
    "SPACE": "x",
    "ADP": "x",
    "SCONJ": "x",
    "PRON": "x",
    ".": "x",
}


def save_parse_cache():
    with open(PARSE_CACHE_PATH, "wb") as f:
        pickle.dump(PARSE_CACHE, f)


def stanza_this(sentence, language):
    if language not in STANZAMODS:
        print(f"--- Loading Stanza model for: {language} ---")
        STANZAMODS[language] = stanza.Pipeline(language)
    return STANZAMODS[language](sentence)


class Token:
    def __init__(self, id, text, lemma, upos, head, deprel, language):
        self.id = id
        self.text = text
        self.lemma = lemma
        self.lang = language
        self.upos = "NOUN" if upos == "PROPN" else upos
        self.head = head  # parent id
        self.deprel = deprel  # dependency relation
        self.children = []  # list of (child_token, deprel_to_child)

    def __repr__(self):
        return f"{self.text}/{self.upos}({self.id})"

    def index(self):
        return self.id - 1


class UDSentence:
    def __init__(self, tokens: List[Dict], language: str):
        self.lang = language
        self.tokens = {
            tok["id"]: Token(
                tok["id"],
                tok["text"],
                tok["lemma"],
                tok["upos"],
                tok["head"],
                dep_label_simple(tok["deprel"]),
                self.lang,
            )
            for tok in tokens
        }
        for tok in self.tokens.values():
            if tok.head != 0:  # root has head=0
                self.tokens[tok.head].children.append((tok, tok.deprel))

    def get(self, index):
        return self.tokens[index + 1]

    def tokenized(self):
        return [tok.text for tok in self.tokens.values()]

    def lemmatized(self):
        return [tok.lemma for tok in self.tokens.values()]

    def tagged(self):
        return [tok.upos for tok in self.tokens.values()]

    def get_arcs(self):
        for token in self.tokens.values():
            if token.head != 0:
                yield (self.tokens[token.head], token)

    def __repr__(self):
        return " ".join(str(tok) for tok in self.tokens.values())

    def is_content_words(self):
        return [tok.upos in CONTENT_UPOS for tok in self.tokens.values()]

    def get_content_words(self):
        return [
            tok
            for tok in self.tokens.values()
            if tok.upos in CONTENT_UPOS and tok.text not in FUNCTION_WORDS[self.lang]
        ]


def stanza_to_json_tokens(doc):
    return [
        {
            "id": w.id,
            "text": w.text,
            "lemma": w.lemma,
            "upos": w.upos,
            "head": w.head,
            "deprel": w.deprel,
        }
        for sent in doc.sentences
        for w in sent.words
    ]


def dep_label_simple(deprel):
    return deprel.split(":")[0]


def clean_path(pathlist):
    return [dep_label_simple(p) for p in pathlist]


def get_path_between_tokens(sent: UDSentence, id1: int, id2: int):
    """Return the dependency path between two 1-based UD token IDs."""

    def ancestors(tok_id):
        if tok_id == 0:
            return [0]
        path = [tok_id]
        current = sent.tokens[tok_id]
        while current.head != 0:
            path.append(current.head)
            current = sent.tokens[current.head]
        return path + [0]

    anc1 = ancestors(id1)
    anc2_set = set(ancestors(id2))
    lca = next((a for a in anc1 if a in anc2_set), 0)

    def path_to_lca(start_id):
        path = []
        if start_id != lca:
            current = sent.tokens[start_id]
            while current.id != lca:
                path.append(current.deprel)
                if current.head == 0:
                    break
                current = sent.tokens[current.head]
        return path

    # path1 goes UP to LCA, path2 comes DOWN (reversed)
    full_path = path_to_lca(id1) + path_to_lca(id2)[::-1]
    return clean_path(full_path)


def arc_type(head: Token, dep: Token):
    assert dep in head.children
    return dep.deprel


def equal_down_to_order(list_a, list_b):
    return list_a == list_b or list_a[::-1] == list_b


def is_nikolaev_arc_convergent(src_sent, src_head, src_tail, tgt_sent, tgt_head, tgt_tail):
    src_path = get_path_between_tokens(src_sent, src_head.index(), src_tail.index())
    tgt_path = get_path_between_tokens(tgt_sent, tgt_head.index(), tgt_tail.index())
    return equal_down_to_order(src_path, tgt_path)


def is_luo_arc_convergent(src_sent, src_head, src_tail, tgt_sent, tgt_head, tgt_tail):
    src_path = get_path_between_tokens(src_sent, src_head.id, src_tail.id)
    tgt_path = get_path_between_tokens(tgt_sent, tgt_head.id, tgt_tail.id)
    pos_match = (src_head.upos == tgt_head.upos) and (src_tail.upos == tgt_tail.upos)
    return pos_match and equal_down_to_order(src_path, tgt_path)


def is_nikolaev_word_convergent(src_tok, tgt_tok):
    return src_tok.upos == tgt_tok.upos


def is_luo_word_convergent(src_tok, tgt_tok):
    if src_tok.upos != tgt_tok.upos or src_tok.deprel != tgt_tok.deprel:
        return False
    src_deprels = Counter(child[1] for child in src_tok.children)
    tgt_deprels = Counter(child[1] for child in tgt_tok.children)
    return src_deprels == tgt_deprels


def dependencify(sentence, language):
    key = f"{sentence}<>{language}"
    if key not in PARSE_CACHE:
        doc = stanza_this(sentence, language)
        PARSE_CACHE[key] = stanza_to_json_tokens(doc)
    return UDSentence(PARSE_CACHE[key], language)


def which_al_word(index, als, side):
    assert side in ("source", "target")
    query_pos, target_pos = (0, 1) if side == "source" else (1, 0)
    relevant_aligns = [w[target_pos] for w in als if w[query_pos] == index]
    assert len(relevant_aligns) < 2
    return relevant_aligns[0] if relevant_aligns else False


def eval_these(sent1, sent2, lang1, lang2):
    nik_aligned_pairs, nik_unaligned_words = [], []
    luo_aligned_pairs, luo_unaligned_words = [], []
    nik_aligned_arcs, nik_unaligned_arcs = [], []
    luo_aligned_arcs, luo_unaligned_arcs = [], []

    word_total = 0
    nik_word_corr = 0
    luo_word_corr = 0
    arc_total = 0
    nik_arc_corr = 0
    luo_arc_corr = 0

    src_sent_obj = dependencify(sent1, lang1)
    tar_sent_obj = dependencify(sent2, lang2)
    alignments = one_to_one_ify_tuples(
        SIMALI.get_word_aligns(src_sent_obj.tokenized(), tar_sent_obj.tokenized())["itermax"]
    )

    def record_word_pair(src_tok, tgt_tok, dedup):
        nonlocal word_total, nik_word_corr, luo_word_corr
        word_total += 1
        pair_str = f"{src_tok.text}({src_tok.upos})-{tgt_tok.text}({tgt_tok.upos})"

        if is_nikolaev_word_convergent(src_tok, tgt_tok):
            nik_word_corr += 1
            if not dedup or pair_str not in nik_aligned_pairs:
                nik_aligned_pairs.append(pair_str)
        elif not dedup or pair_str not in nik_unaligned_words:
            nik_unaligned_words.append(pair_str)

        if is_luo_word_convergent(src_tok, tgt_tok):
            luo_word_corr += 1
            if not dedup or pair_str not in luo_aligned_pairs:
                luo_aligned_pairs.append(pair_str)
        elif not dedup or pair_str not in luo_unaligned_words:
            luo_unaligned_words.append(pair_str)

    # --- Word-level evaluation ---
    for src_tok in src_sent_obj.get_content_words():
        aligned_index = which_al_word(src_tok.index(), alignments, "source")
        if aligned_index is None:
            continue
        tgt_tok = tar_sent_obj.get(aligned_index)
        if tgt_tok.is_content():
            record_word_pair(src_tok, tgt_tok, dedup=False)

    for tgt_tok in tar_sent_obj.get_content_words():
        aligned_index = which_al_word(tgt_tok.index(), alignments, "target")
        if aligned_index is None:
            continue
        src_tok = src_sent_obj.get(aligned_index)
        if src_tok.is_content():
            record_word_pair(src_tok, tgt_tok, dedup=True)

    assert luo_word_corr <= word_total

    # --- Arc-level evaluation ---
    for src_head in src_sent_obj.get_content_words():
        for src_child, src_deprel in src_head.children:
            if not src_child.is_content():
                continue

            head_aligned = which_al_word(src_head.index(), alignments, "source")
            child_aligned = which_al_word(src_child.index(), alignments, "source")
            if head_aligned is None or child_aligned is None:
                continue

            tgt_head = tar_sent_obj.get(head_aligned)
            tgt_child = tar_sent_obj.get(child_aligned)
            if not (tgt_head.is_content() and tgt_child.is_content()):
                continue

            arc_total += 1
            arc_str = f"{src_head.text}-{src_deprel}->{src_child.text} || {tgt_head.text}-{tgt_child.text}"

            if is_nikolaev_arc_convergent(src_sent_obj, src_head, src_child, tar_sent_obj, tgt_head, tgt_child):
                nik_arc_corr += 1
                nik_aligned_arcs.append(arc_str)
            else:
                nik_unaligned_arcs.append(arc_str)

            if is_luo_arc_convergent(src_sent_obj, src_head, src_child, tar_sent_obj, tgt_head, tgt_child):
                luo_arc_corr += 1
                luo_aligned_arcs.append(arc_str)
            else:
                luo_unaligned_arcs.append(arc_str)

            assert luo_arc_corr <= arc_total
            assert nik_arc_corr <= arc_total

    return {
        # "word_total": word_total,
        "nik_al_words": nik_aligned_pairs,
        "nik_unal_words": nik_unaligned_words,
        "luo_al_words": luo_aligned_pairs,
        "luo_unal_words": luo_unaligned_words,
        "nik_al_arcs": nik_aligned_arcs,
        "nik_unal_arcs": nik_unaligned_arcs,
        "luo_al_arcs": luo_aligned_arcs,
        "luo_unal_arcs": luo_unaligned_arcs,
        "nik_word_score": nik_word_corr / word_total if word_total > 0 else 0.0,
        "luo_word_score": luo_word_corr / word_total if word_total > 0 else 0.0,
        # "arc_total": arc_total,
        "nik_arc_score": nik_arc_corr / arc_total if arc_total > 0 else 0.0,
        "luo_arc_score": luo_arc_corr / arc_total if arc_total > 0 else 0.0,
    }


if __name__ == "__main__":
    fr_sent = (
        "Nous nous sentons portés et protégés dans les moments difficiles, "
        "le recul du temps nous fait réaliser combien elle était chef d'orchestre "
        "et nous essayons de rester dans la voie qu'elle nous avait tracée."
    )
    print(
        eval_these(
            fr_sent,
            "we feel we stockpile and protected in the difficult moments , the pull-back of time did we realize how she was head of orchestra and we try to stay in the way that she had we traced .",
            "fr",
            "en",
        )
    )
    print(
        eval_these(
            fr_sent,
            "we feel we stockpiled and protected in the difficult moments , the pull-back of time did we realize how she was head of orchestra and we try to stay in the way that she had we traced .",
            "fr",
            "en",
        )
    )