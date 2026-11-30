import stanza
from typing import List, Dict
import pickle
from collections import Counter

# SIMALI = SentenceAligner(model="xlmr", layer=8, token_type="bpe", matching_methods="i")

try:
    with open("pickles/parse_stuff.pkl", "rb") as f:
        print('loading parse cache')
        PARSE_CACHE = pickle.load(f)
       
except FileNotFoundError:
    print("new parse cache!")
    PARSE_CACHE = {}
    

POS_MAPPING = {'NOUN': 'n', 'PROPN': 'n', 'NUM': 'n', 'VERB': 'v', 'AUX': 'v', 'ADJ': 'a', 
               'ADV': 'r', 'PART': 'r', 'CCONJ': 'x', 'INTJ': 'x', 'SYM': 'x', 'PUNCT': 'x', 
               'DET': 'x', 'X': 'x', 'SPACE': 'x', 'ADP': 'x', 'SCONJ': 'x', 'PRON': 'x', '.': 'x'}

def save_parse_cache():
    with open("pickles/parse_stuff.pkl", "wb") as f:
        pickle.dump(PARSE_CACHE, f)

import stanza

STANZAMODS = {}

def stanza_this(sentence, language):
    # 1. Check if the model is already in our 'cache'
    if language not in STANZAMODS:
        print(f"--- Loading Stanza model for: {language} ---")
        # 2. Load it dynamically
        STANZAMODS[language] = stanza.Pipeline(language)
    
    # 3. Use the cached model
    return STANZAMODS[language](sentence)

# FUNCTION_WORDS = read_function_words('/home/dbasil1/misc/WList.pm')
# FUNCTION_WORDS['zh'] = []

class Token:
    def __init__(self, id, text, lemma, upos, head, deprel, language):
        if upos == 'PROPN':
            upos = 'NOUN'
        self.id = id
        self.text = text
        self.lemma = lemma
        self.lang = language
        self.upos = upos
        self.head = head        # parent id
        self.deprel = deprel    # dependency relation
        self.children = []      # list of (child_token, deprel_to_child)


    def __repr__(self):
        return f"{self.text}/{self.upos}({self.id})"
    
    def __str__(self):
        return f"{self.text}/{self.upos}({self.id})"
    
    def index(self):
        return self.id - 1

class UDSentence:
    def __init__(self, tokens: List[Dict], language: str):
        self.lang = language
        self.tokens = {tok['id']: Token(
            tok['id'], tok['text'], tok['lemma'], tok['upos'],
            tok['head'], dep_label_simple(tok['deprel']), self.lang) for tok in tokens}
        # link children
        for tok in self.tokens.values():
            if tok.head != 0:  # root has head=0
                parent = self.tokens[tok.head]
                parent.children.append((tok, tok.deprel))
    
    def get(self, index):
        return self.tokens[index + 1]
    
    def tokenized(self):
        ans = []
        for tok in self.tokens.values():
            ans.append(tok.text)
        return ans
    
    def get_arcs(self):
        for token in self.tokens.values():
            # Skip the root token since it has no parent (head == 0)
            if token.head != 0:
                head_token = self.tokens[token.head]
                yield (head_token, token)
    
    def lemmatized(self):
        ans = []
        for tok in self.tokens.values():
            ans.append(tok.lemma)
        return ans

    def tagged(self):
        ans = []
        for tok in self.tokens.values():
            ans.append(tok.upos)
        return ans
                
    def __repr__(self):
        return " ".join(str(tok) for tok in self.tokens.values())
    
    def is_content_words(self):
        ans = []

        for guy in self.tokens.values():
            if guy.upos in {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}:
                ans.append(True)
            else:
               
                ans.append(False)

        assert len(ans) == len(self.tokens.values())
        return ans
    
    def get_content_words(self):
        return [tok for tok in self.tokens.values() 
                if (tok.upos in {"NOUN", "VERB", "ADJ", "ADV", "PROPN"} and tok.text not in FUNCTION_WORDS[self.lang])]
            


def stanza_to_json_tokens(doc):
    return [
        {
            "id": w.id,
            "text": w.text,
            "lemma": w.lemma,
            "upos": w.upos,
            "head": w.head,
            "deprel": w.deprel
        }
        for sent in doc.sentences
        for w in sent.words
    ]

def dep_label_simple(deprel):
    return deprel.split(":")[0]

def clean_path(pathlist):
    return [dep_label_simple(p) for p in pathlist]

def get_path_between_tokens(sent: 'UDSentence', id1: int, id2: int):
    """
    Returns the dependency path between two tokens. 
    id1 and id2 are 1-based UD IDs.
    """
    
    def ancestors(tok_id):
        # We start with the ID. If it's 0 (root), path is just [0]
        if tok_id == 0: return [0]
        path = [tok_id]
        current = sent.tokens[tok_id] # Direct access, no +1
        while current.head != 0:
            path.append(current.head)
            current = sent.tokens[current.head] # Use the head ID directly
        return path + [0]

    anc1 = ancestors(id1)
    anc2 = ancestors(id2)

    # Find Lowest Common Ancestor
    anc2_set = set(anc2)
    lca = next((a for a in anc1 if a in anc2_set), 0)

    # Traverse from id1 up to LCA
    path1 = []
    if id1 != lca:
        current = sent.tokens[id1]
        while current.id != lca:
            path1.append(current.deprel)
            if current.head == 0: break
            current = sent.tokens[current.head]

    # Traverse from id2 up to LCA
    path2 = []
    if id2 != lca:
        current = sent.tokens[id2]
        while current.id != lca:
            path2.append(current.deprel)
            if current.head == 0: break
            current = sent.tokens[current.head]

    # path1 goes UP, path2 comes DOWN (reversed)
    full_path = path1 + path2[::-1]

    return clean_path(full_path)


def arc_type(head: Token, dep: Token):
    assert dep in head.children 
    return dep.deprel

def equal_down_to_order(list_a, list_b):
    return list_a == list_b or list_a[::-1] == list_b

def is_nikolaev_arc_convergent(src_sent, src_head, src_tail, tgt_sent, tgt_head, tgt_tail):
    src_path = get_path_between_tokens(src_sent, src_head.index(), src_tail.index())
    tgt_path = get_path_between_tokens(tgt_sent, tgt_head.index(), tgt_tail.index())
 
    if equal_down_to_order(src_path, tgt_path):
        return True
    return False

def is_luo_arc_convergent(src_sent, src_head, src_tail, tgt_sent, tgt_head, tgt_tail):
    src_path = get_path_between_tokens(src_sent, src_head.id, src_tail.id)
    tgt_path = get_path_between_tokens(tgt_sent, tgt_head.id, tgt_tail.id)
  
    # Directly compare head and tail POS to avoid false positives on swapped tags
    pos_match = (src_head.upos == tgt_head.upos) and (src_tail.upos == tgt_tail.upos)
    
    return pos_match and equal_down_to_order(src_path, tgt_path)
   

def is_nikolaev_word_convergent(src_tok, tgt_tok):
    return src_tok.upos == tgt_tok.upos

def is_luo_word_convergent(src_tok, tgt_tok):
    # POS and parent dependency must match

    if src_tok.upos != tgt_tok.upos or src_tok.deprel != tgt_tok.deprel:
        return False

    # Compare children dependency types using Counter to account for duplicates 
    # (e.g., multiple 'amod' children) while ignoring order
    src_deprels = Counter([child[1] for child in src_tok.children])
    tgt_deprels = Counter([child[1] for child in tgt_tok.children])
    
    return src_deprels == tgt_deprels


def dependencify(sentence, language):
    key = sentence + '<>' + language
    if key not in PARSE_CACHE:
        doc = stanza_this(sentence, language)
       
        tokens_json = stanza_to_json_tokens(doc)
        PARSE_CACHE[key] = tokens_json
    
    return UDSentence(PARSE_CACHE[key], language)

def which_al_word(index, als, side):
    assert side == 'source' or side == 'target'
    if side == 'source':
        relevant_aligns = [w for w in als if w[0] == index]
        assert len(relevant_aligns) < 2
        if len(relevant_aligns) == 0:
            return False
        return relevant_aligns[0][1]
    else:
        relevant_aligns = [w for w in als if w[1] == index]
        assert len(relevant_aligns) < 2
        if len(relevant_aligns) == 0:
            return False
        return relevant_aligns[0][0]

def eval_these(sent1, sent2, lang1, lang2):
    nik_aligned_pairs, nik_unaligned_words = [],  []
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
    src_toks = src_sent_obj.tokenized()
    tar_toks = tar_sent_obj.tokenized()

    alignments = one_to_one_ify_tuples(
        SIMALI.get_word_aligns(src_toks, tar_toks)['itermax']
    )

    # --- Word-level evaluation ---
    for src_tok in src_sent_obj.get_content_words():
        aligned_index = which_al_word(src_tok.index(), alignments, 'source')
        if aligned_index is None:
            continue
        tgt_tok = tar_sent_obj.get(aligned_index)

        if not tgt_tok.is_content():
            continue
        pair_str = f"{src_tok.text}({src_tok.upos})-{tgt_tok.text}({tgt_tok.upos})"
        word_total += 1
        if is_nikolaev_word_convergent(src_tok, tgt_tok):
            nik_word_corr += 1
            nik_aligned_pairs.append(pair_str)
        else:
            nik_unaligned_words.append(pair_str)
        if is_luo_word_convergent(src_tok, tgt_tok):
            luo_word_corr += 1
            luo_aligned_pairs.append(pair_str)
        else:
            luo_unaligned_words.append(pair_str)
    for tgt_tok in tar_sent_obj.get_content_words():
        aligned_index = which_al_word(tgt_tok.index(), alignments, 'target')
        if aligned_index is None:
            continue
        src_tok = src_sent_obj.get(aligned_index)
        if not src_tok.is_content():
            continue

        word_total += 1
        pair_str = f"{src_tok.text}({src_tok.upos})-{tgt_tok.text}({tgt_tok.upos})"
        if is_nikolaev_word_convergent(src_tok, tgt_tok):
            nik_word_corr += 1
            if pair_str not in nik_aligned_pairs:
                nik_aligned_pairs.append(pair_str)
        else:
            if pair_str not in nik_unaligned_words:
                nik_unaligned_words.append(pair_str)
        if is_luo_word_convergent(src_tok, tgt_tok):
            luo_word_corr += 1
            if pair_str not in luo_aligned_pairs:
                luo_aligned_pairs.append(pair_str)
        else:
            if pair_str not in luo_unaligned_words:
                luo_unaligned_words.append(pair_str)
    assert luo_word_corr <= word_total
    assert luo_word_corr <= word_total
    # --- Arc-level evaluation ---
    for src_head in src_sent_obj.get_content_words():
        for (src_child, src_deprel) in src_head.children:
            if not src_child.is_content():
                continue

            head_aligned = which_al_word(src_head.index(), alignments, 'source')
            child_aligned = which_al_word(src_child.index(), alignments, 'source')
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
    print(eval_these("Nous nous sentons portés et protégés dans les moments difficiles, le recul du temps nous fait réaliser combien elle était chef d'orchestre et nous essayons de rester dans la voie qu'elle nous avait tracée.",
                     "we feel we stockpile and protected in the difficult moments , the pull-back of time did we realize how she was head of orchestra and we try to stay in the way that she had we traced .",
                     'fr', 'en'))
    
    print(eval_these("Nous nous sentons portés et protégés dans les moments difficiles, le recul du temps nous fait réaliser combien elle était chef d'orchestre et nous essayons de rester dans la voie qu'elle nous avait tracée.",
                     "we feel we stockpiled and protected in the difficult moments , the pull-back of time did we realize how she was head of orchestra and we try to stay in the way that she had we traced .",
                     'fr', 'en'))
    

   
    