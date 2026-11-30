from .stanza_helpers import stanza_this, dependencify, is_luo_word_convergent, is_nikolaev_word_convergent, is_luo_arc_convergent, is_nikolaev_arc_convergent, save_parse_cache
import src.utils as utils
from functools import lru_cache
import itertools
from cltk.stops.grc import STOPS

def read_function_words(file):
        engans = set()
        with open(file, mode='r', encoding='utf-8') as reader:
            for a, line in enumerate(reader):
                if a > 3:
                    if len(line.split()) < 1:
                        break
                    word = line.split()[0].strip()
                    engans.add(word.replace('"', ''))
        engans.add("'s")
        for guy in ['.', ",", "'", '"', ';', '!', '?', ':']:
            engans.add(guy)
        return engans

def read_alignments_raunak(source_words, target_words, aligns):
    aligned_positions = []

    
    temp_aligned_positions = []
    source_length = len(source_words)

       
    target_length = len(target_words)
    if source_length == 0 or target_length == 0:
        pass
    else:
        temp_aligned_positions = [
            (
                (int(y[0]) + 1) / source_length,
                (int(y[1]) + 1) / target_length,
            )
            for y in aligns
            ]
    aligned_positions.append(temp_aligned_positions)

    assert len(aligned_positions) == 1

    return aligned_positions[0]

def non_monotonicity_score_raunak(p):
    scores = []
    
    if len(p) == 0:
            return 1
    n_pos = len(p)
  
    abs_diff = sum([abs(num[0] - num[1]) for num in p])
    scores.append((abs_diff / n_pos))

    assert len(scores) == 1

    return scores[0]


def tmt(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, _, __, outwriting=False):
    
    src = utils.make_tokens(source_sent, source_lang)
    tgt = utils.make_tokens(target_sent, target_lang)
    
    src_toks = [a['text'] for a in src]
    tgt_toks = [a['text'] for a in tgt]
    
    src_lems = [a['lemma'] for a in src]
    tgt_lems = [a['lemma'] for a in tgt]
    
    aligns = utils.avg_if_multi(utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args))
    
    aligned_poses = read_alignments_raunak(src_toks, tgt_toks, aligns)

   
    nmt_score = non_monotonicity_score_raunak(aligned_poses)

    assert 0 <= nmt_score <= 1

    tmt_score = 1 - nmt_score
   
    return tmt_score
   
def asw(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, _, __, outwriting=False):
    
    src = utils.make_tokens(source_sent, source_lang)
    tgt = utils.make_tokens(target_sent, target_lang)
    
    src_toks = [a['text'] for a in src]
    tgt_toks = [a['text'] for a in tgt]
    
    src_lems = [a['lemma'] for a in src]
    tgt_lems = [a['lemma'] for a in tgt]
    
    aligns = utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args)
    
    valid, total = 0, 0
    
    for src_token in src:
       
        index = src_token['index']
        
        for align in aligns:
            if align[0] == index:
                valid += 1
                break
            
        total += 1
                
    if total == 0:
        return 0
    
    score = valid / total
    
    assert 0 <= score <= 1
    
    return score


def length_char_baseline(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting=False):
    
    return 1 - abs(len(source_sent) - len(target_sent)) / len(source_sent)

def length_word_baseline(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting=False):
    
    return 1 - abs(len(source_sent.split()) - len(target_sent.split())) / len(source_sent.split())


def nac(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, align_info, _, __, wri=False):
    return arc_convergence (source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, is_nikolaev_arc_convergent, ali, align_info, wri)

def lac(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, align_info, _, __, wri=False):
    return arc_convergence (source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, is_luo_arc_convergent, ali, align_info, wri)

def arc_convergence(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, div_func, ali, al_args, outwriting):
    
    # TODO Check this in the paper
    
    src_sent_obj = dependencify(source_sent, source_lang)
    tgt_sent_obj = dependencify(target_sent, target_lang)
    
    src_toks = src_sent_obj.tokenized()
    tgt_toks = tgt_sent_obj.tokenized()
    
    src_lems = src_sent_obj.lemmatized()
    tgt_lems = tgt_sent_obj.lemmatized()

    src_poses = src_sent_obj.tagged()
    tgt_poses = tgt_sent_obj.tagged()
            
    aligns = utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args)
    
    valid, total = 0, 0

    align_dict = {}

    for a in aligns:
        if isinstance(a[0], list) and str(a[0]) not in align_dict:
            align_dict[str(a[0])] = a[1]
        elif a[0] not in align_dict:
            align_dict[a[0]] = a[1]

    content_arcs = []

    unaligned_arcs = []
    function_arcs = []
    for src_head, src_tail in src_sent_obj.get_arcs():
        
        # Check if both the head and the tail of the arc are aligned to something in the target
        if src_head.index() in align_dict and src_tail.index() in align_dict:
            
            tgt_head_id = align_dict[src_head.index()]
            tgt_tail_id = align_dict[src_tail.index()]
            
            # Reconstruct the alignment tuples for your content word checker
            head_align = (src_head.index(), tgt_head_id)
            tail_align = (src_tail.index(), tgt_tail_id)
            
            # Check if both aligned pairs are content words
            head_is_content = between_content_words(head_align, src_poses, tgt_poses, src_toks, tgt_toks, source_lang, target_lang)
            tail_is_content = between_content_words(tail_align, src_poses, tgt_poses, src_toks, tgt_toks, source_lang, target_lang)
            
            
            if head_is_content and tail_is_content:
                
                tgt_head = tgt_sent_obj.get(tgt_head_id)
                tgt_tail = tgt_sent_obj.get(tgt_tail_id)
                

                # Evaluate divergence/convergence
                if div_func(src_sent_obj, src_head, src_tail, tgt_sent_obj, tgt_head, tgt_tail):
                    valid += 1
                total += 1
                content_arcs.append((src_head, src_tail))
            else:
                function_arcs.append((src_head, src_tail))
        else:
            unaligned_arcs.append((src_head, src_tail))
    
    if total == 0:
        return 0
    
    
    return (valid / total)

ENGLISH_FUNCTION_WORDS = read_function_words('res/WList.pm')

GREEK_FUNCTION_WORDS = set([x for x in list(STOPS)])

GREEK_FW_NORM = set([utils.normalize_greek(x) for x in list(STOPS)])


def is_content_word(tok, lem, lang):
    
    if lang == 'en':
        if tok in ENGLISH_FUNCTION_WORDS or lem in ENGLISH_FUNCTION_WORDS:
            return False
        else:
            return True
    elif lang == 'grc':
        if tok in GREEK_FUNCTION_WORDS or lem in GREEK_FUNCTION_WORDS:
           
            return False
        elif utils.normalize_greek(tok) in GREEK_FW_NORM or utils.normalize_greek(lem) in GREEK_FW_NORM:
          
            return False
        else:
            return True
    assert False

def between_content_words(a, src_l, tgt_l, src_t, tgt_t, src_lang, tgt_lang):
    
    if is_content_word(src_t[a[0]], src_l[a[0]], src_lang) and is_content_word(tgt_t[a[1]], tgt_l[a[1]], tgt_lang):
        return True
    
    return False

def lwc(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, align_info, _, __, outwriting=False):
    return word_divergence(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, is_luo_word_convergent, ali, align_info, outwriting)

def nwc(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, align_info, _, __, outwriting=False):
    return word_divergence(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, is_nikolaev_word_convergent, ali, align_info, outwriting)

printed_sentences = set()

def word_divergence(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, div_func, ali, al_args, outwriting):
    # TODO Check this in the paper
    src_sent_obj = dependencify(source_sent, source_lang)
    tar_sent_obj = dependencify(target_sent, target_lang)
    
    src_toks = src_sent_obj.tokenized()
    tgt_toks = tar_sent_obj.tokenized()
    
    if 'Jesus' in source_sent:
        assert source_lang == 'en'
    
    src_lems = src_sent_obj.lemmatized()
    tgt_lems = tar_sent_obj.lemmatized()

    src_poses = src_sent_obj.tagged()
    tgt_poses = tar_sent_obj.tagged()
            
    aligns = utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args)

    valid, total = 0, 0

    for align in aligns:
        if between_content_words(align, src_poses, tgt_poses, src_toks, tgt_toks, source_lang, target_lang):
            
            # 1. Normalize both sides to lists (handles int, list, or a mix of both)
            src_indices = align[0] if isinstance(align[0], list) else [align[0]]
            tgt_indices = align[1] if isinstance(align[1], list) else [align[1]]
            
            is_divergent = False
            final_pair_str = ""
            
            # 2. Cross-reference all combinations in the alignment block
            for s_idx, t_idx in itertools.product(src_indices, tgt_indices):
                src_side_word = src_sent_obj.get(s_idx)
                tgt_side_word = tar_sent_obj.get(t_idx)
                
                pair_str = f"{src_side_word.text}({src_side_word.upos})-{tgt_side_word.text}({tgt_side_word.upos})"
                
                # Store the first pair evaluated as a fallback for '0' logs
                if not final_pair_str:
                    final_pair_str = pair_str 
                    
                if div_func(src_side_word, tgt_side_word):
                    is_divergent = True
                    final_pair_str = pair_str # Use the specific pair that triggered True
                    break
            
            # 3. Log and evaluate exactly once per alignment
            if is_divergent:
                
                valid += 1
           
            total += 1
       
    if total == 0:
        return 0
    
    return valid / total