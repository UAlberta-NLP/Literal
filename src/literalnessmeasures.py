import argparse
import unicodedata
import os
import sys
from collections import Counter
from nltk.corpus import wordnet as wn
import src.utils as utils
import random
import csv
from .align_utils import DBAligner, convert_quad_to_tuple, transliterate
import pickle
from collections import defaultdict
import itertools
import random
from functools import lru_cache


def random_if_multi(alignments):
    # Create a copy and shuffle it so our selections are random
    shuffled = alignments.copy()
    random.shuffle(shuffled)
    
    seen_sources = set()
    seen_targets = set()
    result = []
    
    for src, tgt in shuffled:
        # If neither the source nor the target has been claimed yet, keep it
        if src not in seen_sources and tgt not in seen_targets:
            result.append((src, tgt))
            seen_sources.add(src)
            seen_targets.add(tgt)
            
    return result

def group_multi(alignments):
    # Build an adjacency list. We tag nodes as 'src' or 'tgt' to prevent 
    # collisions if a source and target happen to be the same integer.
    adj = defaultdict(list)
    for u, v in alignments:
        adj[('src', u)].append(('tgt', v))
        adj[('tgt', v)].append(('src', u))
        
    visited = set()
    grouped = []
    
    # Iterate through all alignments to find connected clusters
    for u, _ in alignments:
        src_node = ('src', u)
        
        if src_node in visited:
            continue  # Already processed in a previous cluster
            
        # Use a stack for Depth-First Search (DFS) to find all connected items
        stack = [src_node]
        comp_srcs = []
        comp_tgts = []
        
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                
                # Separate the current node into our source and target lists
                if node[0] == 'src':
                    comp_srcs.append(node[1])
                else:
                    comp_tgts.append(node[1])
                    
                # Add all connected neighbors to the stack
                for neighbor in adj[node]:
                    if neighbor not in visited:
                        stack.append(neighbor)
                        
        # Format the output for this cluster:
        # Keep as a single integer if length is 1, otherwise sort into a list
        res_src = comp_srcs[0] if len(comp_srcs) == 1 else sorted(comp_srcs)
        res_tgt = comp_tgts[0] if len(comp_tgts) == 1 else sorted(comp_tgts)
        
        grouped.append((res_src, res_tgt))
        
    return grouped


def precompute_alignment(a):
    """
    Converts alignment pairs into O(1) lookup dictionaries.
    Run this ONCE per sentence/alignment block.
    """
    src_to_tgt = defaultdict(set)
    tgt_to_src = defaultdict(set)
    
    for pair in a:
        # Normalize to lists so we don't need isinstance checks later
        srcs = pair[0] if isinstance(pair[0], list) else [pair[0]]
        tgts = pair[1] if isinstance(pair[1], list) else [pair[1]]
        
        # Map every source index directly to its target indices (and vice versa)
        for s_idx in srcs:
            for t_idx in tgts:
                src_to_tgt[s_idx].add(t_idx)
                tgt_to_src[t_idx].add(s_idx)
                
    return src_to_tgt, tgt_to_src

        

DICTIONARIES = {}
        
def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ExpandNet output against gold standard.")
    parser.add_argument("--tgt_file", help="Path to the target file.", default='/local/storage2/dbasil/recreating/test/test.tc.fixed.es')
    parser.add_argument("--src_file", help="Path to the source file.", default='/local/storage2/dbasil/recreating/test/test.tc.en')
    parser.add_argument("--dictionary_file", help="Path to the dictionary output file.", default='/home/dbasil1/ExpandNet/res/dicts/wikpan-en-es.tsv')
    
    parser.add_argument("--out_file", help="Path to the wsd output file.", default='literalness_new_measure.tsv')
    
    parser.add_argument("--src_lang", help="Source Language", default='en')
    parser.add_argument("--tgt_lang", help="Target Language", default='es')
   
    return parser.parse_args()

POS_MAPPING = {'NOUN': 'n', 'PROPN': 'n', 'NUM': 'n', 'VERB': 'v', 'AUX': 'v', 'ADJ': 'a', 
               'ADV': 'r', 'PART': 'r', 'CCONJ': 'x', 'INTJ': 'x', 'SYM': 'x', 'PUNCT': 'x', 
               'DET': 'x', 'X': 'x', 'SPACE': 'x', 'ADP': 'x', 'SCONJ': 'x', 'PRON': 'x', '.': 'x'}


def clean_dict_word(word, language, j_c, args):
   
        if language in ['el', 'grc']:
            regular_text = utils.normalize_greek(word.replace(' ', j_c).replace('_', j_c))
        else:
            regular_text = word.replace(' ', j_c).replace('_', j_c)

        if args['cognate_dictionary']:
            if j_c not in regular_text:
                return regular_text
            else:
                
                return j_c.join([x[:3] for x in regular_text.split(j_c)])
        else:
            return regular_text

def load_dict(filepaths, sjc, tjc, s_l, t_l, args):
    """Load multiple TSV files into a dict: {english_word: set(french_words)}.
    All spaces are normalized to underscores.
    """
    dict_ = {}
    for filepath in filepaths:
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
            for row in reader:
                if len(row) < 2:
                    print(f"Warning: Line has fewer than 2 columns.")
                    continue
                eng_word = clean_dict_word(row[0].strip(), s_l, sjc, args)
                fr_words = set(clean_dict_word(word, t_l, tjc, args) for word in row[1].split())
                if eng_word in dict_:
                    dict_[eng_word].update(fr_words)  # Merge sets if key exists
                else:
                    dict_[eng_word] = fr_words
   
    return dict_

def cognates(a, b):
   
    return a[:3] == b[:3]

@lru_cache(maxsize=None)
def get_derivational_relations_for_word(word):
    synsets = wn.synsets(word)

    s = set()
    
    s.add(word)
    
    for synset in synsets:
       
        lemmas = synset.lemmas() # type: ignore
        for lemma in lemmas:
            if word == lemma.name():
              
                forms = lemma.derivationally_related_forms()
                for form in forms:
                    name = form.name()
                    s.add(name)    

    return list(s)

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

@lru_cache(maxsize=10000)
def single_word_lemma(w):
    _, lems, _ = utils.tokenize_lemmatize_tag(w, 'en')
    # print("W IS", w)
    # print(lems)
    return lems[0]

def get_llm_baseline_score(ind, ver, src, tgt):
    folder = './direct_literal_17_results'
    addr = None
    
    for fname in os.listdir(folder):
        if ver in fname:
            addr = os.path.join(folder, fname)
            break
        else:
            print(ver, 'not in', fname)

    a = 0

    if addr is None:
        raise FileNotFoundError(f"No file containing '{ver}' found in {folder}")
    
    with open(addr, 'r', encoding='utf8') as inf:
        lines = inf.readlines()
    # print(lines[:5]) 

    
    for line in lines:
        
        code, en_text, gr_text, _, lit = line.strip().split('\t')
       
    
        if a == ind and code.replace(' ', '') != 'VERSECODE':
            assert src == gr_text
            assert tgt == en_text
            assert str(lit) in ['True', 'False']
           
            return int(str(lit) == 'True')
        if code.replace(' ', '') != 'VERSECODE':
            a += 1
    assert False

def simplify(mystr):
    return mystr.replace('/', '').replace(' ', '').replace('\\', '').lower()

_DIR_CACHE = None
_FILE_CACHE = {}

def get_ent_score(ind, ver, src, tgt):
    global _DIR_CACHE, _FILE_CACHE
    
    folder = './llms/res/results/entail'
    # TODO add a warning here if it doesn't work saying that you need to run entailment according to those instructions.
    addr = None
    
    # 1. Cache the directory listing once
    if _DIR_CACHE is None:
        _DIR_CACHE = os.listdir(folder)
    
    # Helper for exact token sequence matching (handles underscores & boundaries)
    def is_exact_ver_match(fname):
        if not fname.endswith('.tsv'):
            return False
        stem_parts = fname[:-4].split('_')
        ver_parts = ver.split('_')
        n_v, n_s = len(ver_parts), len(stem_parts)
        return any(stem_parts[i:i + n_v] == ver_parts for i in range(n_s - n_v + 1))

    # 1. Match exact TSV name and enforce POL rules
    for fname in _DIR_CACHE:
        if is_exact_ver_match(fname):
            if (('POL' in fname and 'POL' in ver) or ('POL' not in fname and 'POL' not in ver)):
                addr = os.path.join(folder, fname)
                break
    
    # 2. Fallback for GRE / POL variants
    if addr is None:
        for fname in _DIR_CACHE:
            if is_exact_ver_match(fname):
                if ('GRE' in fname or ('POL' in ver and 'POL' in fname)):
                    addr = os.path.join(folder, fname)
                    break

    if addr is None:
        print("\n\n", file=sys.stderr)
        print(f"No file containing '{ver}' found in {folder}", file=sys.stderr)
        print("\n\n", file=sys.stderr)
        return 0
    
    # 2. Cache the parsed file contents once per file
    if addr not in _FILE_CACHE:
        valid_lines = []
        with open(addr, 'r', encoding='utf8') as inf:
            for line in inf:
                if not line.strip():
                    continue
                parts = line.strip().split('\t')
                
                # Filter out VERSECODE lines before saving to cache
                if parts[0].replace(' ', '') == 'VERSECODE':
                    continue
                    
                valid_lines.append(parts)
        _FILE_CACHE[addr] = valid_lines

    # 3. Instant O(1) lookup from the cache
    cached_file = _FILE_CACHE[addr]
    
    if ind >= len(cached_file):
        assert False, f"Index {ind} out of bounds for file {addr}"
        
    parts = cached_file[ind]
    _, en_text, gr_text, _, gr_ent, _, en_ent = parts[:7]
    en_ent = en_ent.strip()
    
    # print(addr)
    
    assert simplify(src) == simplify(gr_text) or simplify(src) == simplify(en_text), str(src) + ' is not ' + str(gr_text) + ' by ' + str(addr) + ' ver is ' + str(ver) 
    assert simplify(tgt) == simplify(en_text) or simplify(tgt) == simplify(gr_text), str(tgt)  + ' is not ' + str(en_text)
    assert str(gr_ent) in ['True', 'False']
    assert str(en_ent) in ['True', 'False']
    
    if str(en_ent) == 'True' and str(gr_ent) == 'True':
        return 1
    elif str(gr_ent) == 'True':
        return 0.7
    elif str(en_ent) == 'True':
        return 0.3
    else:
        return 0

def ent(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting, version):
    ent_score = get_ent_score(index, version, source_sent, target_sent)
    
    return ent_score

def entbin(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting, version):
    ent_score = get_ent_score(index, version, source_sent, target_sent)

    if ent_score < 1:
        return 0
    else:
        return 1

def composite(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting, version):

    # if 'και εαν ιχθυν αιτηση μη οφιν επιδωσει αυτω' == source_sent or 'η και ιχθυν αιτησει μη οφιν επιδωσει αυτω' == source_sent:
    #     print(source_sent)
    # else:
    #     return -1
    cm_score = get_literalness_cm_easy(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting)
    mono_score = get_literalness_mono(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting)
   
    # print(cm_score, target_sent)
    
   
    ent_score = get_ent_score(index, version, source_sent, target_sent)
    # llm_score = get_llm_baseline_score(index, version, source_sent, target_sent)

    

 
    info = [cm_score, mono_score, ent_score, source_sent, target_sent]

    assert 0 <= cm_score <= 1
    assert isinstance(mono_score, str) or 0 <= mono_score <= 1 
    assert 0 <= ent_score <= 1

    # print("THIS ONE NONLIT INFO\t", index, '\t', version, '\t', '\t'.join([str(a) for a in info]))
    

    if isinstance(mono_score, str):
        ans = utils.mean([cm_score, ent_score])
    else:
        ans = utils.mean([cm_score, mono_score, ent_score])
   
    return ans


def get_literalness_cm_easy(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting=False):
    '''A variant of CM that doesn't actually require synonymy, it just assumes any aligned words are synonyms or are close enough.'''
      
    src = utils.make_tokens(source_sent, source_lang)
    tgt = utils.make_tokens(target_sent, target_lang)

   
    
    src_toks = [a['text'] for a in src]
    tgt_toks = [a['text'] for a in tgt]
    
    src_lems = [a['lemma'] for a in src]
    tgt_lems = [a['lemma'] for a in tgt]

    source_sent_with_poses = source_sent
    target_sent_with_poses = target_sent
    
   
    aligns = utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args)
   
    

    src_to_tgt, tgt_to_src = precompute_alignment(aligns)
    
    valid, total = 0, 0
    
    # Process Source Tokens
    for src_token in src:
          if src_token['is_content'] and is_content_by_align(src_token, aligns, src, tgt, source_lang, target_lang):
            if len(get_alignment(src_token, tgt, src_to_tgt, tgt_to_src)) > 0:
                links = get_alignment(src_token, tgt, src_to_tgt, tgt_to_src)[0]['text']
            else:
                links = False
            
            total += 1
            
            # alignment = aligned_to(valid_aligns, src_token, tgt, 'src')
            
            if links:
            
                valid += 1
                # print("MATCHED:", src_token['text'])
                if outwriting:
                    outf.write('\t'.join(['CM', str(index), src_token['text'], links, aligned_to(aligns, src_token, tgt, 'src'), source_sent_with_poses, target_sent_with_poses]) + '\n')
                    
            else:
                # print("UNMATCHED:", src_token['text'])
                if outwriting:
                    outf.write('\t'.join(['CM', str(index), src_token['text'], links, aligned_to(aligns, src_token, tgt, 'src'), source_sent_with_poses, target_sent_with_poses]) + '\n')
         
 
    # Process Target Tokens

    if not source_only:
        for tgt_token in tgt:
          if tgt_token['is_content'] and is_content_by_align(tgt_token, aligns, src, tgt, source_lang, target_lang):


            if len(get_alignment(src, tgt_token, src_to_tgt, tgt_to_src)) > 0:
                links = get_alignment(src, tgt_token, src_to_tgt, tgt_to_src)[0]['text']
            else:
                links = False

            total += 1
           
            # alignment = aligned_to(valid_aligns, tgt_token, src, 'tar')
            
            if links:
                valid += 1
                # print("MATCHED:", tgt_token['text'])
                if outwriting:
                    outf.write('\t'.join(['CM', str(index), tgt_token['text'], links, aligned_to(aligns, tgt_token, src, 'tar'), source_sent_with_poses, target_sent_with_poses]) + '\n')
            else:
                # print("UNMATCHED:", tgt_token['text'])
                if outwriting:
                    outf.write('\t'.join(['CM', str(index), tgt_token['text'], links, aligned_to(aligns, tgt_token, src, 'tar'), source_sent_with_poses, target_sent_with_poses]) + '\n')
                
               
    if total == 0:
        return 0

    assert 0 <= valid / total <= 1
    return valid / total

def get_literalness_cm(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting=False):

      
    src = utils.make_tokens(source_sent, source_lang)
    tgt = utils.make_tokens(target_sent, target_lang)

   
    
    src_toks = [a['text'] for a in src]
    tgt_toks = [a['text'] for a in tgt]
    
    src_lems = [a['lemma'] for a in src]
    tgt_lems = [a['lemma'] for a in tgt]

    source_sent_with_poses = source_sent
    target_sent_with_poses = target_sent
    
   
    aligns = utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args)
   
    valid_aligns = validate_alignments_by_dict(aligns.copy(), src, tgt, dict_path, d_key, (source_lang, target_lang), al_args)

    val_src_to_tgt, val_tgt_to_src = precompute_alignment(valid_aligns)

    inval_src_to_tgt, inval_tgt_to_src = precompute_alignment(aligns.copy())
    
    valid, total = 0, 0
    
    # Process Source Tokens
    for src_token in src:
          if src_token['is_content'] and is_content_by_align(src_token, aligns, src, tgt, source_lang, target_lang):
            rep_links = concept_represented_links(src_token, tgt, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            try:
                not_rep_links = get_alignment(src_token, tgt, inval_src_to_tgt, inval_tgt_to_src)[0]['text']
            except IndexError:
                not_rep_links = '<None>'
            total += 1
            
            # alignment = aligned_to(valid_aligns, src_token, tgt, 'src')
            
            if rep_links:
            
                assert len(list(set([str(a) for a in rep_links]))) == 1
               
                valid += 1
                # print("MATCHED:", src_token['text'])
                if outwriting:
                    outf.write('\t'.join(['CM', str(index), src_token['text'], str(rep_links), not_rep_links, aligned_to(valid_aligns, src_token, tgt, 'src'), source_sent_with_poses, target_sent_with_poses]) + '\n')
                    
            else:
                # print("UNMATCHED:", src_token['text'])
                if outwriting:
                    outf.write('\t'.join(['CM', str(index), src_token['text'], 'no rep links', not_rep_links, aligned_to(aligns, src_token, tgt, 'src'), source_sent_with_poses, target_sent_with_poses]) + '\n')
         
 
    # Process Target Tokens

    if not source_only:
        for tgt_token in tgt:
          if tgt_token['is_content'] and is_content_by_align(tgt_token, aligns, src, tgt, source_lang, target_lang):
            rep_links = concept_represented_links(src, tgt_token, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            total += 1
            try:
                not_rep_links = get_alignment(src, tgt_token, inval_src_to_tgt, inval_tgt_to_src)[0]['text']
            except IndexError:
                not_rep_links = '<None>'
            
            # alignment = aligned_to(valid_aligns, tgt_token, src, 'tar')
            
            if rep_links:
                valid += 1
                # print("MATCHED:", tgt_token['text'])
                if outwriting:
                    outf.write('\t'.join(['CM', str(index), tgt_token['text'], str(rep_links), not_rep_links, aligned_to(valid_aligns, tgt_token, src, 'tar'), source_sent_with_poses, target_sent_with_poses]) + '\n')
            else:
                # print("UNMATCHED:", tgt_token['text'])
                if outwriting:
                    outf.write('\t'.join(['CM', str(index), tgt_token['text'], 'no rep links', not_rep_links, aligned_to(aligns, tgt_token, src, 'tar'), source_sent_with_poses, target_sent_with_poses]) + '\n')
                
               
    if total == 0:
        return 0

    return valid / total

 
    
def concept_represented(source, target, src_to_tgt, tgt_to_src, dictionary_path, langs, args):
    
    x = represented_by(source, target, src_to_tgt, tgt_to_src, dictionary_path, langs, args)
    
    if x == False:
        return False
    return True

 
def concept_represented_links(source, target, alignments, src_to_tgt, tgt_to_src, dictionary_path, langs, args, let_any_be_valid=False):
            
    if isinstance(source, dict):
        side_known = 0
        known_one = source
        
        represented_tokens = represented_by(source, target, src_to_tgt, tgt_to_src, dictionary_path, langs, args, let_any_be_valid)
        
    elif isinstance(target, dict):
        side_known = 1
        known_one = target
       
        represented_tokens = represented_by(source, target, src_to_tgt, tgt_to_src, dictionary_path, langs, args, let_any_be_valid)
        
    else:
        assert False, "Either source or target must be a dictionary."

    if not represented_tokens: 
        return []

    answer = []

    for match in represented_tokens:
        found = False

        for alignment in alignments:
         
            known_match = (known_one['index'] in alignment[side_known]) if isinstance(alignment[side_known], list) else (alignment[side_known] == known_one['index'])
            match_match = (match['index'] in alignment[1 - side_known]) if isinstance(alignment[1 - side_known], list) else (alignment[1 - side_known] == match['index'])

            if known_match and match_match:
                assert not found, "Duplicate alignment mapping found."
                answer.append(alignment)
                found = True
            

        assert found 
    
    
    return answer

def linked(s, t, a):
    for pair in a:
        # Check source side
        src_match = (s['index'] in pair[0]) if isinstance(pair[0], list) else (s['index'] == pair[0])
        # Check target side
        tgt_match = (t['index'] in pair[1]) if isinstance(pair[1], list) else (t['index'] == pair[1])
        
        if src_match and tgt_match:
            return True
    return False

 
def get_alignment(sou, tar, src_to_tgt, tgt_to_src):   
    if isinstance(sou, dict):
        # Find which target indices this source word maps to
        allowed_targets = src_to_tgt.get(sou['index'], set())
        # Return only the target words that match those indices
        return [w for w in tar if w['index'] in allowed_targets]
        
    elif isinstance(tar, dict):
        # Find which source indices this target word maps to
        allowed_sources = tgt_to_src.get(tar['index'], set())
        # Return only the source words that match those indices
        return [w for w in sou if w['index'] in allowed_sources]
        
    else:
        assert False
    
        
def get_dictionary(d_path, d_key, s_l, t_l, args, s_j_c='_', t_j_c='_'):

    key = (d_path, d_key)
    
    if key not in DICTIONARIES:
        print(d_path, 'is the path')
        DICTIONARIES[key] = load_dict([d_path], s_j_c, t_j_c, s_l, t_l, args)
    
    return DICTIONARIES[key]
        
        
printed_sets = set()

 
def synonyms_by_dictionary_single(src, tgt, d_path, d_key, langs, args):

    if args.get('cognates', False):
       
        if src['text'][:3] == tgt['text'][:3]:
            # print("I WAS HERE")
            # print("Didn't expect words to be cognates without transliteration happening")
            assert False or 'grc' not in langs
            return True
        else:
           
            if args.get('transliteration', False) and transliterate(src['lemma'])[:3] == transliterate(tgt['lemma'])[:3]:
                # print("TRANSLITERATION DID SMTH")
                return True
        
        
    dictionary = get_dictionary(d_path, d_key, langs[0], langs[1], args)
    
    src_forms = [utils.normalize_if_greek(src['text'], langs[0]), src['text'].lower(), src['lemma'].lower()]
    tgt_forms = [utils.normalize_if_greek(tgt['text'], langs[1]), tgt['text'].lower(), tgt['lemma'].lower()]

    
    
    for s_form in src_forms:
        if s_form in dictionary:
            if any(t_form in dictionary[s_form] for t_form in tgt_forms):

                
                return True
   
    
    return False

 
def synonyms_by_either_single(src, tgt, d_path, d_key, langs, args):
    
    if synonyms_by_dictionary_single(src, tgt, d_path, d_key, langs, args):
        # assert synonyms_by_dictionary_single(src, tgt, d_path, langs, args) # Should be true bc my dictionary is derived from BN
        
        return True
    return False


def synonyms_by_dictionary_multiple(src, tgt, d_path, null):
    if isinstance(src, list):
        for guy in src:
            if synonyms_by_dictionary_single(guy, tgt, d_path, null):
                return True
    elif isinstance(tgt, list):
        for guy in tgt:
            if synonyms_by_dictionary_single(src, guy, d_path, null):
                return True
    else:
        assert False
   
    return False

def synonyms_by_either_multiple(src, tgt, d_path, langs):
    if synonyms_by_dictionary_multiple(src, tgt, d_path, langs):
        return True
    return False

DERIV_CACHE = {}

def get_deriv_relations(w):

    key = (w['lemma'], w['text'])

    if key not in DERIV_CACHE:
        total_list = [w['lemma'], w['text']] + get_derivational_relations_for_word(w['lemma']) + get_derivational_relations_for_word(w['text'])
    
        ans = []
    
        for guy in total_list:
            
            if len(guy.strip()) > 0:
                ans.append({'index': w['index'], 'text': guy, 'lemma': single_word_lemma(guy), 'is_content': w['is_content']})

        DERIV_CACHE[key] = ans.copy()
        
   
    return DERIV_CACHE[key]
    
 
def synonyms_by_deriv_single(src, tgt, d_path, d_key, langs, args):
    for i, new_src in enumerate(get_deriv_relations(src)):
        if synonyms_by_either_single(new_src, tgt, d_path, d_key, langs, args):
            if i > 1:
              
                pass
            return True
 
    return False

def synonyms_by_deriv_multiple(src, tgt, d_path, d_key, langs, args):
       
    if isinstance(src, list):
        for guy in src:
            for i, new_src in enumerate(get_deriv_relations(guy)):
                if synonyms_by_either_single(new_src, tgt, d_path, d_key, langs, args):
                   
                    return True
    elif isinstance(tgt, list):
        for guy in tgt:
            for i, new_src in enumerate(get_deriv_relations(src)):
                if synonyms_by_either_single(new_src, guy, d_path, d_key, langs, args):
                  
                    return True
    else:
        assert False
    
    return False
    
def pos_represented(source, target, src_to_tgt, tgt_to_src, dictionary_path, langs):
    
    if isinstance(source, dict):
        target_version = get_alignment(source, target, src_to_tgt, tgt_to_src)
        
        for guy in target_version:
            
            if POS_MAPPING[guy['pos']] == POS_MAPPING[source['pos']]:
              
                return guy['text'] + '('  + ')'
            
            
    else:
        
        source_version = get_alignment(source, target, src_to_tgt, tgt_to_src)
        for guy in source_version:
            if POS_MAPPING[guy['pos']] == POS_MAPPING[target['pos']]:
              
                return guy['text'] + '(' + guy['pos'] + ')'
            
    return False

       
def represented_by(source, target, src_to_tgt, tgt_to_src, dictionary_path, langs, args, let_any_be_valid, dictionary_type='both_and_deriv'):
    
    assert dictionary_type in ['custom', 'bn', 'both', 'both_and_deriv']
    
    if dictionary_type == 'bn':
        assert False  # this is intentionally disabled
        synonyms_single = synonyms_by_bn_single
        synonyms_multi = synonyms_by_bn_multiple
    elif dictionary_type == 'custom':
        synonyms_single = synonyms_by_dictionary_single
        synonyms_multi = synonyms_by_dictionary_multiple
    elif dictionary_type == 'both':
        synonyms_single = synonyms_by_either_single
        synonyms_multi = synonyms_by_either_multiple
    else:
        synonyms_single = synonyms_by_deriv_single
        synonyms_multi = synonyms_by_deriv_multiple
        
    ans = []

    # Branch 1: Source is a single token dict
    if isinstance(source, dict):
        target_version = get_alignment(source, target, src_to_tgt, tgt_to_src)
    
        if len(target_version) == 0:
            return []  # Changed from False
            
        elif len(target_version) == 1:
            if let_any_be_valid or synonyms_single(source, target_version[0], dictionary_path, langs, args):
                ans.append(target_version[0])
            else:
                return []  # Changed from False
                
        else:
            if let_any_be_valid or synonyms_multi(source, target_version, dictionary_path, langs, args):
                ans.extend(target_version) # Simplified with extend
                
    # Branch 2: Target is a single token dict
    else:
        assert isinstance(target, dict)
        
        source_version = get_alignment(source, target, src_to_tgt, tgt_to_src)
        
        if len(source_version) == 0:
            return []
            
        elif len(source_version) == 1:
            if let_any_be_valid or synonyms_single(source_version[0], target, dictionary_path, langs, args):
                ans.append(source_version[0])
            else:
                return []
                
        else:
            if let_any_be_valid or synonyms_multi(source_version, target, dictionary_path, langs, args):
                ans.extend(source_version) # Simplified with extend
                
    return ans
    


    
    
def cross(a1, a2):
    
    return (a1[0] - a2[0]) * (a1[1] - a2[1]) < 0



def calculate_number_of_crosses(alignments):
    found = 0
    n = len(alignments)

    als_with_info = {}
    
    for i in range(n):
        al_one = alignments[i]
        als_with_info[al_one] = []
        for j in range(i + 1, n):
            if cross(al_one, alignments[j]):
                als_with_info[al_one].append(str(alignments[j]))
                found += 1
    return found, als_with_info






def get_word_or_phrase(s, ind):
   
    if isinstance(ind, int):
        return s[ind]
    assert isinstance(ind, list)
    return tuple([s[x] for x in ind])

def matching(which, token, sentence, aligns):
    ans = []
    
    if which == 'src':
        for pair in aligns:
            if pair[0] == token['index']:
                ans.append(get_word_or_phrase(sentence, pair[1]))
    else:
        for pair in aligns:
          
            if pair[1] == token['index']:
                ans.append(get_word_or_phrase(sentence, pair[0]))
    return ans
    
def aligned_to_pos(aligns, token, sentence, which):
  
    return ' '.join([a['text'] + '('  + ')' for a in flatten(matching(which, token, sentence, aligns))])

def aligned_to(aligns, token, sentence, which):
    
    return ' '.join([a['text'] + '(' + a['lemma'] + ')' for a in flatten(matching(which, token, sentence, aligns))])

      

def is_content_by_align(guy_in_q, aligns, source, target, source_lang, target_lang):
    if guy_in_q in source:
        which_side = 0
        other_side = 1
    elif guy_in_q in target:
        which_side = 1
        other_side = 0
    else:
        assert False

    pair_of_sents = [source, target]

    
    if source_lang == 'en':
        if which_side == 0:
            return guy_in_q['is_content']
    elif target_lang == 'en':
        if which_side == 1:
            
            return guy_in_q['is_content']
        
    else:
        assert False

    for align in aligns:
        if align[which_side] == guy_in_q['index']:
            
            if isinstance(align[other_side], int):
                other = pair_of_sents[other_side][align[other_side]]
            
                if other['is_content']:
                
                    return True
                else:
                    return False
            else:
                for x in align[other_side]:
                    if pair_of_sents[other_side][x]['is_content']:
                        return True
                return False
            
        
    return True # not aligned to any fws, so vacuously yes.

def without_lemma(d):
    
    new_d = {}
    for key in d.keys():
        if key == 'cognate_dictionary':
            new_d[key] = False
        else:
            new_d[key] = d[key]

    return new_d

def many_to_many(als):
    seen_sources = set()
    seen_targets = set()

    ans_t = []
    ans_s = []

    for guy in als:
       
        if guy[0] in seen_sources:
            ans_s.append(guy[1])
        if guy[1] in seen_targets:
            ans_t.append(guy[1])
        seen_sources.add(guy[0])
        seen_targets.add(guy[1])
    
    return ans_s, ans_t

def consecutive(numbers):
    return all(numbers[i] == numbers[i-1] + 1 for i in range(1, len(numbers)))

def flatten(nested_list):
    ans = []
    for guy in nested_list:
        if type(guy) in (list, tuple): # type() is slightly faster than isinstance here
            ans.extend(guy)
        else:
            ans.append(guy)
    return ans

def aligned_to_mine(index_of_it, als, index):

    ans = []
    for al in als:
        if al[index] == index_of_it:
            ans.append(al[1 - index])
            
    # Explicitly sort the unique indices so consecutive() works reliably
    return sorted(list(set(flatten(ans))))

def no_nonconsecutive_many_to_many(als):
    for al in als:
        
        src_a, tgt_a = al
        
        # FIX: Swapped arguments so src_a is the value and 0 is the tuple index
        al_to_a = aligned_to_mine(src_a, als, 0)
        if not consecutive(al_to_a):
            return False
            
        # FIX: Swapped arguments so tgt_a is the value and 1 is the tuple index
        al_to_a = aligned_to_mine(tgt_a, als, 1)
        if not consecutive(al_to_a):
            return False

    return True

def whats_multi_aligned(aligns, index, tokens, side):

    ans = ' '
    for guy in aligns:
        if guy[side] == index:
            ans += tokens[guy[1 - side]] + ' '

    return ans.strip()

def avg_single_link(ali):
    return (
        sum(ali[0]) / len(ali[0]) if isinstance(ali[0], list) else ali[0],
        sum(ali[1]) / len(ali[1]) if isinstance(ali[1], list) else ali[1]
    )

def max_link_val(aligns_we_want, avg_alignments):

    if not aligns_we_want:
        return 0, None, []
    
    minim = 9999999
    minim_link = None
    minim_crosses = []

    for align in aligns_we_want:
        score, crosses = get_link_crosses(avg_single_link(align), avg_alignments)
        if score < minim:
            minim = score
            minim_link = align
            minim_crosses = crosses.copy()
    
    return minim, minim_link, minim_crosses

def get_link_crosses(avg_a, avg_alignments):
    if not avg_alignments: 
        return 0, []
        
    # Do the math inline to avoid function call overhead
    crosses = [other_a for other_a in avg_alignments if (avg_a[0] - other_a[0]) * (avg_a[1] - other_a[1]) < 0]
    
    return len(crosses), crosses

def combine(tok_objs):

    ans = {}
    

    for key in tok_objs[0].keys():
     
        ans[key] = '_'.join(str(obj[key]) for obj in tok_objs)

   
    return ans

def get_this(indices, l):
   
    if isinstance(indices, int):
        return l[indices]
    else:
        return combine([l[i] for i in indices])
   
 
def validate_alignments_by_dict(als, s, t, dictionary_path, dictionary_key, langs, align_args):
   
    ans = []

    for guy in als:
        source_side = get_this(guy[0], s)
        target_side = get_this(guy[1], t)

        is_good = synonyms_by_deriv_single(source_side, target_side, dictionary_path, dictionary_key, langs, align_args)

        
        # is_content = source_side['is_content'] and target_side['is_content']
        is_content = True

        if is_good and is_content:
            ans.append(guy)
            
    
    return ans

def str_of_pairs(alignments, source, target):
    ans = []
    

    for a in alignments:
        if isinstance(a[0], int):
            left = source[a[0]]['text']
        else:
            left = '_'.join([source[x]['text'] for x in a[0]])

        if isinstance(a[1], int):
            right = target[a[1]]['text']
        else:
            right = '_'.join([target[x]['text'] for x in a[1]])
        ans.append(left + '-' + right)

    return ' '.join(ans)

def nothing_aligned_to(t, a):
    # print(t, a)
    return t['index'] not in a.keys()
    

def cut_multi(alignments):
    # Count the frequencies of all sources and targets
    source_counts = Counter(src for src, tgt in alignments)
    target_counts = Counter(tgt for src, tgt in alignments)
    
    # Return a new list with only the one-to-one alignments
    return [
        (src, tgt) for src, tgt in alignments 
        if source_counts[src] == 1 and target_counts[tgt] == 1
    ]
    
def get_literalness(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting):

      
    src = utils.make_tokens(source_sent, source_lang)
    tgt = utils.make_tokens(target_sent, target_lang)
    
    src_toks = [a['text'] for a in src]
    tgt_toks = [a['text'] for a in tgt]
    
    src_lems = [a['lemma'] for a in src]
    tgt_lems = [a['lemma'] for a in tgt]

        
    aligns = utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args)

    if ali == 'db':
        valid_aligns = validate_alignments_by_dict(aligns.copy(), src, tgt, dict_path, d_key, (source_lang, target_lang), al_args)
        avg_alignments = avg_if_multi(valid_aligns)
    else:
        valid_aligns = aligns.copy()
        avg_alignments = random_if_multi(valid_aligns)

    val_src_to_tgt, val_tgt_to_src = precompute_alignment(valid_aligns)

    
    # al_args_no_lemma = without_lemma(al_args)

    # assert no_nonconsecutive_many_to_many(aligns)
    
    invalid, total = 0, 0

    nums_crosses = []
    
    # Process Source Tokens
    for src_token in src:
       if src_token['is_content'] and is_content_by_align(src_token, aligns, src, tgt, source_lang, target_lang):
            rep_links = concept_represented_links(src_token, tgt, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            
            # alignment = aligned_to(valid_aligns, src_token, tgt, 'src')
            
            if rep_links:
            
                # assert len(list(set([str(a) for a in rep_links]))) == 1
               
                link_score, link_chosen, crosses = max_link_val(rep_links, avg_alignments)
                invalid += link_score
                total += 1
                nums_crosses.append(len(crosses))
                assert len(crosses) == link_score
                
              
                # row = ['MONO', str(index), str(link_score), str(link_chosen), ' '.join([str(a) for a in crosses]), source_sent_with_poses, target_sent_with_poses, src_token['text'], ' '.join([str(a) for a in avg_alignments])]
                # outf.write('\t'.join(row) + '\n')
       
            
 
    # Process Target Tokens

    
    if not source_only:
        for tgt_token in tgt:
          if tgt_token['is_content'] and is_content_by_align(tgt_token, aligns, src, tgt, source_lang, target_lang):
            rep_links = concept_represented_links(src, tgt_token, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            
            # alignment = aligned_to(valid_aligns, tgt_token, src, 'tar')
            
            if rep_links:
                link_score, link_chosen, crosses = max_link_val(rep_links, avg_alignments)
                invalid += link_score
                total += 1

                assert len(crosses) == link_score
                nums_crosses.append(len(crosses))
                
               
                #row = ['MONO', str(index), str(link_score), str(link_chosen), ' '.join([str(a) for a in crosses]), source_sent_with_poses, target_sent_with_poses, tgt_token['text'], ' '.join([str(a) for a in avg_alignments])]
                # outf.write('\t'.join(row) + '\n')
         
            
    num_links = len(valid_aligns)
    num_considered_links = total
    num_crosses_per_link = utils.mean(nums_crosses) if nums_crosses else 'x'

        
    den = len(avg_alignments) - 1

    if den == 0:
        return 1

    if outwriting:
        outf.write(source_sent + '\t' + target_sent + '\t' + str(num_links) + '\t' + str(num_considered_links) + '\t' + str(num_crosses_per_link) + '\t' + str(den) + '\n')
    total = total * (den)

    if total == 0:
            return 0
    
    # print("NUMS OF CROSSES:", nums_crosses)
    # print("NUMBER OF ALIGNS:", len(valid_aligns))
    # print("DENOMINATOR:", total)
    # print("VALID ALIGNMENTS:", valid_aligns)
    # print("VALID ALIGNMENTS STRING:", str_of_pairs(valid_aligns, src, tgt))
    
    score = 1 - (invalid / total)

    # print(score)
    
    # assert 0 <= score <= 1
    
    return score

def get_literalness_words(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting):

      
    src = utils.make_tokens(source_sent, source_lang)
    tgt = utils.make_tokens(target_sent, target_lang)
    
    src_toks = [a['text'] for a in src]
    tgt_toks = [a['text'] for a in tgt]
    
    src_lems = [a['lemma'] for a in src]
    tgt_lems = [a['lemma'] for a in tgt]

    source_sent_with_poses = ' '.join([f"{a['text']}({a['pos']})" for a in src])
    target_sent_with_poses = ' '.join([f"{a['text']}({a['pos']})" for a in tgt])
    
    aligns = utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args)

    valid_aligns = validate_alignments_by_dict(aligns.copy(), src, tgt, dict_path, d_key, (source_lang, target_lang), al_args)

    avg_alignments = avg_if_multi(valid_aligns)

    val_src_to_tgt, val_tgt_to_src = precompute_alignment(valid_aligns)
    # al_args_no_lemma = without_lemma(al_args)

    # assert no_nonconsecutive_many_to_many(aligns)
    
    invalid, total = 0, 0
    
    # Process Source Tokens
    for src_token in src:
        if src_token['is_content'] and is_content_by_align(src_token, aligns, src, tgt, source_lang, target_lang):
            rep_links = concept_represented_links(src_token, tgt, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            
            # alignment = aligned_to(valid_aligns, src_token, tgt, 'src')
            
            if rep_links:
            
                assert len(list(set([str(a) for a in rep_links]))) == 1
               
                link_score, link_chosen, crosses = max_link_val(rep_links, avg_alignments)
                invalid += link_score
                total += 1
                
                if outwriting:
                    row = [str(link_score), str(link_chosen), ' '.join([str(a) for a in crosses]), source_sent_with_poses, target_sent_with_poses, src_token['text'], ' '.join([str(a) for a in avg_alignments])]
                    outf.write('\t'.join(row) + '\n')
            else:
                total += 1
                invalid += len(avg_alignments)
            
 
    # Process Target Tokens
    
    if not source_only:
      for tgt_token in tgt:
        if tgt_token['is_content'] and is_content_by_align(tgt_token, aligns, src, tgt, source_lang, target_lang):
            rep_links = concept_represented_links(src, tgt_token, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            
            # alignment = aligned_to(valid_aligns, tgt_token, src, 'tar')
            
            if rep_links:
                link_score, link_chosen, crosses = max_link_val(rep_links, avg_alignments)
                invalid += link_score
                total += 1
                
                if outwriting:
                    row = [str(link_score), str(link_chosen), ' '.join([str(a) for a in crosses]), source_sent_with_poses, target_sent_with_poses, tgt_token['text'], ' '.join([str(a) for a in avg_alignments])]
                    outf.write('\t'.join(row) + '\n')
            else:
                total += 1
                invalid += len(avg_alignments)
           
   
   
    total = total * len(avg_alignments)

    if total == 0:
        return 0
    
    score = 1 - (invalid / total)
    assert 0 <= score <= 1
    
    return score

def has_synonym(sentence, token, side, dict_path, d_key, alignment_args):
    if side == 'src':
        ans = synonyms_by_deriv_multiple(token, sentence, dict_path, d_key, ('grc', 'en'), alignment_args)
    elif side == 'tar':
        ans = synonyms_by_deriv_multiple(sentence, token, dict_path, d_key, ('grc', 'en'), alignment_args)
    else:
        assert False

    return ans

def get_literalness_synonyms(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting):

      
    src = utils.make_tokens(source_sent, source_lang)
    tgt = utils.make_tokens(target_sent, target_lang)
    
    src_toks = [a['text'] for a in src]
    tgt_toks = [a['text'] for a in tgt]
    
    src_lems = [a['lemma'] for a in src]
    tgt_lems = [a['lemma'] for a in tgt]

    source_sent_with_poses = ' '.join([f"{a['text']}" for a in src])
    target_sent_with_poses = ' '.join([f"{a['text']}" for a in tgt])
    
    aligns = utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args)

    valid_aligns = validate_alignments_by_dict(aligns.copy(), src, tgt, dict_path, d_key, (source_lang, target_lang), al_args)

    avg_alignments = avg_if_multi(valid_aligns)

    val_src_to_tgt, val_tgt_to_src = precompute_alignment(valid_aligns)
    # al_args_no_lemma = without_lemma(al_args)

    # assert no_nonconsecutive_many_to_many(aligns)
    
    invalid, total = 0, 0
    
    # Process Source Tokens
    for src_token in src:
        if src_token['is_content'] and is_content_by_align(src_token, aligns, src, tgt, source_lang, target_lang):
            rep_links = concept_represented_links(src_token, tgt, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            
            # alignment = aligned_to(valid_aligns, src_token, tgt, 'src')
            
            if rep_links:
            
                assert len(list(set([str(a) for a in rep_links]))) == 1
               
                link_score, link_chosen, crosses = max_link_val(rep_links, avg_alignments)
                invalid += link_score
                total += 1
                
              
                if outwriting:
                    row = [str(link_score), str(link_chosen), ' '.join([str(a) for a in crosses]), source_sent_with_poses, target_sent_with_poses, src_token['text'], ' '.join([str(a) for a in avg_alignments])]
                
            else:
                
                if not has_synonym(tgt, src_token, 'src', dict_path, d_key, al_args):
                    invalid += len(avg_alignments)
                    total += 1
                    row = ['MARKED AGAINST (no syns)', ' ', ' ', source_sent_with_poses, target_sent_with_poses, src_token['text'], ' '.join([str(a) for a in avg_alignments])]
                else:
                    row = ['FORGIVEN (syns)', ' ', ' ', source_sent_with_poses, target_sent_with_poses, src_token['text'], ' '.join([str(a) for a in avg_alignments])]

            if outwriting: 
                outf.write('\t'.join(row) + '\n')
            
 
    # Process Target Tokens
    
    if not source_only:
      for tgt_token in tgt:
        if tgt_token['is_content'] and is_content_by_align(tgt_token, aligns, src, tgt, source_lang, target_lang):
            rep_links = concept_represented_links(src, tgt_token, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            
            # alignment = aligned_to(valid_aligns, tgt_token, src, 'tar')
            
            if rep_links:
                link_score, link_chosen, crosses = max_link_val(rep_links, avg_alignments)
                invalid += link_score
                total += 1
                
               
                row = [str(link_score), str(link_chosen), ' '.join([str(a) for a in crosses]), source_sent_with_poses, target_sent_with_poses, tgt_token['text'], ' '.join([str(a) for a in avg_alignments])]
                
            else:
                
                if not has_synonym(src, tgt_token, 'tar', dict_path, d_key, al_args):
                    invalid += len(avg_alignments)
                    total += 1
                    row = ['MARKED AGAINST (no syns)', ' ', ' ', source_sent_with_poses, target_sent_with_poses, tgt_token['text'], ' '.join([str(a) for a in avg_alignments])]
                else:
                    row = ['FORGIVEN (syns)', ' ', ' ', source_sent_with_poses, target_sent_with_poses, tgt_token['text'], ' '.join([str(a) for a in avg_alignments])]
            if outwriting:
                outf.write('\t'.join(row) + '\n')
                    
           
   
   
    total = total * len(avg_alignments)

    if total == 0:
        return 0
    
    score = 1 - (invalid / total)
    assert 0 <= score <= 1
    
    return score

def get_literalness_mono(source_sent, target_sent, index, dict_path, source_lang, target_lang, outf, ali, al_args, source_only, d_key, outwriting=False):

      
    src = utils.make_tokens(source_sent, source_lang)
    tgt = utils.make_tokens(target_sent, target_lang)
    
    src_toks = [a['text'] for a in src]
    tgt_toks = [a['text'] for a in tgt]
    
    src_lems = [a['lemma'] for a in src]
    tgt_lems = [a['lemma'] for a in tgt]

    source_sent_with_poses = ' '.join([f"{a['text']}" for a in src])
    target_sent_with_poses = ' '.join([f"{a['text']}" for a in tgt])
    
    aligns = utils.align_cachable(src_toks, tgt_toks, source_lang, target_lang, src_lems, tgt_lems, dict_path, ali, al_args)

    valid_aligns = validate_alignments_by_dict(aligns.copy(), src, tgt, dict_path, d_key, (source_lang, target_lang), al_args)

    avg_alignments = utils.avg_if_multi(valid_aligns)

    val_src_to_tgt, val_tgt_to_src = precompute_alignment(valid_aligns)
    # al_args_no_lemma = without_lemma(al_args)

    # assert no_nonconsecutive_many_to_many(aligns)
    
    invalid, total = 0, 0
    
    # Process Source Tokens
    for src_token in src:
            rep_links = concept_represented_links(src_token, tgt, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            
            # alignment = aligned_to(valid_aligns, src_token, tgt, 'src')
            
            if rep_links:
            
                # assert len(list(set([str(a) for a in rep_links]))) == 1
               
                link_score, link_chosen, crosses = max_link_val(rep_links, avg_alignments)
                invalid += link_score
                total += 1
                

                if outwriting:
                    row = [str(link_score), str(link_chosen), ' '.join([str(a) for a in crosses]), source_sent_with_poses, target_sent_with_poses, src_token['text'], ' '.join([str(a) for a in avg_alignments])]
                    outf.write('\t'.join(row) + '\n')
            
                    
            
 
    # Process Target Tokens
    
    if not source_only:
      for tgt_token in tgt:
       
            rep_links = concept_represented_links(src, tgt_token, valid_aligns, val_src_to_tgt, val_tgt_to_src, dict_path, (source_lang, target_lang), al_args, True)
            
            # alignment = aligned_to(valid_aligns, tgt_token, src, 'tar')
            
            if rep_links:
                link_score, link_chosen, crosses = max_link_val(rep_links, avg_alignments)
                invalid += link_score
                total += 1
                
                if outwriting:
                    row = [str(link_score), str(link_chosen), ' '.join([str(a) for a in crosses]), source_sent_with_poses, target_sent_with_poses, tgt_token['text'], ' '.join([str(a) for a in avg_alignments])]
                    outf.write('\t'.join(row) + '\n')
           
                    
           
    # print("NUMS OF CROSSES:", invalid)
    # print("NUMBER OF ALIGNS:", len(valid_aligns))
    # print("DENOMINATOR:", total*len(avg_alignments))
    # print("VALID ALIGNMENTS:", valid_aligns)
    # print("VALID ALIGNMENTS STRING:", str_of_pairs(valid_aligns, src, tgt))
   
    total = total * len(avg_alignments)

    if total == 0:
        return 0
    
    score = 1 - (invalid / total)
    assert 0 <= score <= 1
    
    return score


                    
           
   
   
    total = total * len(avg_alignments)

    if total == 0:
        return 0
    
    score = 1 - (invalid / total)
    assert 0 <= score <= 1
    
    return score

def truncate(y):
    return '_'.join([x[:3] for x in y.split('_')])


def load_vocab(dict_path, side, trunc):
    key = (dict_path, side)

    if key not in DICTIONARIES:

        ans = set()

        with open(dict_path, 'r') as inf:
            for line in inf:
                l = line.strip()
                if len(l.split('\t')) >= 2:
                    s, t = l.split('\t')
                    source_tokens = [s]
                    target_tokens = t.split()
                   

                    if side == 'src':
                        relevant_tokens = source_tokens
                    elif side == 'tar':
                        relevant_tokens = target_tokens
                    else:
                        assert False

                    if trunc:
                        relevant_tokens_new = [truncate(x) for x in relevant_tokens]
                    else:
                        relevant_tokens_new = relevant_tokens.copy()
                
                    for rev_t in relevant_tokens_new:
                        ans.add(rev_t)
                    
                    
        DICTIONARIES[key] = ans
    
    return DICTIONARIES[key]

