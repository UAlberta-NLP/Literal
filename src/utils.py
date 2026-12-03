import pickle 
from .stanza_helpers import stanza_this, dependencify, is_luo_word_convergent, is_nikolaev_word_convergent, is_luo_arc_convergent, is_nikolaev_arc_convergent, save_parse_cache
import spacy
from functools import lru_cache
from .align_utils import DBAligner, convert_quad_to_tuple
import unicodedata
from cltk.stops.grc import STOPS
from nltk.corpus import wordnet as wn    
import itertools
from string import punctuation



try:
    with open("pickles/align.pkl", "rb") as f:
        print('loading align cache')
        ALIGNS_CACHE = pickle.load(f)
except FileNotFoundError:
    print("new align cache!")
    ALIGNS_CACHE = {}




try:
    with open("pickles/tokenize.pkl", "rb") as f:
        print('loading token cache')
        TOKEN_CACHE = pickle.load(f)
except FileNotFoundError:
    print("new token cache!")
    TOKEN_CACHE = {}

_LEMMATIZER_MODELS = {
    'es': "es_core_news_lg",
    'it': "it_core_news_lg",
    'fr': "fr_core_news_lg",
    'en': "en_core_web_lg",
    'ro': "ro_core_news_lg",
    'zh': "zh_core_web_lg",
    'el': 'el_core_news_lg',
    'pl': 'pl_core_news_lg',
    'xx': "xx_ent_wiki_sm",
}

POS_MAPPING = {'NOUN': 'n', 'PROPN': 'n', 'NUM': 'n', 'VERB': 'v', 'AUX': 'v', 'ADJ': 'a', 
               'ADV': 'r', 'PART': 'r', 'CCONJ': 'x', 'INTJ': 'x', 'SYM': 'x', 'PUNCT': 'x', 
               'DET': 'x', 'X': 'x', 'SPACE': 'x', 'ADP': 'x', 'SCONJ': 'x', 'PRON': 'x', '.': 'x'}

ALIGNERS = {}
_LEMMATIZER_CACHE = {}

@lru_cache(maxsize=20000)
def normalize_if_greek(w, lang):
    if lang in ['el', 'grc']:
        return normalize_greek(w)
    else:
        return w

IS_IN_WN_CACHE = {}

def in_wn(token):

    if token not in IS_IN_WN_CACHE:
        IS_IN_WN_CACHE[token] = bool(wn.synsets(token))
    
    return IS_IN_WN_CACHE[token]

def avg_if_multi(alis):
    return [
        (sum(l) / len(l) if isinstance(l, list) else l,
         sum(r) / len(r) if isinstance(r, list) else r)
        for l, r in alis
    ]

def make_hashable(l):

    assert not isinstance(l, str)

    return '<$>'.join(l)

class SimAlignerObj:
    def __init__(self):
        from simalign import SentenceAligner
        self.al = SentenceAligner(model="xlmr", layer=8, token_type="bpe", matching_methods="i")

    def new_align(self, src, tgt, srcl, tgtl):

        return self.al.get_word_aligns(src, tgt)['itermax']

def normalize_greek(text):

    if isinstance(text, list):
        # If it's the dictionary list, normalize every item in it
        return [normalize_greek(item) for item in text]
    
    
    nfd_form = unicodedata.normalize('NFD', text)
    
    return "".join(c for c in nfd_form if unicodedata.category(c) != 'Mn')

def list_between(a, b):

    ans = []

    assert a <= b
    
    ans.append(a)

    while a < b:
        a += 1
        ans.append(a)

    return ans

def align_cachable(src_ts, tgt_ts, s_l, t_l, src_lems, tgt_lems, dict_path, aligner_name, aligner_args):
  
    key = (tuple(src_ts), tuple(tgt_ts), s_l, t_l, dict_path, aligner_name, hash_dict(aligner_args))
    if key not in ALIGNS_CACHE:

        
        aligner = get_aligner(s_l, t_l, dict_path, aligner_name, aligner_args)

     
     
        ALIGNS_CACHE[key] = convert_to_tuples_with_multi(aligner.new_align(src_ts, tgt_ts, src_lems, tgt_lems), aligner_name)
       
    
    return ALIGNS_CACHE[key]

def convert_to_tuples_with_multi(al_string, al_name):

    if al_name == 'sim':
        return al_string

    ans = []

  
    for x in al_string.split():
        
        src_start, src_end, tgt_start, tgt_end = x.split('-')
        src_start, src_end, tgt_start, tgt_end = int(src_start), int(src_end), int(tgt_start), int(tgt_end)

        if src_start == src_end and tgt_start == tgt_end:
            ans.append((src_start, tgt_start))
        elif src_start == src_end:
            ans.append((src_start, list_between(tgt_start, tgt_end)))
        elif tgt_start == tgt_end:
            ans.append((list_between(src_start, src_end), tgt_end))
        else:   
            assert False


    assert len(ans) == len(al_string.split())
    return ans

def get_aligner(source_lang, target_lang, dict_path, al_name, args, src_j_c='_', tgt_j_c='_'):
    if al_name == 'db':
        key = (source_lang, target_lang, args['cognates'], args['transliteration'], args['cognate_dictionary'], args['lemmatization_provided'])
        if key not in ALIGNERS:
            ALIGNERS[key] = DBAligner(source_lang, target_lang, 'custom', dict_path, src_j_c, tgt_j_c, args['cognates'], args['lemmatization_provided'], args['transliteration'], args['cognate_dictionary'])
    else:
        key = ('sim')
        if key not in ALIGNERS:
            ALIGNERS[key] = SimAlignerObj()
    
    return ALIGNERS[key] 

def get_lemmatizer(lang: str):
    if lang not in _LEMMATIZER_MODELS:
        raise KeyError(f"No lemmatizer configured for language '{lang}'")

    if lang not in _LEMMATIZER_CACHE:
        model_name = _LEMMATIZER_MODELS[lang]
        try:
            _LEMMATIZER_CACHE[lang] = spacy.load(model_name)
        except OSError as e:
            raise RuntimeError(
                f"spaCy model '{model_name}' is not installed.\n"
                f"Install it with:\n"
                f"  python -m spacy download {model_name}"
            ) from e

    return _LEMMATIZER_CACHE[lang]
    

def save_caches():
    save_parse_cache()
    
    with open("pickles/align.pkl", "wb") as f:
        pickle.dump(ALIGNS_CACHE, f)
    with open("pickles/tokenize.pkl", "wb") as f:
        pickle.dump(TOKEN_CACHE, f)

def koine_tokenize_lemmatize_tag(s):
    key = (s, 'grc', 'tlt')
    
    if key not in TOKEN_CACHE:
     
        doc = stanza_this(s, 'grc')
        
        words = [word for sentence in doc.to_dict() for word in sentence]
        
        tokens = [word['text'] for word in words]
        lemmas = [word['lemma'] for word in words]
        poses = [word['upos'] for word in words]
        
        TOKEN_CACHE[key] = (tokens, lemmas, poses)

      
        
    return TOKEN_CACHE[key]

def tokenize_lemmatize_tag(sentence, language):

    key = (sentence, language, 'tlt')


    if language == 'grc':
        return koine_tokenize_lemmatize_tag(sentence)

    if key not in TOKEN_CACHE:
        
        
        
        tokens = []
        poses = []
        lemmas = []
    
    
        doc = get_lemmatizer(language)(sentence)
   
        a = 0
    
        for token in doc:
            tokens.append(token.text)
            poses.append(token.pos_)
            lemmas.append(token.lemma_)
            
        
        real_poses = []
    
        for guy in poses:
            if guy != 'PUNCT':
                real_poses.append(guy)
            else:
                real_poses.append('.')
    
        ans = (tokens, lemmas, real_poses)

        TOKEN_CACHE[key] = ans
        
    
    return TOKEN_CACHE[key]

def is_content_word(tok, lem, pos, lang):

    assert pos in POS_MAPPING, str(pos) + ' is not a part of speech though we expected it to be'
    if lem != '.':
        assert tok not in POS_MAPPING, str(tok) + ' is a part of speech though we didnt expect it to be'
        assert lem not in POS_MAPPING, str(lem) + ' is a part of speech though we didnt expect it to be'

    if tok in punctuation +',':
        return False
    
    if lang == 'en':
        if not in_wn(tok) and not in_wn(lem):
         
            return False
        else:
            
            return True
    elif lang == 'grc':
        if tok in GREEK_FUNCTION_WORDS or lem in GREEK_FUNCTION_WORDS:
           
            return False
        elif normalize_greek(tok) in GREEK_FW_NORM or normalize_greek(lem) in GREEK_FW_NORM:
          
            return False
        else:
            return True
    elif lang == 'fr':
        if POS_MAPPING[pos] == 'x':
            return False
        else:
            return True
    
    assert False

def is_content(src_t, src_l):
    return is_content_word(src_t['lemma'], src_t['text'], src_t['pos'], src_l)

def between_content_words(a, src_l, tgt_l, src_t, tgt_t, src_lang, tgt_lang):
    
    # Normalize both sides to lists
    src_indices = a[0] if isinstance(a[0], list) else [a[0]]
    tgt_indices = a[1] if isinstance(a[1], list) else [a[1]]
    
    # Check all combinations in the alignment
    for s_idx, t_idx in itertools.product(src_indices, tgt_indices):
        
        # Fixed typo: tgt_t was originally using src_t for the second argument
        src_is_content = is_content_word(src_t[s_idx], src_t[s_idx], src_l[s_idx], src_lang)
        tgt_is_content = is_content_word(tgt_t[t_idx], tgt_t[t_idx], tgt_l[t_idx], tgt_lang)
        
        # If any valid pair of content words is found in the alignment block, it counts
        if src_is_content and tgt_is_content:
            return True
            
    return False

def make_tokens(text, lang):

    
    key = (text, lang)

    
    
    if key not in TOKEN_CACHE:
    
        tokens, lemmas, poses = tokenize_lemmatize_tag(text, lang)
    
        
        # Using a list comprehension for cleaner syntax
        TOKEN_CACHE[key] = [
            {
                'index': i, 
                'text': t, 
                'lemma': normalize_if_greek(l, lang), 
              
                'is_content': is_content_word(l, t, p, lang)
            }
            for i, (t, l, p) in enumerate(zip(tokens, lemmas, poses))
        ]
    
    return TOKEN_CACHE[key]

def hash_dict(d):
    ans = ''
    for key in sorted(d.keys()):
        if isinstance(d[key], bool):
            ans += f"{key}:{d[key]}"
        else:
            ans += f"{key}:{make_hashable(d[key])}"
    return ans

def mean(l):
    return sum(l)/len(l)

def has_text(l):
    return len(l.strip()) > 0



GREEK_FUNCTION_WORDS = set([x for x in list(STOPS)])

GREEK_FW_NORM = set([normalize_greek(x) for x in list(STOPS)])