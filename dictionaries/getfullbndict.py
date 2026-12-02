import spacy
from tqdm import tqdm
from babelnet import get_synsets
from babelnet.language import Language
import pickle

try:
    with open("pickles/gettingdict.pkl", "rb") as f:
        print('loading cache')
        CACHE = pickle.load(f)
except FileNotFoundError:
    print("new cache!")
    CACHE = {}



def save_cache():
    with open("pickles/gettingdict.pkl", "wb") as f:
        pickle.dump(CACHE, f)

lans = {'en': Language.EN, 'el': Language.EL}

DO_NOT_CALL_BABELNET = {'«', '»', '¿', '?', '°', '¡', '¬', '.', ',', '!', '?', '.', ':', ';', '*', ' ', " ", '-', '«', '.', ',', '·'} 

FROM_LANG = 'en'
TO_LANG = 'el'
REVERSE = True


headers = []
all_verses = []

nlp = spacy.load(f"{FROM_LANG}_core_web_lg")

CACHE = {}

def get_synsets_noncache(word):
    
    if word in DO_NOT_CALL_BABELNET:
        return set()

    return {s for s in get_synsets(word, from_langs=[lans[FROM_LANG]], to_langs=[lans[TO_LANG]])}

def bn_lemmas(synset):
    
    if synset is None:
        assert False
        
    return [str(a).replace('_', '_') for a in synset.lemmas(lans[TO_LANG])]

def get_bn_translations(w):

    key = (w, 'bn_trans')

    if key not in CACHE:
        ans = set()
   

        synsets = get_synsets_noncache(w)
  
        for synset in synsets:
            ls = bn_lemmas(synset)
            for l in ls:
                ans.add(l)
        CACHE[key] = list(ans)
    return CACHE[key]
    

def lemmatize_with_cache(sentence):

    key = (sentence, 'lemmatizin')

    if key not in CACHE:

        tokens = []
        lemmas = []
    
    
        doc = nlp(sentence)
   
        
    
        for token in doc:
            tokens.append(token.text)
            lemmas.append(token.lemma_)


        CACHE[key] = (tokens.copy(), lemmas.copy())
    return CACHE[key]
                
def add_to(d, k, v):
    if k not in d:
        d[k] = set()
    if v not in d[k]:
        d[k].add(v)


with open('common_set_match_full.tsv', 'r', encoding='utf8') as inf:
    for line in inf:
        
        vals = line.strip().split('\t')
        if vals[0] == 'VERSE CODE':
            headers = vals.copy()
        else:
            assert len(headers) == len(vals)
            for i in range(len(headers)):
                if 'GRE' not in headers[i] and 'VERSE CODE' not in headers[i]:
                    all_verses.append(vals[i])

full_dict = {}

def write_to_file(d, addr):
    with open(addr, 'w', encoding='utf8') as outf:
        for fr_word, eng_words in d.items():
            outf.write(fr_word + '\t' + ' '.join(eng_words) + '\n')

'''
with open('reverseddict.tsv', 'r', encoding='utf8') as indictf:
    for line in indictf:
        l = line.strip()
        greek, englishes = l.split('\t')
        for english in englishes.split():
            add_to(full_dict, greek, english)'''

for i, v in enumerate(tqdm(all_verses)):
    toks, lems = lemmatize_with_cache(v)
    for guy in set(toks + lems):
       
        transes = get_bn_translations(guy)
       

        guy = guy.lower()
       
        for trans in transes:
            add_to(full_dict, trans, guy)
      
    if i % 3000 == 2:
        write_to_file(full_dict, 'bn_only.tsv')
        save_cache()

write_to_file(full_dict, 'bn_only.tsv')
    

