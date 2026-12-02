import pandas as pd
import re
from collections import defaultdict

def is_greek(word):
    # This regex returns True only if the word contains Greek characters
    # and ignores words containing English letters (like 'aor', 'mid', 'pl')
    return bool(re.search(r'[\u0370-\u03FF\u1F00-\u1FFF]', word)) and not bool(re.search(r'[a-zA-Z]', word))

def clean_english(x):
    """Removes stop words and returns a cleaned string or False if empty."""
    stop_words = {'to', 'a', 'an', 'the'}
    words = x.split()
    # Case-insensitive filtering
    filtered_words = [w for w in words if w.lower() not in stop_words]
    new = ' '.join(filtered_words).strip()
    return new if new else False

def list_terms(l):
    """Splits a string by delimiters and returns a list of stripped strings."""
    if not l or not isinstance(l, str):  
        return []
    delimiters = r'[,;/|]'
    raw_list = re.split(delimiters, l)
    return [t.strip() for t in raw_list if t.strip()]

# 1. Use defaultdict(set) so you can call .add() immediately 
# and automatically handle duplicate Greek words.
dict_final = defaultdict(set)

# Load the data
df = pd.read_csv('STEPBible-Data/Lexicons/TBESG.tsv', sep='\t')

def log_this(dict_f, row):
    
    greek_raw = str(row['Greek']) if pd.notnull(row['Greek']) else ""
    english_raw = str(row['Gloss']) if pd.notnull(row['Gloss']) else ""

    raw_english_terms = list_terms(english_raw) 
    greek_lemmas = list_terms(greek_raw)

    for eng in raw_english_terms:
        clean_eng = clean_english(eng)
        if clean_eng:
            # lower() the key for consistency (e.g., 'The king' -> 'king')
            eng_key = clean_eng.lower()
            for gk_w in greek_lemmas:
                # Add the Greek word to the set for this English key
                dict_f[eng_key].add(gk_w)


for index, row in df.iterrows():
    log_this(dict_final, row)

with open('eng-gre.tsv', 'r', encoding='utf8') as inf:
    for line in inf:
        l = line.strip()
        eng, gre = l.split('\t')
     

        if eng not in dict_final:
            dict_final[eng] = set()
        for g in gre.split():
            dict_final[eng].add(g)
        


with open('stepandotherdict.tsv', 'w', encoding='utf8') as outf:

    for key in sorted(dict_final.keys()):
       
        greek_words = ' '.join(sorted([gk.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '') for gk in dict_final[key] if is_greek(gk)]))
        outf.write(f"{key}\t{greek_words}\n")