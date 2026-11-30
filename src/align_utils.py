import unicodedata
from .transliterate import transliterate_this_word
from simalign import SentenceAligner
from pathlib import Path

HERE = Path(__file__).parent


# SimAlign
SIMALIGNER = SentenceAligner(model="xlmr", layer=8, token_type="bpe", matching_methods="i")
 
# CACHES
STEM_CACHE = {}
_LEMMATIZER_CACHE = {}
ALIGNMENT_CACHE = {}
SYNSET_CACHED_DICT = {}


_LEMMATIZER_MODELS = {
    'es': "es_core_news_lg",
    'it': "it_core_news_lg",
    'fr': "fr_core_news_lg",
    'en': "en_core_web_lg",
    'ro': "ro_core_news_lg",
    'zh': "zh_core_web_lg",
    'xx': "xx_ent_wiki_sm",
}

TAGDICT = {'NP': 'n', 'VBD': 'v', 'SPACE': 'x', 'DET': 'x', 'JJ': 'a', 
           'NN': 'n', 'NNS': 'n', 'ADV': 'r', 'ADJ': 'a', 'PRON': 'n', 
           'AUX': 'v', 'CCONJ': 'x', 'SCONJ': 'x', 'X': 'x', 'VB': 'v', 
           'PP$': 'x', 'RB': 'r', 'VBN': 'v', 'IN': 'x', ',': 'x', 
           'SENT': 'x', 'PP': 'x', 'VERB': 'v', 'PROPN': 'n', 'NOUN': 'n', 
           'SYM': 'x', 'INTJ': 'x', 'CD': 'x', 'VBZ': 'v', 'CC': 'x', 
           'MD': 'x', 'TO': 'x', 'PDT': 'x', 'WRB': 'x', 'POS': 'x', 
           'ADP': 'x', 'PUNCT': 'x', 'NUM': 'x', 'PART': 'x'}

PUNCTUATION = set("¿`.,!?:*-—()[]{}\"'«»/\\|@#$%^&_+~’、。·=<>\t ")

DO_NOT_CALL_BABELNET = set("¿°¡.,!?:*-—()[]{}\"'«»/\\|@#$%^&_+~’、。·©¢`") | {"''", "``"} 

def safe_split(large_string, split_by):
    if split_by == "":
        return list(large_string)
    return large_string.split(split_by)

    
GREEK_NORM_CACHE = {}

def normalize_greek(text):

    if text not in GREEK_NORM_CACHE:
        

        if isinstance(text, list):
            # If it's the dictionary list, normalize every item in it
            return [normalize_greek(item) for item in text]
    
    
        nfd_form = unicodedata.normalize('NFD', text)
    
        GREEK_NORM_CACHE[text] = "".join(c for c in nfd_form if unicodedata.category(c) != 'Mn')
    return GREEK_NORM_CACHE[text]

TRANSLITERATE_CACHE = {}

def transliterate(word_or_phrase):
    
    if '_' in word_or_phrase:
      
        return '_'.join(transliterate_word(w) for w in word_or_phrase.split('_'))
    else:
        return transliterate_word(word_or_phrase)

def transliterate_word(word):
    if word not in TRANSLITERATE_CACHE:
       
        TRANSLITERATE_CACHE[word] = transliterate_this_word(word)
        
    return TRANSLITERATE_CACHE[word] 

def convert_quad_to_tuple(ours):

    needs_to_happen = False
    if isinstance(ours, list):
        for guy in ours:
            if isinstance(guy, tuple):
                pass
            else:
                needs_to_happen = True
                break
    else:
        needs_to_happen = True
    if not needs_to_happen:
        return ours
    ans = []
    for align in ours.split():
        sb, se, tb, te = align.split('-')
        sb, se, tb, te = int(sb), int(se), int(tb), int(te)
        for x in range(sb, se + 1):

            for y in range(tb, te + 1):
                ans.append((x, y))
    return ans
    
class DBAligner:
    def __init__(self, src_l, tar_l, dictionary='BN', path_to_dict=None, src_join_char='_', tgt_join_char='_', let_cognates=True, provided_lemmas=False, use_transliteration=False, use_cognates_in_dictionary=False):
        self.source_language = src_l
        self.target_language = tar_l
        self.src_join_char = src_join_char
        self.tgt_join_char = tgt_join_char

        self.allows_cognates = let_cognates
        self.lemmas_provided = provided_lemmas
        self.use_transliteration = use_transliteration
        self.use_cognates_in_dictionary = use_cognates_in_dictionary

        if dictionary.lower() == 'BN'.lower():
            self.dict_in_use = 'bn'
            self.dict = {}
            self.load_cache()
            
            import babelnet as bn
            from babelnet import Language
            from babelnet.pos import POS

            self.LANGS = {"tr": Language.TR, "es": Language.ES, 
                     "it": Language.IT, "ar": Language.AR, 
                     "de": Language.DE, "fr": Language.FR, 
                     "en": Language.EN, "ja": Language.JA, 
                     "th": Language.TH, "zh": Language.ZH,
                     "ko": Language.KO, "ro": Language.RO}
            
            self.POS_TAGS = {"VERB": POS.VERB, "NOUN": POS.NOUN, "ADV": POS.ADV, "ADJ": POS.ADJ, "PROPN": POS.NOUN}
            self.max_subseq_length = 10
            
        elif dictionary.lower() == 'custom':
            self.dict_in_use = 'custom'
            self.dict = {}
            self.load_dict(path_to_dict)
            
        else:
            assert False, "please pass third argument as either 'BN' or 'Custom'"

    def no_joins(self, word_one, word_two):

        if self.src_join_char in word_one:
            return False
        elif self.tgt_join_char in word_two:
            return False
        return True

    def cognates(self, w1, w2):
        # Base case: If there are no joins, simply compare the first 3 characters
        if self.no_joins(w1, w2):
            return w1[:3] == w2[:3]

        # Recursive case: Split strings into components
        src_components = w1.split(self.src_join_char)
        tgt_components = w2.split(self.tgt_join_char)

        # Check if EVERY source component matches AT LEAST ONE target component
        src_matched = all(
            any(self.cognates(s, t) for t in tgt_components) 
            for s in src_components
        )
        if not src_matched:
            return False

        # Check if EVERY target component matches AT LEAST ONE source component
        tgt_matched = all(
            any(self.cognates(s, t) for s in src_components) 
            for t in tgt_components
        )
        
        return tgt_matched
            
    def are_synonyms_by_dictionary(self, word_one, word_two, lemma_one, lemma_two, lang_two, lang_one):
        
        word_one = self.clean_dict_word(word_one, self.source_language, self.src_join_char)
        word_two = self.clean_dict_word(word_two, self.target_language, self.tgt_join_char)

        
        
        if self.target_language in ['el', 'grc']:

            lemma_two = normalize_greek(lemma_two)
            word_two = normalize_greek(word_two)
        
        if self.source_language in ['el', 'grc']:
           
            word_one = normalize_greek(word_one)
            lemma_one = normalize_greek(lemma_one)    
           

        if self.allows_cognates:
            
            if self.cognates(word_one, word_two):
              
                return 'strict'
            if self.use_transliteration and self.cognates(transliterate(word_one), transliterate(word_two)):
             
                return 'strict'
                   
        
        
        if self.dict_in_use == 'custom':
            
            return  self.are_synonyms_by_custom(word_one, word_two, lemma_one, lemma_two)
        elif self.dict_in_use == 'bn':
            return are_synonyms_by_bn(word_one, word_two, lang_two, lang_one)
        else:
            assert False

    def every_word_cognates(self, words_one, words_two):
    
        match_one = all(any(self.cognates(w1, w2) for w2 in words_two) for w1 in words_one)
        match_two = all(any(self.cognates(w1, w2) for w1 in words_one) for w2 in words_two)
    
        return match_one and match_two
            
    def are_synonyms_by_custom(self, first_word, second_word, first_lemma, second_lemma):
        # Retrieve base dictionary values with empty lists as safe defaults
        # This prevents us from constantly needing to check "if dict_X is not None"
        first_form = first_word.replace(' ', self.src_join_char)
        dict_first_form = self.dict.get(first_form, [])

        
    
        # 1. Strict Matching
        if second_word in dict_first_form:
         
            return 'strict'
    
        second_form = first_word.replace(self.src_join_char, ' ')
        dict_second_form = self.dict.get(second_form, [])
    
        if second_word in dict_second_form:
         
            return 'strict'

        # 2. Early Loose Matching (First Form)
        second_lemma_lower = second_lemma.lower()
        if second_lemma in dict_first_form or second_lemma_lower in dict_first_form:
          
            return 'loose'
    
        # 3. Cognate and Punctuation Checks
        if self.tgt_join_char in second_word or self.src_join_char in first_word:
            split_first = safe_split(first_word, self.src_join_char)
            split_second = safe_split(second_word, self.tgt_join_char)
    
            if any(token in PUNCTUATION for token in split_first + split_second):

                return False

        # 4. Final Loose Matching (Lemmas and Raw First Word)
        dict_lemma1 = self.dict.get(first_lemma, [])

       

        loose_lemma_targets = {second_lemma, second_word, second_lemma_lower, second_word.lower()}
    
        if any(target in dict_lemma1 for target in loose_lemma_targets):
       
            return 'loose'
        
        dict_first_word = self.dict.get(first_word, [])
        if second_lemma in dict_first_word or second_lemma_lower in dict_first_word:
         
            return 'loose'
        
        return False
  
    def using_custom(self):
        return self.dict_in_use == 'custom'

    def unified_babel_pass(self, src_wds, tgt_wds, src_lms, tgt_lms, align_ans, 
                           unaligned_source_indices, unaligned_target_indices, strict_lemma, 
                           strict_intersect, is_mwe):
    
        prev_string = str(align_ans.string_version())
        unfinished = True
       
        while unfinished:
            proposed_alignments = [] 
            made_changes_this_cycle = False
            
            # 1. Dynamically set our iterators based on the mode
            if is_mwe:
                src_iter_fwd = unaligned_source_indices + consecutive_subsequences(unaligned_source_indices, self.max_subseq_length)
                tgt_iter_fwd = unaligned_target_indices + consecutive_subsequences(unaligned_target_indices, self.max_subseq_length)
            else:
                src_iter_fwd = unaligned_source_indices.copy()
                tgt_iter_fwd = unaligned_target_indices

            # --- FORWARD PASS ---
            for i in src_iter_fwd:
               
                
                word_one = src_wds[i] if isinstance(i, int) else self.src_join_char.join([src_wds[el] for el in i])
                lemma_one = src_lms[i] if isinstance(i, int) else self.src_join_char.join([src_lms[el] for el in i])

                possible_alignment_indices_for_this = []
                less_strict_possible_alignment_indices_for_this = []
                
                for j in tgt_iter_fwd:
                    if is_mwe and isinstance(i, int) and isinstance(j, int):
                        continue
                        
                    word_two = tgt_wds[j] if isinstance(j, int) else self.tgt_join_char.join([tgt_wds[el] for el in j])
                    lemma_two = tgt_lms[j] if isinstance(j, int) else self.tgt_join_char.join([tgt_lms[el] for el in j])

                    are_syn = self.are_synonyms_by_dictionary(word_one, word_two, lemma_one, lemma_two, self.target_language, self.source_language)
                    
                    
                    if are_syn == 'strict':
                       
                        possible_alignment_indices_for_this.append(j)
                    elif are_syn == 'loose':
                     
                        less_strict_possible_alignment_indices_for_this.append(j)
                    

                if not possible_alignment_indices_for_this and not strict_lemma:
                    possible_alignment_indices_for_this += less_strict_possible_alignment_indices_for_this
                

                new_al_src_ind, new_al_tgt_ind = choose_alignment_from_bn_options(
                    possible_alignment_indices_for_this, i, src_wds, tgt_wds, strict_intersect, 'target'
                )   
                
                

                if new_al_src_ind is not None and new_al_tgt_ind is not None:
                  
                    if isinstance(new_al_tgt_ind, list):
                        proposed_alignments.extend([(new_al_src_ind, k) for k in new_al_tgt_ind])
                    else:
                        proposed_alignments.append((new_al_src_ind, new_al_tgt_ind))
            
            # Evaluate forward pass
          
            accept_unconflicting_alignments(proposed_alignments, align_ans, unaligned_source_indices, unaligned_target_indices, src_wds, tgt_wds)
            proposed_alignments = [] 

            if is_mwe:
                tgt_iter_bwd = unaligned_target_indices + consecutive_subsequences(unaligned_target_indices, self.max_subseq_length)
                src_iter_bwd = unaligned_source_indices + consecutive_subsequences(unaligned_source_indices, self.max_subseq_length)
            else:
                tgt_iter_bwd = unaligned_target_indices.copy()
                src_iter_bwd = unaligned_source_indices
            
            # --- BACKWARDS PASS ---
            for j in tgt_iter_bwd:
                word_two = tgt_wds[j] if isinstance(j, int) else self.tgt_join_char.join([tgt_wds[el] for el in j])
                lemma_two = tgt_lms[j] if isinstance(j, int) else self.tgt_join_char.join([tgt_lms[el] for el in j])
       
                possible_alignment_indices_for_this = []
                less_strict_possible_alignment_indices_for_this = []
                
                for i in src_iter_bwd:
                    if is_mwe and isinstance(i, int) and isinstance(j, int):
                        continue
                        
                    word_one = src_wds[i] if isinstance(i, int) else self.src_join_char.join([src_wds[el] for el in i])
                    lemma_one = src_lms[i] if isinstance(i, int) else self.src_join_char.join([src_lms[el] for el in i])
                
                    are_syn = self.are_synonyms_by_dictionary(word_one, word_two, lemma_one, lemma_two, self.target_language, self.source_language)
                    
                    assert not are_syn or not isinstance(are_syn, bool)

                    if are_syn == 'strict':
                        possible_alignment_indices_for_this.append(i)
                    elif are_syn == 'loose':
                        less_strict_possible_alignment_indices_for_this.append(i)
                
                if not possible_alignment_indices_for_this and not strict_lemma:
                    possible_alignment_indices_for_this += less_strict_possible_alignment_indices_for_this
                
                new_al_src_ind, new_al_tgt_ind = choose_alignment_from_bn_options(
                    possible_alignment_indices_for_this, j, src_wds, tgt_wds, strict_intersect, 'source'
                )   
                
                if new_al_src_ind is not None and new_al_tgt_ind is not None:
                    if isinstance(new_al_src_ind, list):
                        proposed_alignments.extend([(k, new_al_tgt_ind) for k in new_al_src_ind])
                    else:
                        proposed_alignments.append((new_al_src_ind, new_al_tgt_ind))

            # Evaluate backward pass
            
            accept_unconflicting_alignments(proposed_alignments, align_ans, unaligned_source_indices, unaligned_target_indices, src_wds, tgt_wds)
            
            # --- TERMINATION LOGIC ---
            # We continue if conflicts were found OR if we successfully made new alignments this round
            curr_string = str(align_ans.string_version())
            if curr_string == prev_string:
                unfinished = False
            prev_string = curr_string
                

    def babelmwe_pass(self, 
                  src_wds, tgt_wds, 
                  src_lms, tgt_lms, 
                  align_ans, 
                  unaligned_source_indices, unaligned_target_indices, 
                  strict_lemma, strict_intersect):
      
      self.unified_babel_pass(src_wds, tgt_wds, src_lms, tgt_lms,
      align_ans, unaligned_source_indices, unaligned_target_indices, 
      strict_lemma, strict_intersect, True)

    def babelnet_pass(self, src_wds, tgt_wds, src_lms, tgt_lms, align_ans, unaligned_source_indices, unaligned_target_indices, strict_lemma, strict_intersect):
      
      self.unified_babel_pass(src_wds, tgt_wds, src_lms, tgt_lms,
      align_ans, unaligned_source_indices, unaligned_target_indices, 
      strict_lemma, strict_intersect, False)

    def intersectmwe_pass(self, src_lang, tar_lang, src_wds, tgt_wds, src_lems, tgt_lems, align_ans, unaligned_source_indices, unaligned_target_indices, strict_lemma):
        self.babelmwe_pass(src_lang, tar_lang, src_wds, tgt_wds, src_lems, tgt_lems, align_ans, unaligned_source_indices, unaligned_target_indices, strict_lemma, False)
        self.babelmwe_pass(src_lang, tar_lang, src_wds, tgt_wds, src_lems, tgt_lems, align_ans, unaligned_source_indices, unaligned_target_indices, strict_lemma, True)
      
    def intersection_pass(self, src_lang, tar_lang, src_wds, tgt_wds, src_lems, tgt_lems, align_ans, unaligned_source_indices, unaligned_target_indices, strict_lemma):
        self.babelnet_pass(src_wds, tgt_wds, src_lems, tgt_lems, align_ans, unaligned_source_indices, unaligned_target_indices, strict_lemma, True)
    
      
    def clean_dict_word(self, word, language, j_c):

        if language in ['el', 'grc']:
            regular_text = normalize_greek(word.replace(' ', j_c).replace('_', j_c))
        else:
            regular_text = word.replace(' ', j_c).replace('_', j_c)

        if self.use_cognates_in_dictionary:
            if j_c not in regular_text:
                return regular_text
            else:
                
                return j_c.join([x[:3] for x in regular_text.split(j_c)])
        else:
            return regular_text
        
    def load_dict(self, addr):
        self.max_subseq_length = 0
        found_words = set()
    
        with open(addr, 'r', encoding='utf-8') as infile:
            for line in infile:
                stripped_line = line.strip()
            
                # Split only once to check validity and unpack simultaneously
                parts = stripped_line.split('\t', maxsplit=1)
                if len(parts) != 2:
                    continue
                
                input_word, translations = parts

                input_word = self.clean_dict_word(input_word, self.source_language, self.src_join_char)  
            

                self.max_subseq_length = max(self.max_subseq_length, input_word.count(self.src_join_char))
            
                found_words.add(input_word)
            
                for translation in translations.split():

                    
                    translation = self.clean_dict_word(translation, self.target_language, self.tgt_join_char)
                
                    # Perform replacements once and store in a variable
                    clean_trans = translation.replace(' ', self.tgt_join_char).replace('_', self.tgt_join_char)
                
                    # setdefault() creates the list if it doesn't exist, eliminating the if/else block
                    self.dict.setdefault(input_word, []).append(clean_trans)

                    
                
                    self.max_subseq_length = max(self.max_subseq_length, clean_trans.count(self.tgt_join_char))

        self.max_subseq_length = min(self.max_subseq_length, 3)  # For now, just assume no MWE longer than 3 words
        print(f"Loaded dictionary with length {len(self.dict)} and max subsequence length {self.max_subseq_length}")


                        
    def new_align(self, src, tgt, srcl, tgtl, steps=3):
       
        # Use tokenization if the input is a list, otherwise tokenize ourselves using spaces
        def to_list(data):
            if isinstance(data, str): return data.split()
            if isinstance(data, list): return data.copy()
            raise TypeError(f"Expected string or list, got {type(data)}")

        source_words = to_list(src)
        target_words = to_list(tgt)
       
       
        if self.lemmas_provided:
            assert srcl is not None
            source_lemmas = to_list(srcl)
            assert tgtl is not None
            target_lemmas = to_list(tgtl)
        else:
            if self.use_cognates_in_dictionary:
                source_lemmas = [a[:3] for a in source_words]
                target_lemmas = [a[:3] for a in target_words]
            else:
                assert srcl is not None
                assert tgtl is not None
                source_lemmas = [a for a in source_words]
                target_lemmas = [a for a in target_words]


        
                     
        aligns = AlignlistObj([], source_words, target_words)
    
        unaligned_source_indices = list(range(len(source_words)))
        unaligned_target_indices = list(range(len(target_words)))
      
        if steps == 4:
            self.intersectmwe_pass(self.source_language, self.target_language, 
                                  source_words, target_words, 
                                  source_lemmas, target_lemmas,
                                  aligns, 
                                  unaligned_source_indices, unaligned_target_indices, 
                                  False)

      
        if steps > 0: 
            self.intersection_pass(self.source_language, self.target_language, 
                              source_words, target_words, 
                              source_lemmas, target_lemmas,
                              aligns, 
                              unaligned_source_indices, unaligned_target_indices, 
                              False)
       
        str_pairs = aligns.string_of_pairs(source_words, target_words)
      
        
        if steps > 1:
            self.babelmwe_pass(source_words, target_words, 
                          source_lemmas, target_lemmas,
                          aligns, 
                          unaligned_source_indices, unaligned_target_indices, 
                          False, False)
            
            str_pairs = aligns.string_of_pairs(source_words, target_words)
                       
            self.babelnet_pass(
                          source_words, target_words, 
                          source_lemmas, target_lemmas,
                          aligns, 
                          unaligned_source_indices, unaligned_target_indices, 
                          False,
                          False)
        
        str_pairs = aligns.string_of_pairs(source_words, target_words)
      
      
        if steps > 2:
            simalign_pass(self.source_language, self.target_language, 
                          source_words, target_words, 
                          aligns, unaligned_source_indices, unaligned_target_indices, self)  
        str_pairs = aligns.string_of_pairs(source_words, target_words)
        

        aligns.assert_no_conflicts()
       
        answer = aligns.string_version()

        str_pairs = aligns.string_of_pairs(source_words, target_words)
            

        return answer
                
    
    
def sort_by_first_number(s: str) -> str:
    # sort by the first number in each group

    groups = s.split()  # split by spaces
    groups.sort(key=lambda g: int(g.split('-')[0]))

    return ' '.join(groups) 
    
class AlignlistObj:
  
  def __init__(self, list_start, source, target):
      
      self.source = source
      self.target = target
      self.alignments = list_start
      
  def _get_spans(self, pair):
        if len(pair) == 4:
            return pair # Already a quadrad
        
        p0, p1 = pair[0], pair[1]
        s_start = p0 if isinstance(p0, int) else min(p0)
        s_end   = p0 if isinstance(p0, int) else max(p0)
        t_start = p1 if isinstance(p1, int) else min(p1)
        t_end   = p1 if isinstance(p1, int) else max(p1)
        
        return s_start, s_end, t_start, t_end
    
  def conflict(self, quadrad):
      
      # Check if a span conflicts with the current alignments
      if len(quadrad) == 4:
        s_start, s_end, t_start, t_end = quadrad
      else:
          assert len(quadrad) == 2
          s_start, s_end, t_start, t_end = quadrad[0], quadrad[0], quadrad[1], quadrad[1]
      for other_quadrad in self.alignments:
         
          if other_quadrad[0] <= s_start <= other_quadrad[1] or other_quadrad[0] <= s_end <= other_quadrad[1]:
              return True
          if s_start <= other_quadrad[0] <= s_end or s_start <= other_quadrad[1] <= s_end:
              return True
          if other_quadrad[2] <= t_start <= other_quadrad[3] or other_quadrad[2] <= t_end <= other_quadrad[3]:
              return True
          if t_start <= other_quadrad[2] <= t_end or t_start <= other_quadrad[3] <= t_end:
              return True
          
      return False
  
  def assert_no_conflicts(self):
      
      for quadrad in self.alignments:
          s_start, s_end, t_start, t_end = self._get_spans(quadrad)
          for other_quadrad in self.alignments:
              
              if other_quadrad != quadrad:
                  if other_quadrad[0] <= s_start <= other_quadrad[1] or other_quadrad[0] <= s_end <= other_quadrad[1]:
                    assert False
                  if s_start <= other_quadrad[0] <= s_end or s_start <= other_quadrad[1] <= s_end:
                    assert False
                  if other_quadrad[2] <= t_start <= other_quadrad[3] or other_quadrad[2] <= t_end <= other_quadrad[3]:
                    print(other_quadrad, quadrad)
                    assert False
                  if t_start <= other_quadrad[2] <= t_end or t_start <= other_quadrad[3] <= t_end:
                    assert False
              
  
  def string_of_pairs(self, src_tok, tgt_tok):
      
      ans = ''
      for guy in convert_quad_to_tuple(self.string_version()):
          ans += src_tok[guy[0]] + ' ' + tgt_tok[guy[1]] + '\n'

      return ans 
      
  def add(self, pair):
      self.alignments.append(self._get_spans(pair))
      
  def string_version(self):
      # Get string representaiton
      ans = ''
      for guy in self.alignments:
          assert len(guy) == 4
          ans += str(guy[0]) + '-' + str(guy[1]) + '-' + str(guy[2]) + '-' + str(guy[3]) + ' '
      return sort_by_first_number(ans)
          
        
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
        return engans
    
# ENGLISH_FUNCTION_WORDS = read_function_words('/home/dbasil1/misc/WList.pm')

def erase_cache():
    SYNSET_CACHED_DICT.clear()
    ALIGNMENT_CACHE.clear()
    STEM_CACHE.clear()
    _LEMMATIZER_CACHE.clear()
    
   
def get_synsets_cachable(word, lang, pos=None):
    raise NotImplementedError("This function is not currently implemented because of the cost of calling BabelNet. If you want to use it, implement caching and make sure to call erase_cache() between sentences.")
    return SYNSET_CACHED_DICT[index]
    

def are_synonyms_by_bn(word1, word2, lang2, j_c, lang1):
    
    raise NotImplementedError("This function is not currently implemented because of the cost of calling BabelNet. If you want to use it, implement caching and make sure to call erase_cache() between sentences.")
 

def simalign_cachable(source, target):
    key = source + '<and>' + target
    if key in ALIGNMENT_CACHE:
        pass
    else:
        ALIGNMENT_CACHE[key] = SIMALIGNER.get_word_aligns(source, target)
    return ALIGNMENT_CACHE[key]['itermax']

def add_nonvetoed_alignment(a, s, sentone, senttwo):
    if not veto(s[0], s[1], sentone, senttwo):
        a.add(s)


def add_alignment(a, s):
    a.add(s)
    
def mean(list_of_vals):
    return sum(list_of_vals) / len(list_of_vals)
    
def choose_diagonally(possible_inds, index, known_index_length, alt_index_length):
    if len(possible_inds) == 1:
        return index, possible_inds[0]
   
   
    flat_possible_indices = []
    list_possibilities = []
    for item in possible_inds:
        if isinstance(item, int):
            flat_possible_indices.append(item)
        elif isinstance(item, list):
            list_possibilities.append(item)
            for guy in item:
                flat_possible_indices.append(guy)
    
  
    if isinstance(index, list):
        position = mean(index)
    else:
        position = index
    src_distance_through = position / known_index_length
    tgt_distances_through = [a / alt_index_length for a in flat_possible_indices]
    
    
    best_closeness = 99999
    best_ans = None
    for i, tgt_dist in enumerate(tgt_distances_through):
        closeness = abs(tgt_dist - src_distance_through)
        if closeness < best_closeness:
            best_closeness = closeness
            best_ans = flat_possible_indices[i]
            
    for guy in list_possibilities:
        if best_ans in guy:
           
            return index, best_ans
    return index, best_ans
    
    
def mwe_intersectalign(index, simals, pis, iwk):
    
    good = True
    for pi in pis + [index]:
        if isinstance(pi, list):
            good = False
    if isinstance(index, int):
        s_side_inds_flat = [index]
    else:
        s_side_inds_flat = index
        
    if good:
        
        return [a for a in simals if a[iwk] == index and a[1 - iwk] in pis]
    else:
        ans = []
        for pi in pis:
            this_pi_valid = True
            if isinstance(pi, int):
                for guy in s_side_inds_flat:
                    if (guy, pi) in simals:
                        pass
                    else:
                        this_pi_valid = False
                
            elif isinstance(pi, list):
                for x in pi:
                    for guy in s_side_inds_flat:
                        if (x, guy) in simals:
                            pass
                        else:
                            this_pi_valid = False
            if this_pi_valid:
                    ans.append((index, pi))
                        
        return ans
     
        
    
def choose_alignment_from_bn_options(poss_indices, index, src_wds, tgt_wds, intersect_pass, choosing):
    
    
    # We have multiple options according to BabelNet, choose them based on SimAlign info
    
    simaligns = simalign_cachable(' '.join(src_wds), ' '.join(tgt_wds))
    
    if choosing == 'source':
        relevant_wds = tgt_wds
        ind_we_know = 1
        ind_we_dont = 0
        other_wds = src_wds
    elif choosing == 'target':
        relevant_wds = src_wds
        other_wds = tgt_wds
        ind_we_know = 0
        ind_we_dont = 1
   
    intersectaligns_of_token = mwe_intersectalign(index, simaligns, poss_indices, ind_we_know) # intersection of alignments
        
    intersectaligns_of_token = [a for a in simaligns if a[ind_we_know] == index and a[ind_we_dont] in poss_indices]
    
    
    if len(intersectaligns_of_token) == 1:
           
        return intersectaligns_of_token[0]
    elif len(intersectaligns_of_token) > 1:
    
              
        confirmed_poss_indices = [a[ind_we_dont] for a in intersectaligns_of_token]
        
        most_diagonal_alignment = choose_diagonally(confirmed_poss_indices, index, len(relevant_wds), len(other_wds))
     
        return most_diagonal_alignment[ind_we_know], most_diagonal_alignment[ind_we_dont]
    elif intersect_pass:
        return None, None
    elif len(intersectaligns_of_token) == 0 and len(poss_indices) > 0:
        
        # none of the alignments are supported by simalign, but let's choose one by virtue of diagonality
        most_diagonal_alignment = choose_diagonally(poss_indices, index, len(relevant_wds), len(other_wds))
      
        return most_diagonal_alignment[ind_we_know], most_diagonal_alignment[ind_we_dont]
    
    
    return None, None
    
    
def find_diag_score(align, len_one, len_two):
    first_dist = align[0] / len_one
    second_dist = align[1] / len_two
    return abs(first_dist - second_dist)
    
def sorted_by_diagonal_closeness(t, l1, l2):
    return sorted(t, key=lambda p: find_diag_score(p, l1, l2))
    
    
def no_conflict(l, curr):
    for other in l:
        if other[0] == curr[0] or other[1] == curr[1]:
            return False
    return True
    
def diagonally_restricted(t_a, length_one, length_two):
    
    ans = []
    
    for entry in sorted_by_diagonal_closeness(t_a, length_one, length_two):
        if no_conflict(ans, entry):
            ans.append(entry)
        
        
    return ans

def accept_all_alignments(proposed, alignments, usi, uti, toks1, toks2):
    unfinished = False
    to_add = []
    for pair in proposed:
        if not alignments.conflict(pair):
            to_add.append(pair)
            
    to_add = diagonally_restricted(to_add, len(toks1), len(toks2))
    for pair in to_add:
        add_nonvetoed_alignment(alignments, pair, toks1, toks2)
        safe_remove(usi, pair[0])
        safe_remove(uti, pair[1])
          
    
    return unfinished

def safe_remove(s, element):
    if isinstance(element, int):
        
        if element in s:
            s.remove(element)
    elif isinstance(element, list):
      
        for guy in element:
        
            s.remove(guy)
        
       
    
def flatten(mixed_list):
    result = []
    for item in mixed_list:
        if isinstance(item, list):
            result.extend(item)
        else:
            result.append(item)
    return result


    
def get_claimed(mylist):
    ans_s, ans_t = [], []
   
    for guy in mylist:
      
        assert isinstance(guy, tuple) and len(guy) == 2
        if isinstance(guy[0], int) and isinstance(guy[1], int):
            ans_s.append(guy[0])
            ans_t.append(guy[1])
        else:
            if isinstance(guy[0], list):
                for fella in guy[0]:
                    ans_s.append(fella)
            if isinstance(guy[1], list):
                for fella in guy[1]:
                    ans_t.append(fella) 
            if isinstance(guy[0], int):
                ans_s.append(guy[0])
            if isinstance(guy[1], int):
                ans_t.append(guy[1])
    return ans_s, ans_t
  
def claimed_by(arg):
    claimed = []
    if isinstance(arg, int):
        claimed.append(arg)
    elif isinstance(arg, list):
        for guy in arg:
            claimed.append(guy)  
    return claimed
   
def claims(p, s, t):

    # 1. Guard clause: fail early with a helpful error message
    if not (isinstance(p, tuple) and len(p) == 2):
        raise ValueError(f"Expected a 2-tuple for 'p', but got {type(p).__name__}: {p}")

    # 2. Fast path for basic integers
    if isinstance(p[0], int) and isinstance(p[1], int):
        return p[0] in s or p[1] in t

    # 3. Consolidated return for complex claims
    return (
        any(token in s for token in claimed_by(p[0])) or 
        any(token in t for token in claimed_by(p[1]))
    )
    
def subsumes(other_match, match):
    
    if isinstance(other_match[0], int):
        o_claim_s = [other_match[0]]
    else:
        o_claim_s = other_match[0]
        
    if isinstance(other_match[1], int):
        o_claim_t = [other_match[1]]
    else:
        o_claim_t = other_match[1]
        
    if isinstance(match[1], int):
        claim_t = [match[1]]
    else:
        claim_t = match[1]
    
    if isinstance(match[0], int):
        claim_s = [match[0]]
    else:
        claim_s = match[0]
    for guy in claim_s:
        if guy not in o_claim_s:
         
            return False
    for guy in claim_t:
        if guy not in o_claim_t:
            
            return False
    
    return True
    
    
def generalize_if_possible(proposed):
    '''If one proposed alignment strictly contains another, use that one'''
    for match in proposed:
        for other_match in proposed:
            if other_match != match and subsumes(other_match, match):
                proposed.remove(match)
                break
    return proposed
    
    
def accept_unconflicting_alignments(proposed, alignments, usi, uti, toks1, toks2):
    
    proposed = generalize_if_possible(proposed)
       
    unfinished = False
    claimed_src_indices, claimed_tar_indices = get_claimed(proposed)
    
    conflicted_tgt_indices = [i for i in set(claimed_tar_indices) if claimed_tar_indices.count(i) > 1]
    conflicted_src_indices = [i for i in set(claimed_src_indices) if claimed_src_indices.count(i) > 1]
    
   
    for pair in proposed:
       
        if not claims(pair, conflicted_src_indices, conflicted_tgt_indices):
            add_nonvetoed_alignment(alignments, pair, toks1, toks2)
            
            safe_remove(usi, pair[0])
            safe_remove(uti, pair[1])
            
           
        else:
                       
            unfinished = True

    alignments.assert_no_conflicts()
    return unfinished
    
def consecutive_subsequences(nums, max_len): 
   

    if not nums:
        return []

    nums = sorted(set(nums))  # Sort and remove duplicates
    subsequences = []
    start = 0

    for i in range(1, len(nums) + 1):
        # If end of list or break in adjacency
        if i == len(nums) or nums[i] != nums[i - 1] + 1:
            segment = nums[start:i]
            # Generate all subsequences of length >= 2 from the segment
            for j in range(len(segment)):
                for k in range(j + 2, len(segment) + 1):
                    
                    subseq = segment[j:k]
                    if max_len is None or len(subseq) <= max_len:
                        subsequences.append(subseq)
            start = i
   
    return subsequences

  

def are_aligned(ind_one, ind_two, alignments):
    return (ind_one, ind_two) in alignments
    
        
def veto(i, j, src_ws, tgt_ws):
    w1 = src_ws[i] if isinstance(i, int) else ' '.join([src_ws[k] for k in i])
    w2 = tgt_ws[j] if isinstance(j, int) else ' '.join([tgt_ws[k] for k in j])
    
    # Check if exactly one of them is punctuation (using XOR logic via !=)
    if (w1 in PUNCTUATION) != (w2 in PUNCTUATION):
        return True
        
    # Check if exactly one of them is a parenthesis
    PARENS = ['(', ')']
    if (w1 in PARENS) != (w2 in PARENS):
        return True
        
    return False
         
def simalign_pass(sl, tl, src_wds, tgt_wds, align_ans, unaligned_source_indices, unaligned_target_indices, a):
  unfinished = True
  previous_cycle = None
  
  # Loop until nothing changes
  while unfinished:
      
    
    proposed_alignments = []
    simaligns = simalign_cachable(' '.join(src_wds), ' '.join(tgt_wds))
    
   
    # Iterate through proposed alignments
    for i in unaligned_source_indices.copy():
        possible_alignment_indices_for_this = []
        for j in unaligned_target_indices:

            # Add any that are valid
            if are_aligned(i, j, simaligns) and not veto(i, j, src_wds, tgt_wds):
                possible_alignment_indices_for_this.append(j)
                assert j in unaligned_target_indices
                
        # Ensure correct formatting
        for x in possible_alignment_indices_for_this:
            assert x in unaligned_target_indices
            
        # Use the diagonal heuristic to break ties
        most_diagonal = choose_diagonally(possible_alignment_indices_for_this, i, len(src_wds), len(tgt_wds))
        
        
        new_al_src_ind, new_al_tgt_ind = most_diagonal[0], most_diagonal[1]
        
        # if we made a new alignment, remove these from the list of indices that can be aligned still
        if new_al_src_ind is not None and new_al_tgt_ind is not None:
            
            assert new_al_tgt_ind in unaligned_target_indices
           
            proposed_alignments.append(most_diagonal)
    
    
    unfinished = accept_unconflicting_alignments(proposed_alignments, align_ans, unaligned_source_indices, unaligned_target_indices, src_wds, tgt_wds)
    previous_cycle = proposed_alignments.copy()
    
    # If nothing has changed, we're done.
    if proposed_alignments == previous_cycle:
    
        accept_all_alignments(proposed_alignments, align_ans, unaligned_source_indices, unaligned_target_indices, src_wds, tgt_wds)
       
        return 
   