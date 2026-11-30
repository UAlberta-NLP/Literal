import subprocess
import unicodedata

def normalize_greek(text):

    if isinstance(text, list):
        # If it's the dictionary list, normalize every item in it
        return [normalize_greek(item) for item in text]
    
    
    nfd_form = unicodedata.normalize('NFD', text)
    
    
    return "".join(c for c in nfd_form if unicodedata.category(c) != 'Mn')

TRANSLITERATION_MAP = {

    
  'ΰ': 'y',
  'α': 'a',
  'β': 'v',
  'γ': 'g',
  'δ': 'd',
  'ε': 'e',
  'ζ': 'z',
  'η': 'i',
  'θ': 'th',
  'ι': 'i',
  'κ': 'c',
  'λ': 'l',
  'μ': 'm',
  'ν': 'n',
  'ξ': 'x',
  'ο': 'o',

  'π': 'p',
  'ρ': 'r',
  'ς': 's',
  'σ': 's',
  'τ': 't',
  'υ': 'y',
  'φ': 'f',
  'χ': 'ch',
  'ψ': 'ps',
  'ω': 'o',
  'ϊ': 'i',
  'Ϋ': 'Y',  # Capital Upsilon with dialytika
  'ό': 'o',
  'ύ': 'u',
  'ώ': 'o',
#  '': '',    # FF not used

  '’': 'A',
  'Έ': 'E',

  'ΐ': 'i',
  'Α': 'A',
  'Β': 'B',
  'Γ': 'G',
  'Δ': 'D',
  'Ε': 'E',
  'Ζ': 'Z',
  'Η': 'I',
  'Θ': 'Th',
  'Ι': 'I',
  'Κ': 'C',
  'Λ': 'L',
  'Μ': 'M',
  'Ν': 'N',
  'Ξ': 'X',
  'Ο': 'O',

  'Π': 'P',
  'Ρ': 'R',
#  '': '',  # not used
  'Σ': 'S',
  'Τ': 'T',
  'Υ': 'Y',
  'Φ': 'F',
  'Χ': 'Ch',
  'Ψ': 'Ps',
  'Ω': 'O',
  'Ϊ': 'I',
  'ϋ': 'y',
  'ά': 'a',
  'έ': 'e',
  'ή': 'i',
  'ί': 'i',

  '΄': '',    # error ?
}

TRANSLATION_TABLE = str.maketrans(TRANSLITERATION_MAP)

def transliterate_greek(text):
    # Decompose into base letters and combining marks
    nfd_form = unicodedata.normalize('NFD', text)
    
    result = []
    COMBINING_ROUGH_BREATHING = '\u0314' # The Unicode for 'dasia' (adds the 'h')
    
    i = 0
    while i < len(nfd_form):
        char = nfd_form[i]
        
        # 1. Translate the base character using the map, default to char if not found
        mapped_char = TRANSLITERATION_MAP.get(char, char)
        
        # 2. Look ahead for combining marks applied to this character
        is_rough = False
        j = i + 1
        while j < len(nfd_form) and unicodedata.category(nfd_form[j]) == 'Mn':
            if nfd_form[j] == COMBINING_ROUGH_BREATHING:
                is_rough = True
            j += 1
            
        # 3. Apply the 'h' logic if the rough breathing mark was found
        if is_rough and mapped_char.isalpha():
            if char.isupper():
                # E.g., Ὑ -> Hy, Ῥ -> Rh
                mapped_char = 'H' + mapped_char.lower()
            else:
                # E.g., ὑ -> hy, ῥ -> rh
                mapped_char = 'h' + mapped_char
                
        result.append(mapped_char)
        
        # Skip over the combining marks since we've already processed/discarded them
        i = j 
        
    return "".join(result)

def transliterate_this_word(w):
    old_w = w
    ans_curr = transliterate_greek(w)
    w = normalize_greek(w)
    
    ans_prev = w.translate(TRANSLATION_TABLE)
    if ans_prev != ans_curr:
        
        
        print("GOING TO RETURN", ans_prev, "INSTEAD OF", ans_curr, "FOR", old_w)
        
        pass
    
    return ans_prev

def transliterate_this_word_perl(w):

    w = normalize_greek(w)

    command = ["perl", "grk2rom.pl"]

    result = subprocess.run(command, input=w, capture_output=True, text=True)

    if result.returncode == 0:
        return result.stdout.strip()
    else:
        raise ValueError("This couldnt be transliterated somehow!")

# print(transliterate_this_word('αι'))

