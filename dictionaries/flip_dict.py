

with open('stepandotherdict.tsv', 'r', encoding='utf8') as dictf:
    dictf_lines = [x.strip() for x in dictf.readlines()]

reversed_dict = {}

for line in dictf_lines:
    if not line:
        continue
    parts = line.split('\t')
    if len(parts) < 2:
        print(f"Warning: Line '{line}' does not have at least two columns.")
        continue
    english_word = parts[0].strip().replace(' ', '_')
    french_words = [w.strip() for w in parts[1].split()]
    
    for fr_word in french_words:
        if fr_word not in reversed_dict:
            reversed_dict[fr_word] = set()
        reversed_dict[fr_word].add(english_word)

with open('reverseddict.tsv', 'w', encoding='utf8') as outf:
    for fr_word, eng_words in reversed_dict.items():
        outf.write(fr_word + '\t' + ' '.join(eng_words) + '\n')