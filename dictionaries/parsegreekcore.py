import csv
# https://dcc.dickinson.edu/greek-core-list

ANS_DICT = {}

with open('greek-core-list.csv', 'r', encoding='utf8') as inf:
    reader = csv.reader(inf)
    for row in reader:
   
        if row[0] != 'Headword':
            greek = row[0]
            eng = row[1]
            
            for greek_word in greek.split():
                for english_word in eng.split():
                    if '(' not in english_word and ')' not in english_word and '.' not in english_word:
                        english_w = english_word.strip(',').strip(';')
                        greek_w = greek_word.strip(',')
                        if english_w not in ANS_DICT:
                            ANS_DICT[english_w] = []
                        if greek_w not in ANS_DICT[english_w]:
                            ANS_DICT[english_w].append(greek_w)

with open('eng-gre.tsv', 'w', encoding='utf8') as outf:
    for key in ANS_DICT:
        if len(key) > 0:
            outf.write(key + '\t' + ' '.join(ANS_DICT[key]) + '\n')
                    
                    
                    
            
        
    
