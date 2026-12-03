import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.literalnessmeasures as measures
import src.utils as utils


DEFAULT_DB_ALIGN_ARGS = {
    "batch_spacy": False,
    "cognates": True,
    "transliteration": True,
    "cognate_dictionary": True,
    "lemmatization_provided": False,
    "writing": False,
    "src_only": False,
}

def main():
    eng_sent = 'Green, grass is'
    fre_sent = "l'herbe est verte"
    dict_path = 'dictionaries/en-fr-sample.tsv'
    aligner = 'db'
    
    mono_score = measures.get_literalness_mono(eng_sent, fre_sent, None,
                                               dict_path, 'en', 'fr',
                                               'None', aligner, DEFAULT_DB_ALIGN_ARGS,
                                               False,
                                               utils.hash_dict(DEFAULT_DB_ALIGN_ARGS))
    cm_score = measures.get_literalness_cm(eng_sent, fre_sent, None,
                                               dict_path, 'en', 'fr',
                                               'None', aligner, DEFAULT_DB_ALIGN_ARGS,
                                               False,
                                               utils.hash_dict(DEFAULT_DB_ALIGN_ARGS))
    print("Consider Sentence Pair:", eng_sent, fre_sent)
    print("Sentence pair achieves a MONO score of", mono_score)
    print("Sentence pair achieves a CM score of", cm_score)

if __name__ == "__main__":
    main()