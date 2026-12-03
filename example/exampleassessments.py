import argparse
import csv
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.comparisonmeasures as comparisons
import src.literalnessmeasures as measures
import src.utils as utils
from evaluation.eval_rankings import get_gamma, get_spearman


def main():
    print("OK")
    eng_sent = 'The dog chased the cat.'
    fre_sent ='Le chat était poursuivi par le chien.'
    dict_path = 'dictionaries/en-fr-sample.tsv'
    mono_score = measures.get_literalness_mono(eng_sent, fre_sent, None,
                                               dict_path, 'en', 'fr',
                                               'None', aligner, aligner_arguments,
                                               False,
                                               utils.hash_dict(aligner_arguments))
    cm_score = measures.get_literalness_cm(eng_sent, fre_sent, None,
                                               dict_path, 'en', 'fr',
                                               'None', aligner, aligner_arguments,
                                               False,
                                               utils.hash_dict(aligner_arguments))

if __name__ == "__main__":
    main()