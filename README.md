# Quantifying Literal Translation via Lexical Alignment and Monotonicity

Code and evaluation benchmarks for the paper **Quantifying Literal Translation via Lexical Alignment and Monotonicity**.

---

## Abstract

Existing computational measures of literalness remain under-evaluated, largely due to the lack of reliable benchmarks. To address this gap, we construct a dataset composed of 17 different English translations of the New Testament, together with an expert reference partial ordering derived from scholarly rankings of literalness. We establish an operational definition of literal translation, from which we derive three metrics. Evaluation on the new dataset demonstrates that the monotonicity of lexical alignments correlates strongly with human judgment, outperforming prior syntax-based measures while remaining computationally efficient.

---

## Release Status

This repository will be updated by the date of publication to include:

- **Metrics and Alignment:** Implementations of `MONO`, `CM`, `ENT`, and `DBAlign`.
- **Dictionary Pipeline:** Lexicon construction scripts for generating `dictionaries/grc-en.tsv`. *(Due to upstream licensing restrictions, raw biblical texts from Targum and JHUBC are not redistributed directly.)*
- **Evaluation:** Scripts to compute Goodman–Kruskal's $\gamma$ and Spearman's $\rho$ against human reference rankings, and to run bootstrap significance tests.
- **Comparison Systems:** Implementations for reproducing baseline and syntax-based comparison measures.

---

## Repository Structure

```text
.
├── dataset/
│   ├── constructdataset.py          # Parse Targum and JHUBC sources into dataset.tsv
│   └── dataset.tsv                  # Constructed 7,668-verse parallel corpus (generated locally)
├── dictionaries/
│   └── grc-en.tsv                   # Generated Greek–English lexicon
├── evaluation/
│   └── eval_rankings.py             # Gamma and Spearman rank correlation evaluation
├── example/
│   ├── goldmatrixtransitive.tsv     # Expert reference pairwise partial ordering
│   └── runexperiment.py             # Main experiment runner across all 17 translations
├── llms/                            # LLM entailment (ENT) and literalness baseline pipeline
│   ├── analyze.py                   # Summarize LLM result files into a single table
│   ├── entailmenttest.py            # Evaluate a single English–Greek translation pair
│   ├── runall.py                    # Run all 17 translations against their paired Greek texts
│   ├── prompts/
│   │   ├── entailment/
│   │   │   └── entailment_binary.txt
│   │   └── literal/
│   │       └── literal_binary.txt
│   ├── res/
│   │   └── results/
│   │       ├── entail/              # Populated by runall.py (<ENG>_<GRK>.tsv)
│   │       └── literal/             # Populated by runall.py --task literal (<ENG>_<GRK>.tsv)
│   └── src/
│       └── llmhelper.py             # LLM judge and helper utilities
├── pickles/                         # Alignment, parse, and tokenization caches
├── res/
│   └── WList.pm                     # Function word lists
└── src/
    ├── align_utils.py               # Alignment helpers
    ├── comparisonmeasures.py        # Baseline and syntax-based comparison measures
    ├── literalnessmeasures.py       # MONO, CM, ENT, and COMPOSITE metrics
    ├── stanza_helpers.py            # Stanza dependency parsing wrappers
    ├── transliterate.py             # Greek–Latin transliteration utilities
    └── utils.py                     # Shared text, dictionary, and caching utilities
```

---

## Data and Dictionary Setup

### 1. Data Generation
Once the Targum and JHUBC corpora have been obtained from their respective creators, run `constructdataset.py` to parse and construct `dataset/dataset.tsv`:

```bash
cd dataset
python constructdataset.py --targum-dir <TARGUM_DIR> --jhu-dir <JHUBC_DIR>
cd ..
```

### 2. Dictionary Generation *(TODO)*
> Construction scripts for generating `dictionaries/grc-en.tsv` will be added here prior to publication.

---

## Replicating Experiments

Once `dataset/dataset.tsv` and `dictionaries/grc-en.tsv` are in place, run the pipeline in two steps:

### Step 1: Generate LLM Outputs (`ENT` & LLM Baseline)
The `ENT` and composite metrics, as well as the direct LLM baseline, depend on verse-level LLM judgments. Generate those first from inside `llms/`:

```bash
cd llms
python runall.py                 # Writes ENT outputs to llms/res/results/entail/
python runall.py --task literal  # Writes LLM baseline outputs to llms/res/results/literal/
```

To inspect a standalone summary table of all outputs in `llms/res/results/`:

```bash
python analyze.py
```

### Step 2: Run All Metrics and Evaluations
Return to the repository root and run the main experiment script:

```bash
cd ..
python example/runexperiment.py --dictionary dictionaries/grc-en.tsv --dataset dataset/dataset.tsv
```

This computes scores across all 17 translations and prints a tab-separated summary table with per-version scores, induced rankings, Goodman–Kruskal's $\gamma$, and Spearman's $\rho$ for all baselines, comparison systems, and proposed metrics.

---

## Citation

Citation details will be added upon publication.