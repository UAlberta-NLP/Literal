# Quantifying Literal Translation via Lexical Alignment and Monotonicity

Code and evaluation resources for our study of computational measures of literal translation. We introduce **KOINE**, a benchmark built from 17 English New Testament translations and an expert-derived partial ordering of their relative literalness, and evaluate lexical alignment measures against that ordering.

> **Release status:** The paper is not yet published, so publication links and full citation details will be added later. The source corpora are not redistributed; see [Data access](#data-access-and-rights).

## Overview

The paper defines literal translation through bidirectional entailment, one-to-one conceptual correspondence, and monotonic word order. The repository implements three proposed measures (MONO, CM, and ENT), a composite, and comparison systems, including alignment- and syntax-based baselines.


## Repository layout

```text
.
|-- dataset/                 # Corpus builder; generated TSV is not included
|-- dictionaries/            # Lexicon builder and French example lexicon
|-- evaluation/
|   |-- bootstrap.py         # Paired bootstrap comparison of two measures
|   `-- eval_rankings.py     # Gamma and Spearman evaluation
|-- example/
|   |-- goldmatrixtransitive.tsv  # Expert pairwise partial ordering
|   |-- exampleassessments.py     # Small French example
|   `-- runexperiment.py          # Full 17-version metric evaluation
|-- llms/                    # Entailment and direct LLM baseline workflows
|-- src/                     # Measures, alignment, parsing, and shared utilities
|-- requirements.txt         # Core environment (Python 3.8)
`-- requirements-llm.txt     # LLM environment (Python 3.10+)
```

## Quick start

The project uses two environments because the BabelNet Python package used depends on Python 3.8, while the LLM environment uses models from Transformers which require Python 3.10 or newer. Therefore, please create two conda environments. Run dictionary construction and the metrics in `literal-core`; generate LLM judgments in `literal-llm`.

Create the core environment from the repository root:

```bash
conda create -n literal-core python=3.8 pip -y
conda activate literal-core
python -m pip install -r requirements.txt
```

Download the language resources used by the NLP pipelines:

```bash
python -m spacy download en_core_web_lg
python -m spacy download el_core_news_lg
python -m spacy download fr_core_news_lg
python -c "import stanza; stanza.download('en'); stanza.download('grc')"
python -m nltk.downloader wordnet omw-1.4
```

To try the bundled French example (no Bible corpus or Greek lexicon required):

```bash
python example/exampleassessments.py
```

The LLM environment is optional unless you need ENT judgments or the direct LLM baseline. Create it separately:

```bash
conda create -n literal-llm python=3.10 pip -y
conda activate literal-llm
python -m pip install -r requirements-llm.txt
```

## Data access and rights

The raw Targum and JHUBC biblical corpora are not included. Obtain them from their respective providers before constructing the KOINE dataset. Follow each source's access terms and the individual translation licenses. The Greek-English lexicon also uses the [Dickinson Greek Core List](https://dcc.dickinson.edu/greek-core-list), [STEPBible data](https://github.com/STEPBible/STEPBible-Data), and BabelNet; review their licenses and access conditions before use.

Dictionary construction needs BabelNet online access. Configure `babelnet_conf.yml` in the repository root (or set `BABELNET_CONF`) with your API key according to the [BabelNet API instructions](https://pypi.org/project/babelnet/). Do not commit the key or configuration file.

## Reproduce the experiments

### 1. Construct the parallel dataset

After obtaining the Targum and JHUBC data, run the dataset builder from the `dataset/` directory. Supply paths to the corpus locations on your machine:

```bash
cd dataset
python constructdataset.py --targum-dir <TARGUM_DIR> --jhu-dir <JHUBC_DIR>
cd ..
```

This writes `dataset/dataset.tsv` and the verse-mapping intermediate file.

### 2. Build the Greek-English lexicon

With the core environment active and BabelNet configured, run from the repository root. `--step-dir` accepts either the STEPBible repository directory or the full path to its Greek Translators Brief lexicon file.

```bash
python dictionaries/constructdictionary.py \
  --step-dir <STEPBIBLE_DIR_OR_TBESG_FILE> \
  --core-list <CORE_LIST_CSV> \
  --dataset dataset/dataset.tsv \
  --output dictionaries/grc-en.tsv
```

### 3. Generate LLM judgments

The ENT and composite measures, plus the direct LLM baseline, use verse-level model judgments. Activate the LLM environment and run from `llms/`:

```bash
cd llms
conda activate literal-llm
python runall.py
python runall.py --task literal
python analyze.py
cd ..
```

Outputs are written under `llms/res/results/`. The scripts can resume completed runs. Skip this step if you only need measures that do not use LLM judgments.

### 4. Run all metrics

Activate the core environment and run from the repository root:

```bash
conda activate literal-core
python example/runexperiment.py \
  --dictionary dictionaries/grc-en.tsv \
  --dataset dataset/dataset.tsv
```

The script prints per-version scores and induced rankings, along with gamma and Spearman correlations against the expert ordering.

## Compare measures with paired bootstrap

`evaluation/bootstrap.py` compares two measures by resampling the same verses for both, then recomputing their translation rankings and correlations. It defaults to 10,000 verse-level resamples, matching the paper's analysis. The first measure defaults to MONO; provide the comparison with `--measure_two`. Pass `--seed` to make the resampling reproducible.

For example, after preparing the dataset and lexicon, compare MONO with NM:

```bash
conda activate literal-core
python evaluation/bootstrap.py --measure_two NM --seed 42
```

To compare MONO with the direct LLM literalness baseline, generate the LLM outputs first, then run:

```bash
python evaluation/bootstrap.py \
  --measure_two llms/res/results/literal \
  --seed 42
```

The script reports one- and two-sided p-values and confidence intervals for differences in gamma and Spearman correlation. By default, positive differences favor the first measure (MONO). Use `--block_size chapter` for chapter-level resampling, or pass a positive integer to resample contiguous verse blocks of that size. The paper's reported analysis uses verse-level resampling.

## Citation

The paper is not yet published. We will add the paper link and BibTeX citation when publication details are available.
