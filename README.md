# Quantifying Literal Translation via Lexical Alignment and Monotonicity

Code and evaluation benchmarks for the paper **Quantifying Literal Translation via Lexical Alignment and Monotonicity**.

---

## Abstract

Existing computational measures of literalness remain under-evaluated, largely due to the lack of reliable benchmarks. To address this gap, we construct a dataset composed of 17 different English translations of the New Testament, together with an expert reference partial ordering derived from scholarly rankings of literalness. We establish an operational definition of literal translation, from which we derive three metrics. Evaluation on the new dataset demonstrates that the monotonicity of lexical alignments correlates strongly with human judgment, outperforming prior syntax-based measures while remaining computationally efficient.

---

## Release Status

The metric implementations and ranking evaluation are included. Bootstrap significance testing is still being added. Raw biblical texts from Targum and JHUBC are not redistributed because of upstream licensing restrictions; readers must obtain those corpora from their providers.

## Quick Start

The project uses separate environments because the BabelNet Python package used for dictionary construction requires Python 3.8, while the LLM workflow uses Transformers 5 and requires Python 3.10 or newer. Build the dictionary and run the metrics in `literal-core`; generate LLM judgments in `literal-llm`. The core experiment reads the LLM result files when those metrics are enabled.

From the repository root, create and install the Python 3.8 core environment:

```bash
conda create -n literal-core python=3.8 pip -y
conda activate literal-core
python -m pip install -r requirements.txt
```

Install the NLP resources used by the metrics:

```bash
python -m spacy download en_core_web_lg
python -m spacy download el_core_news_lg
python -m spacy download fr_core_news_lg
python -c "import stanza; stanza.download('en'); stanza.download('grc')"
python -m nltk.downloader wordnet omw-1.4
```

Dictionary construction also requires BabelNet online access. Configure `babelnet_conf.yml` in the repository root (or set `BABELNET_CONF`) with your BabelNet API key, following the [BabelNet API instructions](https://pypi.org/project/babelnet/). Keep the key private and do not commit this config file.

For LLM inference, create the separate Python 3.10 environment:

```bash
conda create -n literal-llm python=3.10 pip -y
conda activate literal-llm
python -m pip install -r requirements-llm.txt
```

The LLM scripts need a local Qwen checkpoint. Set `LITERALEVAL_MODEL` to its directory. For example, in PowerShell:

```powershell
$env:LITERALEVAL_MODEL = "C:\path\to\Qwen3.5-9B"
```

The full LLM workflow is compute-intensive and needs enough memory for the chosen checkpoint. PyTorch may need a platform-specific CPU or CUDA install; use the [PyTorch install selector](https://pytorch.org/get-started/locally/).

To try the bundled French example without preparing the biblical corpora or Greek dictionary:

```bash
conda activate literal-core
python example/exampleassessments.py
```

For the paper experiments, first obtain Targum and JHUBC from their respective providers, then follow the data, dictionary, and experiment steps below.

## Repository Structure

```text
.
├── dataset/
│   ├── constructdataset.py          # Parse Targum and JHUBC sources into dataset.tsv
│   └── dataset.tsv                  # Constructed 7,668-verse parallel corpus (generated locally)
├── dictionaries/
│   ├── constructdictionary.py       # Build grc-en.tsv from STEPBible, Dickinson Core List, and BabelNet
│   └── grc-en.tsv                   # Generated Greek–English lexicon
├── evaluation/
│   └── eval_rankings.py             # Gamma and Spearman rank correlation evaluation
├── example/
│   ├── goldmatrixtransitive.tsv     # Expert reference pairwise partial ordering
│   ├── exampleassessments.py        # Example usages of each literalness measure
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

### 2. Dictionary Generation
The Greek–English lexicon combines three lexical resources:

- [Dickinson College Commentaries Greek Core List](https://dcc.dickinson.edu/greek-core-list) (downloaded as CSV)
- [STEPBible-Data](https://github.com/STEPBible/STEPBible-Data) (cloned repository containing `Lexicons/TBESG - Translators Brief lexicon of Extended Strongs for Greek - STEPBible.org CC BY.txt`; the script also accepts this file path directly)
- [BabelNet](https://babelnet.org/) (installed and configured in your Python environment)

Once `dataset/dataset.tsv` has been generated and the prerequisites above are in place, build `dictionaries/grc-en.tsv` from the repository root:

```bash
python dictionaries/constructdictionary.py \
  --step-dir <STEPBIBLE_DIR> \
  --core-list <CORE_LIST_CSV> \
  --dataset dataset/dataset.tsv \
  --output dictionaries/grc-en.tsv
```

---

## Replicating Experiments

Once `dataset/dataset.tsv` and `dictionaries/grc-en.tsv` are in place, generate LLM judgments in the Python 3.10 environment if you need `ENT` or the direct LLM baseline. Then switch back to the Python 3.8 environment for the main metric experiment.

### Step 1: Generate LLM Outputs (`ENT` & LLM Baseline)
The `ENT` and composite metrics, as well as the direct LLM baseline, depend on verse-level LLM judgments. Generate those first from inside `llms/`:

```bash
cd llms
conda activate literal-llm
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
conda activate literal-core
python example/runexperiment.py --dictionary dictionaries/grc-en.tsv --dataset dataset/dataset.tsv
```

This computes scores across all 17 translations and prints a tab-separated summary table with per-version scores, induced rankings, Goodman–Kruskal's $\gamma$, and Spearman's $\rho$ for all baselines, comparison systems, and proposed metrics.

---

## Citation

The paper is not yet published. Complete citation details will be added when publication information is available.
