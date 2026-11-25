# Quantifying Literal Translation via Lexical Alignment and Monotonicity

This repository is for the paper **Quantifying Literal Translation via Lexical Alignment and Monotonicity**.

---

## Abstract

Existing computational measures of literalness remain under-evaluated, largely due to the lack of reliable benchmarks. To address this gap, we construct a dataset composed of 17 different English translations of the New Testament, together with an expert reference partial ordering derived from scholarly rankings of literalness. We establish an operational definition of literal translation, from which we derive three metrics. Evaluation on the new dataset demonstrates that the monotonicity of lexical alignments correlates strongly with human judgment, outperforming prior syntax-based measures while remaining computationally efficient.

---

## Release Status

This repository will be updated by the date of publication to include:
- **Metrics and Alignment:** Implementations of `MONO`, `CM`, `ENT`, and `DBAlign`.
- **Dataset Pipeline:** Automated parsing scripts to construct the 7,668-verse parallel corpus from the primary sources (Targum and JHUBC), along with our lexicon construction scripts. *(Note: Due to upstream licensing restrictions, raw biblical texts will not be redistributed directly.)*
- **Evaluation:** Scripts to calculate Gamma and Spearman using human reference partial ordering, and to perform bootstrap significance tests.
- **Comparison Systems:** Code to reproduce our comparison system implementations.