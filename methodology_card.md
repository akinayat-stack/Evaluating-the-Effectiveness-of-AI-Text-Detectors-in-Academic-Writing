# Methodology Passport Card — Task 2

## 1. Project information
- **Title:** Evaluating the Effectiveness of AI-Text Detectors in Academic Writing: Performance on Hybrid Human–AI Texts
- **Authors:** Abulgazinova Aruzhan, Kinayatova Aruzhan
- **GitHub repository:** https://github.com/akinayat-stack/Evaluating-the-Effectiveness-of-AI-Text-Detectors-in-Academic-Writing

## 2. Research type
**Quantitative (experimental).** All outputs are numeric (F1, AUROC, FNR), conditions are varied and controlled on a corpus built from real text (human and LLM-generated arXiv abstracts, with hybrids constructed from them), and conclusions come from statistical tests. A qualitative component is unnecessary: the question concerns measurable detection accuracy, not perception or usage.

## 3. Hypotheses (refined after Task 1)
Refinements relative to Task 1: (a) hybrid text is operationalised as the **positive class ("contains AI")**, pure-human is the negative class; (b) every F1 "on hybrid texts" is computed on the subset **hybrid + pure-human**, because F1 needs negatives; (c) for H2a, Task 1's "F1 vs AI proportion" is replaced by a per-document logistic model of correct detection (F1 is not defined for a single document); (d) the novelty claim is narrowed: closest prior work is CHEAT (Yu et al.), which covers Polish/Fusion texts for supervised detectors, whereas this study compares three detector paradigms on hybrids with *controlled* AI proportion and segment length. Significance level α = 0.05, Holm correction across the five tests.

| ID | RQ | H0 | H1 |
|---|---|---|---|
| H1 | RQ1 | Mean F1 does not differ between detector types (watermark / zero-shot / classifier) on hybrid texts | At least one detector type has a different mean F1 on hybrid texts |
| H1b | RQ1 | F1(classifier) ≤ F1(zero-shot) on hybrid texts | F1(classifier) > F1(zero-shot) on hybrid texts |
| H2a | RQ2 | The coefficient of AI-content proportion in a logistic model of correct detection is 0 | The coefficient is > 0 (detection improves as AI proportion grows) |
| H2b | RQ2 | F1(ensemble) ≤ F1(best single detector) | F1(ensemble) > F1(best single detector) |
| H3 | RQ3 | FNR does not depend on AI-segment length | FNR for short segments (two shortest cells, ≤ 40 words) > FNR for long segments (two longest cells, ≥ 80 words) |

Planned tests: two-way ANOVA (or Friedman/Kruskal–Wallis if assumptions fail) for H1; paired bootstrap on F1 difference for H1b and H2b (`src/stats.py`); logistic regression for H2a; χ² / Cochran–Armitage trend test for H3.

## 4. Variable matrix
| Group | Variables |
|---|---|
| **Independent** | Detector type/configuration (random baseline, stylometric heuristic, zero-shot, classifier, ensemble); text category (pure-human / pure-AI / hybrid); AI-content proportion (0, 25, 50, 75, 100 %); AI-segment length (20, 40, 60, 80, 100 words; originally planned 25–400 tokens, shortened because real abstracts are only ≈ 120 words) |
| **Dependent** | F1 at a fixed threshold; AUROC; FNR; FPR on pure-human; processing time (s/doc); peak RAM (MB) |
| **Controlled** | Document length (≈ 125 words, real abstracts); source texts (real arXiv abstracts from one Kaggle dataset, paired human/LLM versions per title; the generating LLM and its settings are fixed by the dataset and not controlled by us); random seed (42); decision threshold (tuned once on validation split, then frozen); hardware (CPU-only, ≤ 8 GB RAM); OS and library versions (exact pins in `requirements.txt`, base image `python:3.11.9-slim`); fixed input dataset and splits; editing style of hybrid construction |

**Detector → type mapping (independent variable "detector type")**

| Detector | Type | Status |
|---|---|---|
| `random_baseline` | sanity baseline | Week 6, implemented |
| `stylometric_heuristic`, `lexical_formality` | transparent smoke-test heuristics | Week 6, implemented |
| `tfidf_logreg` (TF-IDF + logistic regression, fitted on a separate `train` split) | classifier | Week 9, implemented |
| `ensemble_mean` (mean of non-baseline members: both heuristics and `tfidf_logreg`) | ensemble | implemented (Week 6, extended in Week 9) |
| `roberta_openai` | pre-trained classifier | optional, implemented, not run for the reported results (`requirements-hf.txt`) |
| Binoculars, DetectGPT | zero-shot | not implemented (H1b untested) |
| Kirchenbauer-style green-list detector | watermark | not implemented (H1 untested) |
| Ghostbuster-like feature classifier | classifier | not implemented |

Note: watermark detectors only work on text generated with the watermark, so a corpus part for them would have to be generated in-house with an open model (a controlled condition); this is future work.

## 5. Metrics and baseline
- **Primary metric:** F1 of the binary decision "contains AI" at a fixed threshold. It decides H1, H1b, H2b. AUROC and FNR are secondary (FNR is the target of H3).
- **Guardrail metrics:** FPR on pure-human texts ≤ 5 % (a false accusation is worse than a miss); no exceptions or NaN scores; ≤ 10 s per document on CPU; peak RAM ≤ 8 GB. All are checked automatically in `src/benchmark.py` and reported as `guard_*` columns.
- **Baseline:** (1) random-score baseline (sanity: detectors must beat chance; checked in `tests/`); (2) best single detector on the validation split as the reference for the ensemble (H2b); (3) a published detector (`roberta_openai`, Binoculars) as an external reference so the comparison is not only against toy heuristics. Fairness: identical data, splits, seed and threshold for all methods.

## 6. Status at end of Week 6
Working, tested pipeline (5 unit tests, CI with `docker build`): config → data → 4 detectors (random, stylometric heuristic, lexical formality, ensemble of the two heuristics) → metrics/guardrails → CSV/JSON/log. Real detectors (Binoculars, DetectGPT, Ghostbuster-like, RoBERTa) and the full corpus are Week 7 work. The stylometric heuristic is a transparent smoke-test baseline, not a claim of detector quality; its sample results are not scientific findings.

## 7. Update (Week 9): switch to real data
- **Corpus.** The synthetic corpus used in Weeks 6–8 was replaced by real text: 2 100 human-written and 1 953 LLM-generated arXiv abstracts from a public Kaggle dataset (`data/external/kaggle_abstracts.csv`). Human and AI abstracts are paired by title. The dataset contains only pure-human and pure-AI texts, so **hybrids are constructed** (`src/make_real_corpus.py`, seed 42) by mixing the two versions of one title at sentence level: 25/50/75 % AI proportion (300 documents) and one contiguous AI block of 20–100 words (500 documents). Every title is used in exactly one document; splits are `train` (500 pure documents, only to fit the classifier), `val` (30 %) and `test` (70 %, N = 1 295).
- **Why.** The synthetic corpus was built from templates in which AI-like sentences deliberately carried the stock phrases that the heuristics look for, so the earlier high F1 (≈ 0.92) described the pipeline, not detection quality.
- **Detectors.** Added `tfidf_logreg` (classifier-based family, partial coverage of RQ1). On real text the two transparent heuristics are close to chance (AUROC 0.58–0.65).
- **Hypothesis changes.** H3 groups were redefined from (≤ 50 vs ≥ 200 tokens) to (≤ 40 vs ≥ 80 words); the logic is unchanged. H2a became estimable for the ensemble (no ceiling effect). H1 and H1b remain untested.
- **Threats to validity.** Hybrids are assembled rather than human-edited; the AI text comes from a single LLM family and style; `tfidf_logreg` may not transfer to other genres or LLMs; abstracts are short.
