# ReviewGuard

**Fake review detection on Yelp, and a measurement of how much of the
benchmark's usual accuracy is leakage rather than learning.**

[![CI](https://github.com/RohanMukka/Combining-Transformer-Semantics-and-Reviewer-Behavior-for-Fake-Review-Detection-on-Yelp/actions/workflows/ci.yml/badge.svg)](https://github.com/RohanMukka/Combining-Transformer-Semantics-and-Reviewer-Behavior-for-Fake-Review-Detection-on-Yelp/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?style=flat-square&logo=pytorch)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square)](paper/main.pdf)

ReviewGuard detects fake reviews in YelpCHI (45,954 reviews, 14.5% fake) by
combining what a review *says* with how its *reviewer and business behave*.
Building it, we found the benchmark's standard evaluation lets the model
recognise targeted businesses instead of fake reviews. So the project became
two things: a detector, and an evaluation protocol that separates real
generalisation from leakage, with every reported number checked in CI.

## Key findings

- **Business identity alone predicts the label at 0.951 AUC.** 657 of 1,224
  businesses have no fake reviews at all, so random splits reward memorising
  which restaurants were targeted.
- **Grouping folds by business drops a behavioural random forest from 0.934 to
  0.646 AUC, but about 87% of that drop is withheld information, not leakage.**
  Label-free business profiles (review length, rating spread, size) still
  predict an unseen business at 0.805 AUC.
- **The fusion result depends on the protocol.** With label-free profiles,
  behaviour alone (0.917) beats the text + behaviour fusion model (0.853) on
  5 of 5 folds.
- **The public dataset has two corrupted inputs.** Its timestamp column predicts
  the label at 0.965 AUC by itself (it was generated conditioned on the class),
  and its shipped behavioural-feature file is noise. Both are excluded.
- **Graph models re-leak through structure.** Two node-degree counts recover
  about three quarters of a GNN's advantage under a business-disjoint split.

![Business-disjoint evaluation removes most of the apparent performance](results/figures/protocol_comparison.png)

## What's in it

- **Leakage-safe feature pipeline:** 19 behavioural and 266 text features, all
  fitted inside each training fold. Tests confirm that shuffling every label
  leaves every feature unchanged.
- **Models:** a PyTorch fusion MLP with focal loss, TF-IDF + SVD text encoding
  with stylometry, a relation-aware GNN over the review graph, and 6 comparison
  models.
- **Evaluation:** grouped 5-fold CV over 2 split types × 2 feature regimes,
  per-model threshold tuning, and Wilcoxon significance tests.
- **Reproducibility:** the paper's LaTeX tables are generated from the metrics
  files, and CI fails if any number quoted in the paper drifts from them.

**Stack:** Python · PyTorch · scikit-learn · pandas · SciPy · SHAP · pytest ·
GitHub Actions · Docker · LaTeX

## Quickstart

```bash
make install   # CPU-only torch + dependencies
make test      # unit tests, including the leakage checks
make verify    # check every number in the paper against results/metrics
```

Or with Docker: `docker build -t reviewguard . && docker run --rm reviewguard`.
Full reproduction steps are [below](#reproducing).

## Paper

**The Protocol Gap Is Not a Property of Your Model: Leakage and Information in
YelpCHI Fake Review Detection.** Rohan Mukka and Rithwik Reddy Donthi Reddy,
School of Computer Science, University of Oklahoma.
[PDF](paper/main.pdf) · [arXiv source](arxiv-submission.tar.gz) ·
[poster](poster/reviewguard_poster.pdf)

---

## Findings in detail

Fake reviews in YelpCHI are concentrated by business. 657 of its 1,224
businesses contain **zero** fake reviews, and the per-business fake rate alone
is a **0.951-AUC** predictor of the label. The usual response is to group
cross-validation folds so no business spans the split, and that produces a
dramatic collapse — a behavioural random forest falls from 0.934 to 0.646
AUC-ROC.

**That reading is only half right, and the other half is the point of this
repo.** Business-level quantities are not one thing. They divide into three
kinds that the conventional protocol conflates:

| Kind | Example | Uses labels? | Transfers to an unseen business? |
|---|---|---|---|
| Label-derived | observed fake rate of the business | **yes** | leakage — never usable |
| Business identity | "this restaurant was targeted before" | no | **no** — removed by a business-disjoint split |
| Label-free profile | its reviews' length, rating spread, size | no | **yes — 0.805 AUC** |

The third kind is not a shortcut. A platform observes it for a brand-new
listing, and trained on one set of businesses it predicts on a *disjoint* set at
0.805 business-level AUC. That is not recognising known targets; it is learning
what a targeted business looks like. A featurisation strict enough to remove it
along with the leakage — which is what fitting aggregates on training rows only
does — understates the method rather than correcting it.

So this repo evaluates along **two axes**, not one:

- **Split** — `--group-by product` (business-disjoint) or `user` (reviewer-disjoint)
- **Feature regime** — `--features inductive` (aggregates from training rows only)
  or `transductive` (from the whole corpus, labels never touched)

### How much of the collapse was real?

Restoring only label-free business profiles — no labels, nothing else about the
split, models or tuning changed:

| Model | Regime gain |
|---|---|
| Behavior + RandomForest | **+0.252** |
| Behavior + LogReg | +0.216 |
| Behavior-only MLP | +0.211 |
| ReviewGuard (Fusion) | +0.124 |
| Text-only MLP | **+0.000** |
| TF-IDF + LogReg | **+0.000** |
| TF-IDF + LinearSVM | **+0.000** |

![Business-disjoint split, both feature regimes](results/figures/regime_comparison.png)

Text models move by *exactly* zero to three decimals. The regime governs only
reviewer/business aggregates and text models consume none, so a nonzero value
there would be a bug rather than a finding — `verify_paper_numbers.py` asserts
those zeros.

Decomposing the random forest's collapse: **0.289** lost to the stricter split,
**0.252** returned by restoring label-free profiles, **0.037** residual. So
roughly **87% of the apparent leakage was withheld information**, and about 13%
was business identity genuinely unavailable for an unseen business.

### The fusion result reverses

Under the label-free regime, behaviour-only reaches **0.917** against
ReviewGuard's **0.853**, winning **5 of 5 folds**. Concatenation helps when the
branches are comparably strong (inductive: 0.706 vs 0.712) and hurts when they
are not (transductive: 0.917 vs 0.712 — a strong 19-dim signal diluted across
266 weak text dimensions). There is **no regime-independent fusion benefit**
in these results.

### Graph models make the distinction unavoidable

Message passing aggregates over a node's same-business neighbours, so a
transductive GNN rebuilds a business profile whatever its feature matrix was
allowed to contain. Two measurements:

- Of a held-out review's same-business neighbours, **80.1%** sit in the training
  set under a reviewer-disjoint split and **0.0%** under a business-disjoint one.
- On a business-disjoint fold, a node's R-S-R degree alone scores **AUC 0.696** —
  while the same quantity as the feature `prod_review_count` under the inductive
  regime is a constant worth 0.500.

The degree control settles what that is worth. The GNN reaches **0.816** under
the business-disjoint split against **0.706** for the same features without a
graph. Handing a plain MLP just those two degrees recovers **0.788** — roughly
three quarters of the difference — and R-S-R degree *alone* (0.708) matches the
entire 19-feature inductive set. So the larger part of the GNN's advantage is a
count the split was meant to withhold; the remainder is the honest size of the
relational contribution.

**A business-disjoint split is therefore necessary but not sufficient for a
graph model** — the topology re-encodes what the split removed from the features.

## Data integrity audit

Two inputs shipped with the CSV distribution of YelpCHI fail an audit and are
excluded from every experiment here. Run `python -m src.build_real_dataset` to
reproduce the diagnostics (`results/metrics/data_integrity_audit.json`).

**The `date` column is label-contaminated.** A random forest given nothing but
the raw Unix timestamp scores **AUC 0.965**. The monthly fake rate swings from
49.8% (2010-01) to 2.6% (2010-03), the corpus spans only 111 days, posting
hours are uniform across all 24, and the seconds field holds exactly one
distinct value. Real posting times are diurnal; this column's time component
was generated, and generated conditioned on the class. Every temporal feature —
burstiness, inter-review gaps, account age — would inherit the leakage, so we
use no timestamps at all. This costs us the burst features prior work found
useful, and is a genuine limitation.

**`data/raw/behavioral_features.csv` is noise.** Its columns correlate at most
**0.005** with the natural reconstruction of their own definitions from the
review table (e.g. a reviewer's actual mean rating vs. its `avg_star_rating`),
and at most **0.008** with the label. `burst_ratio` is 0 for 97.5% of rows;
`category_diversity` is 1.0 for 99.4%. It is not used.

## Architecture

```
                    ┌──────────────────────────────────────────────┐
  Review text  ───► │ Text branch                                  │
                    │  TF-IDF word 1-2gram  ─┐                     │
                    │  TF-IDF char 3-5gram  ─┴─► truncated SVD 256 │
                    │  + 10 stylometric features                   │
                    └────────────────────┬─────────────────────────┘
                                         │ 266-dim
  user_id      ───► ┌──────────────────────────────────────────────┐
  product_id        │ Behavior branch (19 features)                │
  rating            │  review-level:   rating, extremity, length   │
                    │  reviewer-level: counts, rating stats,       │
                    │                  breadth, mean length        │
                    │  business-level: counts, rating stats,       │
                    │                  rating deviation            │
                    │  + seen-in-training indicators (cold start)  │
                    └────────────────────┬─────────────────────────┘
                                         │ 19-dim
                    ──────────────────────────────────────────────
                            concatenate: 266 + 19 = 285-dim
                    ──────────────────────────────────────────────
                                         ▼
                    ┌──────────────────────────────────────────────┐
                    │ Fusion MLP, focal loss (γ=2)                 │
                    │  Linear(285,256) → ReLU → Dropout(0.3)       │
                    │  Linear(256, 64) → ReLU → Dropout(0.3)       │
                    │  Linear(64, 1)                               │
                    └────────────────────┬─────────────────────────┘
                                         ▼
                               P(fake review) ∈ [0,1]
```

**No transformer branch in the reported results.** `RobertaEncoder` in
`src/text_representation.py` implements the fine-tuned roberta-base variant we
originally intended, but it was not run: the environment used for this study had
no GPU and no network route to the model hub. The reported text branch is
lexical, and should be read as a floor on what a text branch can do. Running the
transformer variant is the single most promising open item.

## Methodology notes

Three choices matter for interpreting the numbers:

1. **Fold-aware features, both ways.** `--features inductive` fits reviewer and
   business aggregates on a fold's *training* rows, with training-set priors for
   unseen keys. `--features transductive` fits them over the whole corpus with
   labels never touched. Neither uses a label; reporting both is what separates
   removing leakage from removing information.
2. **Every model's threshold is tuned.** Under 14.53% positive prevalence, a
   classifier left at 0.5 predicts the majority class nearly everywhere.
   Thresholds for all models, baselines included, are tuned on a held-out
   validation slice for Macro-F1 and applied unchanged to the test fold. The
   earlier version of this project reported a 0.003 fake-class recall for an
   untuned SVM, which reflects calibration rather than ranking ability.
3. **Tables are generated, not typed.** `src/make_tables.py` emits
   `paper/tables/*.tex` directly from `results/metrics/*.json`, so a number
   cannot appear in the paper unless it appears in a metrics file.

## Reproducing

Everything runs on CPU. `make reproduce` runs the whole sequence below; the
individual steps are:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# 1. Audit the raw data and write the trusted review table
python -m src.build_real_dataset

# 2. Both axes: split x feature regime (~15 min each, 4 CPU cores)
python -m src.run_real_experiments --folds 5 --group-by product   # primary
python -m src.run_real_experiments --folds 5 --group-by user      # comparison
python -m src.run_real_experiments --folds 5 --group-by product --features transductive
python -m src.run_real_experiments --folds 5 --group-by user    --features transductive

# 2b. Graph models and the control that isolates what their edges carry
python -m src.graph_gnn       --folds 5 --group-by product
python -m src.graph_gnn       --folds 5 --group-by user
python -m src.degree_control  --folds 5 --group-by product

# 3. Per-fold scores for the ROC / confusion-matrix / SHAP figures
python -m src.dump_fold_scores --fold 1 --group-by product

# 4. Figures and LaTeX tables
python -m src.make_figures
python -m src.make_tables

# 5. Check every number quoted in the paper against the metrics
python -m src.verify_paper_numbers
```

Building the paper:

```bash
cd paper && pdflatex main.tex && pdflatex main.tex
```

## Layout

```
src/
  build_real_dataset.py     data integrity audits; writes the trusted table
  behavior_featurizer.py    fold-aware reviewer/business features
  text_representation.py    TF-IDF+SVD encoder; RobertaEncoder (not run here)
  losses.py                 focal loss
  run_real_experiments.py   5-fold CV, both axes, Wilcoxon tests
  graph_gnn.py              relation-aware GNN + neighbourhood audit
  degree_control.py         isolates graph structure from relational learning
  dump_fold_scores.py       single-fold scores for curve figures + SHAP
  make_figures.py           all figures
  make_tables.py            all LaTeX tables, from the metrics JSON
  verify_paper_numbers.py   every number in the paper's prose vs. the metrics
tests/                      unit tests: leakage, protocol, encoders, graph, paper numbers
legacy/                     the superseded first-version pipeline, kept for the record
docs/                       project proposal and course report
results/metrics/
  real_yelpchi_results_by_product.json   primary split, inductive
  real_yelpchi_results_by_user.json      comparison split, inductive
  real_yelpchi_results_by_*_transductive.json   label-free regime
  gnn_results_by_*.json                  relation-aware GNN
  degree_control_by_*.json               degree control
  data_integrity_audit.json              audit diagnostics
  superseded/                            earlier, unsound results — see its README
paper/
  main.tex, tables/, figures/
```

## Status of the earlier version

An earlier version of this project reported AUC-ROC 0.866 / Macro-F1 0.715 with
a RoBERTa text branch. Those numbers should not be used. The run that produced
them read no review text: it loaded the 32 precomputed metadata features from
`YelpChi.mat`, split the vector in half, and labelled the halves "behavior" and
"text". Its baselines, reported as "TF-IDF + SVM" and "TF-IDF + LogReg", were
fit on the same metadata features and left at a 0.5 threshold. Those outputs are
retained under `results/metrics/superseded/` with a full explanation, and the
code that produced them under `legacy/`.

## Dataset

YelpCHI (Rayana & Akoglu, KDD 2015): 45,954 reviews, 6,677 fake (14.53%),
39,623 reviewers, 1,224 businesses. This project uses the CSV distribution
carrying review text, reviewer and business identifiers, star ratings, and
labels.

## License

MIT — see `LICENSE`.
