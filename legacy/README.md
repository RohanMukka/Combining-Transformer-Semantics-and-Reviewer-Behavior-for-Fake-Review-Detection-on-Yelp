# Legacy pipeline (superseded)

This folder holds the first version of ReviewGuard. It is kept for the record,
not for use: **its results are unsound and must not be cited.**

What went wrong, in short (full account in
[`results/metrics/superseded/README.md`](../results/metrics/superseded/README.md)):

1. `run_experiments.py` read the 32 precomputed metadata features from
   `YelpChi.mat`, split that vector in half and called the halves "behavior"
   and "text". No review text was read.
2. The baselines were fit on the same metadata and left at a 0.5 threshold,
   which made them look far worse than they are.

Everything here was replaced by the pipeline in [`src/`](../src/), which reads the
real review text, builds features inside each fold, tunes every model's
threshold, and generates the paper's tables from the metrics files.

The modules use package-relative imports and the original config path, so they
run, if at all, as `python -m legacy.<module> --config legacy/configs/default_config.yaml`.
They are not covered by the test suite or CI. Their extra dependencies
(transformers, tokenizers, tensorboard, ...) are listed in
[`requirements.txt`](requirements.txt).
