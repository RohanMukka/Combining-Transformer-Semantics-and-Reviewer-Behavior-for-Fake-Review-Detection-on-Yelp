"""The evaluation protocol: grouped splits, threshold tuning, metrics, loss."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from src.losses import FocalLoss  # noqa: E402
from src.run_real_experiments import (  # noqa: E402
    evaluate,
    grouped_val_split,
    tune_threshold,
)


def test_grouped_folds_never_share_a_business(toy_reviews):
    y, groups = toy_reviews["label"].values, toy_reviews["product_id"].values
    for tr, te in StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0).split(
        np.zeros(len(y)), y, groups
    ):
        assert set(groups[tr]).isdisjoint(groups[te])


def test_validation_slice_is_group_disjoint_too(toy_reviews):
    y, groups = toy_reviews["label"].values, toy_reviews["product_id"].values
    fit_idx, val_idx = grouped_val_split(y, groups)
    assert len(val_idx) > 0
    assert set(groups[fit_idx]).isdisjoint(groups[val_idx])


def test_tuned_threshold_beats_default_under_imbalance():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.15).astype(int)
    # A well-ranked but badly calibrated scorer: everything sits below 0.5.
    scores = 0.1 + 0.2 * y + 0.05 * rng.random(2000)
    t = tune_threshold(y, scores)
    assert evaluate(y, scores, t)["macro_f1"] > evaluate(y, scores, 0.5)["macro_f1"]
    assert evaluate(y, scores, 0.5)["recall_fake"] == 0.0


def test_evaluate_confusion_counts_are_consistent():
    y = np.array([0, 0, 1, 1, 1, 0])
    s = np.array([0.1, 0.6, 0.7, 0.2, 0.9, 0.3])
    m = evaluate(y, s, 0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 1, 2)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert 0.0 <= m["auc_roc"] <= 1.0


def test_focal_loss_reduces_to_weighted_bce_at_gamma_zero():
    logits = torch.tensor([2.0, -1.0, 0.5, -3.0])
    y = torch.tensor([1.0, 0.0, 0.0, 1.0])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert FocalLoss(alpha=0.5, gamma=0.0)(logits, y).item() == pytest.approx(0.5 * bce.item(), rel=1e-6)


def test_focal_loss_down_weights_easy_examples():
    y = torch.tensor([1.0])
    easy, hard = torch.tensor([4.0]), torch.tensor([-1.0])
    fl, bce = FocalLoss(alpha=0.5, gamma=2.0), torch.nn.functional.binary_cross_entropy_with_logits
    assert fl(easy, y) / bce(easy, y) < fl(hard, y) / bce(hard, y)
