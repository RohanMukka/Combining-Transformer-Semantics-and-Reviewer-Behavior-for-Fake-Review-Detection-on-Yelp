"""The featuriser is where leakage would enter, so it is tested hardest."""

import numpy as np
import pandas as pd
import pytest

from src.behavior_featurizer import (
    BEHAVIOR_FEATURES,
    PRODUCT_LEVEL,
    BehaviorFeaturizer,
    audit_product_leakage,
)


def _split(df):
    test_products = {"p0", "p1", "p2"}
    te = df[df["product_id"].isin(test_products)]
    tr = df[~df["product_id"].isin(test_products)]
    return tr, te


def test_emits_all_19_features_without_nans(toy_reviews):
    tr, te = _split(toy_reviews)
    out = BehaviorFeaturizer().fit(tr).transform(te)
    assert list(out.columns) == BEHAVIOR_FEATURES
    assert len(BEHAVIOR_FEATURES) == 19
    assert out.notna().all().all()


def test_labels_never_influence_features(toy_reviews):
    """Shuffling every label must leave every feature unchanged, in both regimes."""
    tr, te = _split(toy_reviews)
    shuffled = toy_reviews.copy()
    shuffled["label"] = np.random.default_rng(1).permutation(shuffled["label"].values)
    tr_s, te_s = _split(shuffled)

    for transductive in (False, True):
        a = BehaviorFeaturizer(transductive=transductive).fit(tr, corpus=toy_reviews).transform(te)
        b = BehaviorFeaturizer(transductive=transductive).fit(tr_s, corpus=shuffled).transform(te_s)
        pd.testing.assert_frame_equal(a, b)


def test_inductive_ignores_held_out_rows(toy_reviews):
    """In the inductive regime the held-out fold cannot shape the aggregates."""
    tr, te = _split(toy_reviews)
    # Handing the inductive featuriser the full corpus must change nothing:
    # its aggregates come from the training rows alone.
    a = BehaviorFeaturizer().fit(tr, corpus=toy_reviews).transform(te)
    fz = BehaviorFeaturizer().fit(tr)
    assert set(fz._prod.index).isdisjoint(te["product_id"])
    b = fz.transform(te)
    pd.testing.assert_frame_equal(a, b)


def test_unseen_business_collapses_to_training_prior(toy_reviews):
    tr, te = _split(toy_reviews)
    out = BehaviorFeaturizer().fit(tr).transform(te)
    assert (out["prod_seen_in_training"] == 0).all()
    # Every unseen business gets the same constant count.
    assert out["prod_review_count"].nunique() == 1


def test_transductive_describes_held_out_business_by_its_own_reviews(toy_reviews):
    tr, te = _split(toy_reviews)
    out = BehaviorFeaturizer(transductive=True).fit(tr, corpus=toy_reviews).transform(te)
    true_counts = te["product_id"].map(toy_reviews.groupby("product_id").size())
    np.testing.assert_allclose(out["prod_review_count"].values, true_counts.values)


def test_product_columns_can_be_dropped(toy_reviews):
    tr, te = _split(toy_reviews)
    out = BehaviorFeaturizer(include_product=False).fit(tr).transform(te)
    assert not set(PRODUCT_LEVEL) & set(out.columns)
    assert len(out.columns) == 13


def test_transform_before_fit_raises(toy_reviews):
    with pytest.raises(RuntimeError):
        BehaviorFeaturizer().transform(toy_reviews)


def test_audit_detects_label_concentrated_by_business():
    df = pd.DataFrame({
        "product_id": ["a"] * 10 + ["b"] * 10 + ["c"] * 10,
        "label": [0] * 10 + [1] * 10 + [0] * 9 + [1],
    })
    audit = audit_product_leakage(df)
    assert audit["n_products"] == 3
    assert audit["products_with_zero_fakes"] == 1
    assert audit["products_all_fake"] == 1
    assert audit["auc_of_product_fake_rate_as_predictor"] > 0.9
