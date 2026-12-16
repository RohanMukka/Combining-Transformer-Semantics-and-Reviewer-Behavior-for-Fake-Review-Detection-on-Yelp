import numpy as np
import pandas as pd
import pytest

from src.text_representation import (
    STYLOMETRIC_FEATURES,
    TfidfSvdEncoder,
    stylometric_features,
)


def test_stylometric_features_on_known_text():
    s = pd.Series(["I LOVE it!", "we went there twice"])
    f = stylometric_features(s)
    assert list(f.columns) == STYLOMETRIC_FEATURES
    assert f.loc[0, "sty_exclaim_ratio"] == pytest.approx(1 / 10)
    assert f.loc[0, "sty_caps_ratio"] == pytest.approx(5 / 10)
    assert f.loc[0, "sty_first_person_ratio"] == pytest.approx(1 / 3)
    assert f.loc[1, "sty_first_person_ratio"] == pytest.approx(1 / 4)
    assert f.loc[1, "sty_type_token_ratio"] == pytest.approx(1.0)


def test_empty_text_does_not_divide_by_zero():
    f = stylometric_features(pd.Series(["", "!!!"]))
    assert np.isfinite(f.values).all()


def test_encoder_shapes_and_feature_names(toy_reviews):
    enc = TfidfSvdEncoder(n_components=8, min_df=1)
    X = enc.fit_transform(toy_reviews["text"])
    assert X.shape == (len(toy_reviews), enc.output_dim) == (len(toy_reviews), 18)
    assert len(enc.feature_names()) == enc.output_dim
    assert np.isfinite(X).all()


def test_vocabulary_is_fit_on_training_text_only(toy_reviews):
    train = toy_reviews["text"].iloc[:200]
    test = pd.Series(["zzzunseenword " * 5])
    enc = TfidfSvdEncoder(n_components=4, min_df=1, include_stylometric=False)
    enc.fit_transform(train)
    assert "zzzunseenword" not in enc.word_vec.vocabulary_
    # A held-out review made only of unseen words maps to the zero vector
    # before scaling, i.e. to the negated training mean after it.
    out = enc.transform(test)
    np.testing.assert_allclose(out[0], -enc.scaler.mean_ / enc.scaler.scale_, atol=1e-6)
