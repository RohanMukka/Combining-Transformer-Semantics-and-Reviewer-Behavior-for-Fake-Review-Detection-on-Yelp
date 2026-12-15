import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from src.graph_gnn import build_relations  # noqa: E402


def test_relations_link_same_user_and_same_business_rating():
    df = pd.DataFrame({
        "user_id":    ["a", "a", "b", "c"],
        "product_id": ["x", "y", "x", "x"],
        "rating":     [5.0, 4.0, 5.0, 1.0],
    })
    rel = build_relations(df)
    rur, rsr = rel["R-U-R"].toarray(), rel["R-S-R"].toarray()

    # R-U-R: reviews 0 and 1 share user "a"; nobody else shares a user.
    assert rur[0, 1] > 0 and rur[1, 0] > 0
    assert rur[2].sum() == 0 and rur[3].sum() == 0

    # R-S-R: same business AND same star rating -> 0 and 2 only.
    assert rsr[0, 2] > 0 and rsr[2, 0] > 0
    assert rsr[0, 3] == 0 and rsr[1].sum() == 0


def test_relations_have_no_self_loops_and_are_row_normalised():
    df = pd.DataFrame({
        "user_id": ["a"] * 4 + ["b"] * 2,
        "product_id": ["x"] * 6,
        "rating": [5.0] * 6,
    })
    for A in build_relations(df).values():
        dense = A.toarray()
        assert np.all(np.diag(dense) == 0)
        sums = dense.sum(axis=1)
        np.testing.assert_allclose(sums[sums > 0], 1.0, rtol=1e-6)
