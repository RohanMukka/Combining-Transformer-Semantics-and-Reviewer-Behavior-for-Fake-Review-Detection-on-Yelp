import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

_WORDS = (
    "great food friendly staff amazing best place ever terrible service slow "
    "cold pasta pizza burger fries salad tasty awful loved hated wait again"
).split()


@pytest.fixture
def toy_reviews() -> pd.DataFrame:
    """A small YelpCHI-shaped table: repeat reviewers, repeat businesses."""
    rng = np.random.default_rng(0)
    n = 240
    df = pd.DataFrame({
        "review_id": [f"r{i}" for i in range(n)],
        "user_id": [f"u{i % 60}" for i in range(n)],
        "product_id": [f"p{i % 12}" for i in range(n)],
        "rating": rng.integers(1, 6, size=n).astype(float),
        "text": [
            " ".join(rng.choice(_WORDS, size=rng.integers(4, 30)))
            + ("!" * int(rng.integers(0, 3)))
            for _ in range(n)
        ],
        "label": (rng.random(n) < 0.15).astype(int),
    })
    return df
