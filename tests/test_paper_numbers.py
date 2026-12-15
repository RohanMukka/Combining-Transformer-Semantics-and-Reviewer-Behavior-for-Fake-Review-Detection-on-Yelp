"""Every number quoted in the paper's prose must match the committed metrics."""

from src.verify_paper_numbers import TOL, build_claims


def test_every_paper_claim_is_supported_by_the_metrics():
    claims = build_claims()
    assert claims, "no metrics files found"
    bad = []
    for desc, claimed, actual in claims:
        tol = TOL if isinstance(claimed, float) else 0
        if actual is None or abs(claimed - actual) > tol:
            bad.append((desc, claimed, actual))
    assert not bad, f"unsupported claims: {bad}"
