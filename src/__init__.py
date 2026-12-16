"""
ReviewGuard: fake review detection on YelpCHI, and an audit of how much of the
performance usually reported on that benchmark is real.

Pipeline (see README.md):
  - build_real_dataset    data integrity audits; writes the trusted review table
  - behavior_featurizer   fold-aware reviewer/business features (19-dim)
  - text_representation   TF-IDF word+char n-grams -> SVD (256) + stylometry (10)
  - run_real_experiments  grouped 5-fold CV over split x feature regime
  - graph_gnn             relation-aware GNN and neighbourhood audit
  - degree_control        separates graph structure from relational learning

The superseded first-version pipeline lives in ``legacy/``.

Authors:
    Rithwik Reddy Donthi Reddy
    Rohan Mukka
"""

__version__ = "2.0.0"
__authors__ = ["Rithwik Reddy Donthi Reddy", "Rohan Mukka"]
