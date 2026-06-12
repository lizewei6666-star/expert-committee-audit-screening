"""Minimal ECAS sample acceptance example.

This example is intentionally synthetic. It shows the shape of the candidate
evidence table expected by the reusable ECAS utilities.
"""

from pathlib import Path
import sys

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ecas.core import generate_evidence_configs, select_by_classwise_pareto


candidate_evidence = pd.DataFrame(
    {
        "pool_idx": [100, 101, 102, 103, 104],
        "cls": [1, 1, 1, 2, 2],
        "rank_label_support": [0.10, 0.95, 0.45, 0.60, 0.90],
        "rank_boundary_separation": [0.20, 0.88, 0.55, 0.75, 0.40],
        "rank_committee_agreement": [0.30, 0.80, 0.50, 0.50, 0.95],
        "rank_local_plausibility": [0.40, 0.70, 0.65, 0.85, 0.30],
    }
)


def main():
    config = [cfg for cfg in generate_evidence_configs() if cfg.name == "ecas_c1m1s1d1_full"][0]
    selected_ids = select_by_classwise_pareto(
        detail_df=candidate_evidence,
        required_by_class={1: 2, 2: 1},
        config=config,
    )
    print(selected_ids.tolist())


if __name__ == "__main__":
    main()
