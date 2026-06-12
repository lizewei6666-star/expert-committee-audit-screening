import numpy as np
import pandas as pd

from ecas.core import (
    generate_evidence_configs,
    pareto_front_indices,
    select_by_classwise_pareto,
)


def test_generate_evidence_configs_has_16_configurations():
    configs = generate_evidence_configs()
    assert len(configs) == 16
    assert any(c.name == "ecas_c0m0s0d0_all_off" for c in configs)
    assert any(c.name == "ecas_c1m1s1d1_full" for c in configs)


def test_pareto_front_indices_keeps_nondominated_rows():
    mat = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
            [0.1, 0.1],
        ]
    )
    front = set(pareto_front_indices(mat).tolist())
    assert front == {0, 1, 2}


def test_classwise_pareto_selection_returns_requested_candidate_ids():
    cfg = [c for c in generate_evidence_configs() if c.name == "ecas_c1m1s0d0"][0]
    detail = pd.DataFrame(
        {
            "pool_idx": [10, 11, 12],
            "cls": [1, 1, 1],
            "rank_label_support": [0.1, 0.9, 0.5],
            "rank_boundary_separation": [0.2, 0.8, 0.6],
            "rank_committee_agreement": [0.0, 0.0, 0.0],
            "rank_local_plausibility": [0.0, 0.0, 0.0],
        }
    )
    selected = select_by_classwise_pareto(detail, {1: 1}, cfg)
    assert selected.tolist() == [11]
