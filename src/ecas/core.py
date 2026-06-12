"""Reusable ECAS sample acceptance utilities.

The functions in this module are domain independent. They operate on candidate
records that already have class labels and evidence scores, regardless of how
those records were generated or which downstream classifier is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable

import numpy as np
import pandas as pd


EPS = 1e-12


@dataclass(frozen=True)
class EvidenceConfig:
    """A binary ECAS evidence configuration."""

    name: str
    use_label_support: bool
    use_boundary_separation: bool
    use_committee_agreement: bool
    use_local_plausibility: bool


def generate_evidence_configs(prefix: str = "ecas") -> list[EvidenceConfig]:
    """Return the 16 all-off to full ECAS evidence configurations."""
    configs: list[EvidenceConfig] = []
    for use_label, use_boundary, use_agreement, use_plausibility in product([False, True], repeat=4):
        base = (
            f"{prefix}_"
            f"c{int(use_label)}m{int(use_boundary)}"
            f"s{int(use_agreement)}d{int(use_plausibility)}"
        )
        if use_label and use_boundary and use_agreement and use_plausibility:
            name = f"{base}_full"
        elif not any([use_label, use_boundary, use_agreement, use_plausibility]):
            name = f"{base}_all_off"
        else:
            name = base
        configs.append(
            EvidenceConfig(
                name=name,
                use_label_support=bool(use_label),
                use_boundary_separation=bool(use_boundary),
                use_committee_agreement=bool(use_agreement),
                use_local_plausibility=bool(use_plausibility),
            )
        )
    return configs


def percentile_rank(values: Iterable[float]) -> np.ndarray:
    """Convert evidence values to within-class percentile ranks."""
    x = np.asarray(list(values), dtype=float)
    if x.size == 0:
        return x
    if np.allclose(x, x[0]):
        return np.full_like(x, 0.5, dtype=float)
    ranks = pd.Series(x).rank(method="average", pct=True).values
    return (ranks - 1.0 / len(x)) / max(1.0 - 1.0 / len(x), EPS)


def pareto_front_indices(matrix: np.ndarray) -> np.ndarray:
    """Return nondominated row indices for a matrix where larger is better."""
    mat = np.asarray(matrix, dtype=float)
    n_rows = mat.shape[0]
    if n_rows == 0:
        return np.array([], dtype=int)

    dominated = np.zeros(n_rows, dtype=bool)
    for i in range(n_rows):
        if dominated[i]:
            continue
        for j in range(n_rows):
            if i == j:
                continue
            weakly_better = np.all(mat[j] >= mat[i] - EPS)
            strictly_better = np.any(mat[j] > mat[i] + EPS)
            if weakly_better and strictly_better:
                dominated[i] = True
                break
    return np.where(~dominated)[0]


def rank_by_pareto_then_mean(rank_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort candidates by Pareto layer, then by mean normalized evidence."""
    rank_mat = np.asarray(rank_matrix, dtype=float)
    remaining = np.arange(rank_mat.shape[0], dtype=int)
    ordered: list[int] = []
    layer_id = np.zeros(rank_mat.shape[0], dtype=int)
    current_layer = 1

    while len(remaining) > 0:
        front_local = pareto_front_indices(rank_mat[remaining])
        front_global = remaining[front_local]
        mean_rank = rank_mat[front_global].mean(axis=1)
        front_global = front_global[np.argsort(-mean_rank)]
        ordered.extend(front_global.tolist())
        layer_id[front_global] = current_layer
        remaining = np.setdiff1d(remaining, front_global, assume_unique=False)
        current_layer += 1

    return np.asarray(ordered, dtype=int), layer_id


def select_by_classwise_pareto(
    detail_df: pd.DataFrame,
    required_by_class: dict[int, int],
    config: EvidenceConfig,
    seed: int = 42,
    class_col: str = "cls",
    candidate_id_col: str = "pool_idx",
    rank_cols: tuple[str, str, str, str] = (
        "rank_label_support",
        "rank_boundary_separation",
        "rank_committee_agreement",
        "rank_local_plausibility",
    ),
) -> np.ndarray:
    """Select candidate IDs by class-wise ECAS sample acceptance.

    Parameters
    ----------
    detail_df:
        Candidate-level table containing a class column, candidate ID column,
        and normalized evidence rank columns.
    required_by_class:
        Number of accepted candidates requested for each class.
    config:
        Evidence channels enabled for this ECAS configuration.
    seed:
        Random seed used only for the all-off reference setting.
    """
    if detail_df is None or detail_df.empty:
        return np.array([], dtype=int)

    selected_ids: list[np.ndarray] = []
    rng = np.random.RandomState(seed)
    use_flags = [
        config.use_label_support,
        config.use_boundary_separation,
        config.use_committee_agreement,
        config.use_local_plausibility,
    ]

    for cls, need in required_by_class.items():
        cls = int(cls)
        need = int(need)
        if need <= 0:
            continue
        sub = detail_df.loc[detail_df[class_col].astype(int) == cls].copy().reset_index(drop=True)
        if sub.empty:
            continue

        if not any(use_flags):
            take = min(need, len(sub))
            rows = rng.choice(np.arange(len(sub)), size=take, replace=False)
            selected_ids.append(sub.iloc[rows][candidate_id_col].values.astype(int))
            continue

        active_rank_cols = [col for col, use in zip(rank_cols, use_flags) if use]
        rank_matrix = sub[active_rank_cols].values.astype(float)
        ordered_rows, _ = rank_by_pareto_then_mean(rank_matrix)
        rows = ordered_rows[: min(need, len(ordered_rows))]
        selected_ids.append(sub.iloc[rows][candidate_id_col].values.astype(int))

    if not selected_ids:
        return np.array([], dtype=int)
    return np.concatenate(selected_ids).astype(int)
