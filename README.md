# Expert-Committee Audit Screening

Expert-Committee Audit Screening (ECAS) is a sample acceptance layer for imbalanced tabular classification. It is designed for settings where synthetic minority samples are useful but cannot be treated as equally reliable training records.

ECAS is not tied to a specific generator, classifier, or application domain. The repository contains the reusable ECAS utilities and the ADS crash injury severity workflow used in the associated manuscript.

## Method overview

ECAS sits between synthetic sample generation and downstream model training.

1. A redundant synthetic candidate pool is generated for sparse classes.
2. An expert committee is trained only on real training samples.
3. Candidate synthetic records are evaluated through four evidence channels:
   - label support
   - boundary separation
   - committee agreement
   - local plausibility
4. Evidence values are normalized within each class.
5. Pareto non-dominated sorting and quota-constrained retention decide which candidates enter the training set.

This design keeps sample acceptance explicit. It avoids assuming that every generated record reaching the same balancing target is equally credible.

## Repository layout

```text
.
|-- configs/
|   `-- ads_crash_severity.example.json
|-- data/
|   `-- README.md
|-- docs/
|   `-- output_files.md
|-- examples/
|   `-- generic_ecas_acceptance.py
|-- scripts/
|   `-- run_ecas.py
|-- src/
|   `-- ecas/
|       |-- __init__.py
|       |-- __main__.py
|       |-- ads_workflow.py
|       |-- cli.py
|       `-- core.py
|-- tests/
|   `-- test_core.py
|-- CITATION.cff
|-- LICENSE
|-- pyproject.toml
|-- requirements.txt
`-- requirements-optional.txt
```

## Installation

Install the common dependencies:

```bash
pip install -r requirements.txt
```

For the full ADS reproduction workflow, install optional model and generator dependencies:

```bash
pip install -r requirements-optional.txt
```

TabPFN is included only when a local checkpoint is provided through `--tabpfn-checkpoint` or the `ECAS_TABPFN_CHECKPOINT` environment variable.

## Quick start

Check the environment:

```bash
python scripts/run_ecas.py doctor
```

Run the ADS crash injury severity example:

```bash
python scripts/run_ecas.py run-ads \
  --excel-path data/ads_final.xlsx \
  --output-dir outputs \
  --tabpfn-checkpoint path/to/tabpfn-v2.6-classifier.ckpt \
  --seeds 42,52,62,72,82
```

The same run can be launched from a JSON config:

```bash
python scripts/run_ecas.py run-ads --config configs/ads_crash_severity.example.json
```

If the package is installed in editable mode, the command-line entry point is:

```bash
pip install -e .
ecas doctor
ecas run-ads --config configs/ads_crash_severity.example.json
```

## Reusing ECAS in other tasks

The generic utilities live in `src/ecas/core.py`. They operate on candidate-level evidence tables and do not depend on ADS crash variables.

```python
from ecas.core import generate_evidence_configs, select_by_classwise_pareto

configs = generate_evidence_configs()
selected_ids = select_by_classwise_pareto(
    detail_df=candidate_evidence_table,
    required_by_class={1: 200, 2: 80},
    config=configs[-1],
)
```

For a new application, users need to provide:

- real training data for the expert committee
- a synthetic candidate pool
- candidate class labels
- four evidence columns or task-specific equivalents
- class-wise retention quotas

A minimal runnable example is provided in:

```bash
python examples/generic_ecas_acceptance.py
```

## ADS reproduction workflow

The included ADS workflow follows the manuscript setup:

- outer train-test split: 7:3
- inner train-validation split within the outer training set: 7:3
- random seeds: 42, 52, 62, 72, 82
- adaptive class targets for final and redundant candidate pools
- expert committee trained on real data only
- 16 evidence configurations from all-off to full ECAS
- fixed-backbone final test comparison

Manuscript-only post hoc analyses, including SHAP, PDP, neighborhood-support figures, and supplementary plotting scripts, are intentionally excluded from the default workflow.

## Outputs

Outputs are written to `outputs/run_<timestamp>/` unless another base directory is provided. See `docs/output_files.md` for the exported CSV and JSON files.

## Citation

If you use this repository, please cite the associated manuscript. A `CITATION.cff` file is included and can be updated after publication.
