# Mental Health Bioactivity Classification

Predict whether chemical compounds are **active** against protein targets linked to **multiple mental health conditions** — not just dementia.

```
Molecule (SMILES)  →  6 target models  →  Activity profile across conditions
```

**Research learning project only — not medical advice.**

---

## Auto-Update (Keeps Models Accurate)

Models automatically refresh with **new ChEMBL lab data** every 7 days.

```bash
# Check when models were last updated
python update_models.py --status

# Download latest ChEMBL data + retrain now
python update_models.py --force

# Smart update (only if data is older than 7 days)
python update_models.py

# Install weekly auto-update (every Sunday 9 AM on macOS)
./setup_auto_update.sh
```

**What auto-update does:**
1. Downloads up to **10,000** fresh records per target (IC50, Ki, EC50)
2. Detects **new compounds** added since last run
3. Retrains a **500-tree Random Forest** with scaffold-aware holdout splitting and cross-validation
4. Reports ROC-AUC, PR-AUC, matched baselines, and optional external-validation metrics
5. Only deploys a new model if **CV ROC-AUC does not drop by more than 0.02** (quality guard)
6. Saves history to `data/models/training_history.json`
7. Saves status to `data/manifest.json`

---

## Conditions Covered

| Condition | Protein Target | Example Drugs | ChEMBL ID |
|-----------|---------------|-----------------|-----------|
| Alzheimer's / Dementia | Acetylcholinesterase (AChE) | Donepezil, Galantamine | CHEMBL220 |
| Depression | Serotonin transporter (SERT) | Fluoxetine, Sertraline | CHEMBL2284 |
| Schizophrenia | Dopamine D2 receptor | Haloperidol, Risperidone | CHEMBL217 |
| Anxiety | GABA-A receptor | Diazepam, Lorazepam | CHEMBL209386 |
| ADHD | Dopamine transporter (DAT) | Methylphenidate | CHEMBL238 |
| Bipolar / Depression | Monoamine oxidase A (MAO-A) | Phenelzine | CHEMBL1951 |

Each condition has its **own trained model**.

---

## Project Structure

```
dementia-bioactivity-classification/
├── update_models.py               # Auto-update with fresh ChEMBL data  ← USE THIS
├── setup_auto_update.sh           # Weekly schedule (macOS)
├── model_updater.py               # Update pipeline logic
├── model_evaluation.py            # Scaffold splits, metrics, and baselines
├── targets_config.py              # Condition → target mapping
├── mental_health_common.py        # Shared ML utilities
├── train_mental_health_models.py  # One-time manual training
├── predict_mental_health.py       # Test molecules across all conditions
├── train_ache_classifier.py       # Original single-target script (legacy)
├── tests/                         # Offline unit and integration tests
├── .github/workflows/tests.yml    # GitHub Actions CI
├── sample_data/                   # Offline training data per target
└── data/
    ├── manifest.json              # Last update + accuracy per target
    ├── targets/                   # Cached ChEMBL data
    └── models/                    # Trained models + training history
```

---

## Quick Start

```bash
cd ~/Documents/dementia-bioactivity-classification
pip install -r requirements.txt

# First time: download latest data + train all models
python update_models.py --force

# Predict across all conditions
python predict_mental_health.py

# Test a specific known drug
python predict_mental_health.py --drug fluoxetine
python predict_mental_health.py --drug haloperidol
python predict_mental_health.py --drug diazepam

# Test your own SMILES
python predict_mental_health.py "CCN(CC)CC"

# Test all reference drugs
python predict_mental_health.py --all-drugs
```

---

## How It Works

1. **One model per target** — each mental health condition maps to a protein with public bioactivity data
2. **ChEMBL download** — when online, pulls IC50, Ki, and EC50 measurements per target
3. **Offline fallback** — uses `sample_data/` if ChEMBL is unreachable
4. **Morgan fingerprints** — converts SMILES to 2048-bit structural vectors
5. **Random Forest** — binary classifier (active vs inactive) per target
6. **Unified prediction** — one SMILES tested against all 6 models at once

### Active / inactive rule

Median IC50/Ki/EC50 ≤ **1000 nM** (1 µM) → **active**

---

## Evaluation

Training defaults to **Bemis-Murcko scaffold splitting** for both the holdout split and cross-validation. Molecules with the same scaffold cannot appear on opposite sides of a split. Cross-validation uses only the training partition and pools out-of-fold predictions before calculating metrics; the holdout is kept separate for final test metrics.

Very small datasets may not support any scaffold fold with both classes in its training partition. In that case, the report explicitly records `cv_folds=0` and `cv_split_method=holdout_fallback`, and the quality guard uses holdout scores. It never silently substitutes random cross-validation.

```bash
# Default scaffold-aware evaluation
python train_mental_health_models.py --split scaffold

# Random stratified splitting for comparison
python train_mental_health_models.py --split random
```

Every run reports:

- Test and cross-validated ROC-AUC
- Test and cross-validated PR-AUC, calculated as average precision
- A majority-class baseline and a balanced logistic-regression baseline evaluated on the same holdout
- Confusion matrices and classification reports

### External validation

Provide one CSV per target in a directory. Files must be named `<target_key>_external.csv`, for example `depression_external.csv` and `alzheimers_dementia_external.csv`.

```bash
python train_mental_health_models.py \
    --split scaffold \
    --external-validation-dir data/external

# The automatic updater accepts the same options
python update_models.py --force --external-validation-dir data/external
```

A pre-labeled CSV needs these columns:

```csv
molecule_chembl_id,canonical_smiles,label
EXT0001,CCO,0
EXT0002,CC(=O)Oc1ccccc1C(=O)O,1
```

Raw ChEMBL-style exports with `standard_value`, `standard_units`, and `standard_type` are also accepted. External compounds must be disjoint from the complete development dataset by both canonical structure and ChEMBL identifier; overlapping data is rejected rather than evaluated.

## Tests and CI

```bash
python -m pip install pytest
python -m pytest -q
```

The test suite covers scaffold disjointness, cross-validation, PR-AUC, baselines, external-data overlap checks, data cleaning, and an offline end-to-end training run. GitHub Actions runs the suite on Python 3.11 for every push and pull request.

---

## Improve Accuracy

Always use the auto-updater with internet access:

```bash
python update_models.py --force
```

This pulls thousands of real ChEMBL compounds per target (not the ~40 sample molecules).

Expect **CV ROC-AUC around 0.75–0.90** with full ChEMBL data.

---

## Known Drugs You Can Test

| Drug | Condition | Command |
|------|-----------|---------|
| Fluoxetine | Depression | `--drug fluoxetine` |
| Donepezil | Dementia | `--drug donepezil` |
| Haloperidol | Schizophrenia | `--drug haloperidol` |
| Diazepam | Anxiety | `--drug diazepam` |
| Methylphenidate | ADHD | `--drug methylphenidate` |
| Phenelzine | Bipolar/Depression | `--drug phenelzine` |
| Aspirin | None (control) | `--drug aspirin` |

---

## Important Limitations

- Predicts **molecular bioactivity**, not patient diagnosis or treatment
- A molecule active on SERT does not automatically mean it is a safe antidepressant
- Small sample data produces unreliable metrics — use ChEMBL for real work
- Mental health is complex; real drugs often hit multiple targets

---

## Next Steps

1. Train on full ChEMBL data
2. Add more targets (5-HT2A, NET, BChE, BACE1)
3. Build a multi-label model (one model, many outputs)
4. Add a simple web UI or Jupyter notebook for predictions
