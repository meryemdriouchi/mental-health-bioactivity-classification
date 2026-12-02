"""Shared utilities for mental health bioactivity classification."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier

from model_evaluation import (
    classification_metrics,
    cross_validation_splits,
    evaluate_baselines,
    train_test_split_indices,
)
from targets_config import (
    ACTIVITY_TYPES,
    HISTORY_PATH,
    MANIFEST_PATH,
    MAX_CHEMBL_RECORDS,
    MentalHealthTarget,
)

ACTIVE_THRESHOLD_NM = 1000.0
FINGERPRINT_RADIUS = 2
FINGERPRINT_BITS = 2048
RANDOM_SEED = 42
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data/activity.json"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def fetch_chembl_activities(
    target_id: str,
    standard_types: tuple[str, ...] = ACTIVITY_TYPES,
    max_records: int = MAX_CHEMBL_RECORDS,
) -> pd.DataFrame:
    """Download bioactivity records from ChEMBL for one or more assay types."""
    all_rows: list[dict] = []
    session = requests.Session()
    session.trust_env = False

    for standard_type in standard_types:
        print(f"  Fetching {standard_type} for {target_id}...")
        params = {"target_chembl_id": target_id, "standard_type": standard_type, "limit": 1000}
        rows: list[dict] = []
        url: str | None = CHEMBL_API

        while url and len(rows) < max_records:
            response = session.get(url, params=params if url == CHEMBL_API else None, timeout=90)
            response.raise_for_status()
            payload = response.json()

            for activity in payload.get("activities", []):
                rows.append(
                    {
                        "molecule_chembl_id": activity.get("molecule_chembl_id"),
                        "canonical_smiles": activity.get("canonical_smiles"),
                        "standard_value": activity.get("standard_value"),
                        "standard_units": activity.get("standard_units"),
                        "standard_type": activity.get("standard_type"),
                    }
                )

            url = payload.get("page_meta", {}).get("next")
            params = None

        print(f"    {standard_type} records: {len(rows)}")
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    print(f"    Total raw records: {len(df)}")
    return df


def load_activity_data(
    target: MentalHealthTarget,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Load cached ChEMBL data, refresh from API, or fall back to sample data."""
    if not force_refresh and target.cache_path.exists():
        print(f"  Loading cached data from {target.cache_path}")
        return pd.read_csv(target.cache_path), "cached"

    try:
        df = fetch_chembl_activities(target.chembl_id)
        if df.empty:
            raise ValueError("ChEMBL returned no records")
        return df, "chembl"
    except (requests.RequestException, ValueError) as exc:
        if target.cache_path.exists():
            print(f"    ChEMBL failed ({exc}); using existing cache")
            return pd.read_csv(target.cache_path), "cached"
        print(f"    ChEMBL failed ({exc}); using sample data")
        return pd.read_csv(target.sample_path), "sample"


def clean_activity_data(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Filter, deduplicate, and label compounds."""
    if source in {"cached", "sample"} and "label" in df.columns:
        df = df.copy()
        df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
        return df

    df = df.dropna(subset=["canonical_smiles", "standard_value"]).copy()
    df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df.dropna(subset=["standard_value"])
    df = df[df["standard_units"].str.upper() == "NM"]

    # Prefer IC50 > Ki > EC50 when the same compound appears in multiple assays
    type_rank = {"IC50": 0, "Ki": 1, "EC50": 2}
    if "standard_type" in df.columns:
        df["type_rank"] = df["standard_type"].map(type_rank).fillna(9)
        df = df.sort_values("type_rank")

    df = (
        df.groupby(["molecule_chembl_id", "canonical_smiles"], as_index=False)
        .agg(
            median_ic50_nm=("standard_value", "median"),
            n_assays=("standard_value", "count"),
            assay_types=("standard_type", lambda s: ",".join(sorted(set(s.dropna())))),
        )
    )
    df["label"] = (df["median_ic50_nm"] <= ACTIVE_THRESHOLD_NM).astype(int)
    df["label_name"] = df["label"].map({1: "active", 0: "inactive"})
    df["fetched_at"] = utc_now_iso()
    return df


def count_new_compounds(old_df: pd.DataFrame | None, new_df: pd.DataFrame) -> int:
    if old_df is None or old_df.empty:
        return len(new_df)
    old_ids = set(old_df["molecule_chembl_id"].astype(str))
    new_ids = set(new_df["molecule_chembl_id"].astype(str))
    return len(new_ids - old_ids)


def cache_is_stale(target: MentalHealthTarget, max_age_days: int) -> bool:
    if not target.cache_path.exists():
        return True
    mtime = datetime.fromtimestamp(target.cache_path.stat().st_mtime, tz=timezone.utc)
    age_days = (datetime.now(timezone.utc) - mtime).days
    return age_days >= max_age_days


def smiles_to_fingerprint(
    smiles: str,
    radius: int = FINGERPRINT_RADIUS,
    n_bits: int = FINGERPRINT_BITS,
) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(fp)


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    fps, labels, valid_rows = [], [], []

    for _, row in df.iterrows():
        fp = smiles_to_fingerprint(row["canonical_smiles"])
        if fp is not None:
            fps.append(fp)
            labels.append(row["label"])
            valid_rows.append(row)

    if not fps:
        raise ValueError("No valid molecules found.")

    return np.vstack(fps), np.array(labels), pd.DataFrame(valid_rows).reset_index(drop=True)


def make_random_forest(n_estimators: int = 500) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    smiles: Sequence[str] | None = None,
    split_method: str = "random",
    n_estimators: int = 500,
) -> tuple[RandomForestClassifier, dict]:
    """Train on a holdout split and cross-validate only within the training partition."""
    labels = np.asarray(y, dtype=int)
    if len(np.unique(labels)) < 2:
        raise ValueError("Need both active and inactive compounds to train.")
    if smiles is None:
        if split_method != "random":
            raise ValueError("SMILES are required for scaffold splitting.")
        smiles = [""] * len(labels)
    if len(smiles) != len(labels) or len(X) != len(labels):
        raise ValueError("X, y, and smiles must contain the same number of compounds.")

    train_indices, test_indices = train_test_split_indices(
        smiles, labels, split_method=split_method, seed=RANDOM_SEED
    )
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = labels[train_indices], labels[test_indices]
    train_smiles = [smiles[index] for index in train_indices]

    model = make_random_forest(n_estimators)
    model.fit(X_train, y_train)
    metrics = classification_metrics(y_test, model.predict_proba(X_test)[:, 1])
    metrics["baselines"] = evaluate_baselines(
        X_train, y_train, X_test, y_test, seed=RANDOM_SEED
    )

    folds = cross_validation_splits(
        train_smiles, y_train, split_method=split_method, seed=RANDOM_SEED
    )
    cv_y_true = []
    cv_probabilities = []
    for fold_train, fold_validation in folds:
        fold_model = make_random_forest(n_estimators)
        fold_model.fit(X_train[fold_train], y_train[fold_train])
        probabilities = fold_model.predict_proba(X_train[fold_validation])[:, 1]
        cv_y_true.extend(y_train[fold_validation])
        cv_probabilities.extend(probabilities)

    cv_metrics = (
        classification_metrics(cv_y_true, cv_probabilities) if cv_y_true else metrics
    )
    metrics.update(
        {
            "cv_roc_auc": cv_metrics["roc_auc"],
            "cv_pr_auc": cv_metrics["pr_auc"],
            "cv_folds": len(folds),
            "cv_split_method": split_method if folds else "holdout_fallback",
            "split_method": split_method,
            "train_size": len(y_train),
            "test_size": len(y_test),
            "n_compounds": len(labels),
            "n_active": int(labels.sum()),
            "n_inactive": int((labels == 0).sum()),
        }
    )
    return model, metrics


def evaluate_external_validation(
    model: RandomForestClassifier,
    external_path: str | Path,
    development_df: pd.DataFrame,
) -> dict:
    """Evaluate a model on labeled, compound-disjoint external data."""
    path = Path(external_path)
    raw_df = pd.read_csv(path)
    source = "cached" if "label" in raw_df.columns else "external"
    clean_df = clean_activity_data(raw_df, source)
    X_external, y_external, external_df = build_feature_matrix(clean_df)

    def canonical_smiles(df: pd.DataFrame) -> set[str]:
        return {
            Chem.MolToSmiles(Chem.MolFromSmiles(value))
            for value in df["canonical_smiles"]
        }

    overlap = canonical_smiles(development_df) & canonical_smiles(external_df)
    if "molecule_chembl_id" in development_df and "molecule_chembl_id" in external_df:
        development_ids = set(development_df["molecule_chembl_id"].dropna().astype(str))
        external_ids = set(external_df["molecule_chembl_id"].dropna().astype(str))
        overlap |= development_ids & external_ids
    if overlap:
        raise ValueError(
            f"External validation contains {len(overlap)} compounds from the development dataset."
        )

    metrics = classification_metrics(
        y_external, model.predict_proba(X_external)[:, 1]
    )
    metrics["source_file"] = path.name
    return metrics


def predict_single(model: RandomForestClassifier, smiles: str) -> dict:
    fp = smiles_to_fingerprint(smiles)
    if fp is None:
        return {"error": "Invalid SMILES"}
    prob = model.predict_proba(fp.reshape(1, -1))[0, 1]
    return {
        "probability_active": round(float(prob), 4),
        "prediction": "active" if prob >= 0.5 else "inactive",
    }


def load_previous_auc(target: MentalHealthTarget) -> float | None:
    if not target.model_path.exists():
        return None
    history = load_training_history()
    entries = [e for e in history if e.get("target_key") == target.key]
    if entries:
        return float(entries[-1].get("cv_roc_auc", entries[-1].get("roc_auc", 0)))
    return None


def should_deploy_model(previous_auc: float | None, new_metrics: dict, tolerance: float = 0.02) -> bool:
    """Keep new model unless cross-validated AUC drops meaningfully."""
    new_auc = new_metrics["cv_roc_auc"]
    if previous_auc is None:
        return True
    return new_auc >= (previous_auc - tolerance)


def save_model_bundle(
    target: MentalHealthTarget,
    model: RandomForestClassifier,
    metrics: dict,
    data_source: str,
) -> None:
    target.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target.model_path)

    lines = [
        f"{target.condition} — {target.target_name} ({target.chembl_id})",
        "=" * 60,
        target.description,
        "",
        f"Updated: {utc_now_iso()}",
        f"Data source: {data_source}",
        f"Split method: {metrics['split_method']}",
        f"Compounds: {metrics['n_compounds']}  (active: {metrics['n_active']}, inactive: {metrics['n_inactive']})",
        f"Train: {metrics['train_size']}  |  Test: {metrics['test_size']}",
        f"Test ROC-AUC: {metrics['roc_auc']:.4f}",
        f"Test PR-AUC:  {metrics['pr_auc']:.4f}",
        f"CV ROC-AUC:   {metrics['cv_roc_auc']:.4f}",
        f"CV PR-AUC:    {metrics['cv_pr_auc']:.4f}",
        f"CV method:    {metrics['cv_split_method']} ({metrics['cv_folds']} folds)",
        "",
        "Baselines (same holdout split):",
    ]
    for name, baseline in metrics["baselines"].items():
        lines.append(
            f"  {name}: ROC-AUC={baseline['roc_auc']:.4f}, PR-AUC={baseline['pr_auc']:.4f}"
        )
    lines.extend(["", metrics["classification_report"]])

    external = metrics.get("external_validation")
    if external:
        lines.extend(
            [
                "",
                f"External validation: {external['source_file']}",
                f"Compounds: {external['n_compounds']}  "
                f"(active: {external['n_active']}, inactive: {external['n_inactive']})",
                f"External ROC-AUC: {external['roc_auc']:.4f}",
                f"External PR-AUC:  {external['pr_auc']:.4f}",
                "",
                external["classification_report"],
            ]
        )
    target.metrics_path.write_text("\n".join(lines))


def load_training_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    return json.loads(HISTORY_PATH.read_text())


def append_training_history(entry: dict) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    history = load_training_history()
    history.append(entry)
    HISTORY_PATH.write_text(json.dumps(history, indent=2))


def update_manifest(target: MentalHealthTarget, metrics: dict, data_source: str, new_compounds: int) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text())

    manifest["last_update"] = utc_now_iso()
    manifest.setdefault("targets", {})
    manifest["targets"][target.key] = {
        "condition": target.condition,
        "chembl_id": target.chembl_id,
        "data_source": data_source,
        "compounds": metrics["n_compounds"],
        "active": metrics["n_active"],
        "inactive": metrics["n_inactive"],
        "split_method": metrics["split_method"],
        "cv_split_method": metrics["cv_split_method"],
        "cv_folds": metrics["cv_folds"],
        "test_roc_auc": round(metrics["roc_auc"], 4),
        "test_pr_auc": round(metrics["pr_auc"], 4),
        "cv_roc_auc": round(metrics["cv_roc_auc"], 4),
        "cv_pr_auc": round(metrics["cv_pr_auc"], 4),
        "baselines": metrics["baselines"],
        "external_validation": metrics.get("external_validation"),
        "new_compounds_added": new_compounds,
        "model_path": str(target.model_path),
        "cache_path": str(target.cache_path),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


def load_model(target: MentalHealthTarget) -> RandomForestClassifier:
    if not target.model_path.exists():
        raise FileNotFoundError(
            f"No model for {target.condition}. Run: python update_models.py"
        )
    return joblib.load(target.model_path)
