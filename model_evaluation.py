"""Data splitting and evaluation utilities for molecular classifiers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split

SPLIT_METHODS = ("random", "scaffold")


def smiles_to_scaffold(smiles: str) -> str:
    """Return the Bemis-Murcko scaffold used to keep related molecules together."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot calculate a scaffold for invalid SMILES: {smiles}")
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def classification_metrics(y_true: Sequence[int], y_prob: Sequence[float]) -> dict:
    """Calculate ranking and threshold-based binary classification metrics."""
    y = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(y_prob, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("Need both active and inactive compounds to calculate ROC-AUC.")

    predictions = (probabilities >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "confusion_matrix": confusion_matrix(y, predictions).tolist(),
        "classification_report": classification_report(
            y, predictions, target_names=["inactive", "active"], zero_division=0
        ),
        "n_compounds": int(len(y)),
        "n_active": int(y.sum()),
        "n_inactive": int((y == 0).sum()),
    }


def _has_both_classes(y: np.ndarray, indices: np.ndarray) -> bool:
    return len(np.unique(y[indices])) == 2


def train_test_split_indices(
    smiles: Sequence[str],
    y: Sequence[int],
    split_method: str = "scaffold",
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a random or scaffold-disjoint train/test split with both classes represented."""
    labels = np.asarray(y, dtype=int)
    indices = np.arange(len(labels))
    if split_method == "random":
        return train_test_split(
            indices, test_size=test_size, random_state=seed, stratify=labels
        )
    if split_method != "scaffold":
        raise ValueError(f"Unknown split method '{split_method}'. Choose from {SPLIT_METHODS}.")

    scaffolds = np.asarray([smiles_to_scaffold(value) for value in smiles])
    if len(np.unique(scaffolds)) < 2:
        raise ValueError("Scaffold splitting requires at least two distinct molecular scaffolds.")

    splitter = GroupShuffleSplit(n_splits=100, test_size=test_size, random_state=seed)
    best_split = None
    best_score = None
    expected_test_size = test_size * len(labels)
    for train_indices, test_indices in splitter.split(indices, labels, groups=scaffolds):
        if not (
            _has_both_classes(labels, train_indices)
            and _has_both_classes(labels, test_indices)
        ):
            continue
        score = (
            abs(len(test_indices) - expected_test_size),
            abs(labels[train_indices].mean() - labels[test_indices].mean()),
        )
        if best_score is None or score < best_score:
            best_split = (train_indices, test_indices)
            best_score = score

    if best_split is not None:
        return best_split
    raise ValueError(
        "Could not create a scaffold split with both classes in train and test. "
        "Provide more scaffold-diverse data or use split_method='random'."
    )


def cross_validation_splits(
    smiles: Sequence[str],
    y: Sequence[int],
    split_method: str = "scaffold",
    seed: int = 42,
    max_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build valid folds, returning an empty list when the data cannot support CV."""
    labels = np.asarray(y, dtype=int)
    min_class = min(int(labels.sum()), int((labels == 0).sum()))
    max_folds = min(max_splits, min_class)
    if max_folds < 2:
        return []

    scaffolds = None
    if split_method == "scaffold":
        scaffolds = np.asarray([smiles_to_scaffold(value) for value in smiles])
    elif split_method != "random":
        raise ValueError(f"Unknown split method '{split_method}'. Choose from {SPLIT_METHODS}.")

    for n_folds in range(max_folds, 1, -1):
        if scaffolds is not None and len(np.unique(scaffolds)) < n_folds:
            continue
        attempts = range(20) if split_method == "scaffold" else range(1)
        for attempt in attempts:
            if split_method == "scaffold":
                splitter = StratifiedGroupKFold(
                    n_splits=n_folds, shuffle=True, random_state=seed + attempt
                )
                folds = splitter.split(np.zeros(len(labels)), labels, groups=scaffolds)
            else:
                splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                folds = splitter.split(np.zeros(len(labels)), labels)

            valid_folds = [
                (train_indices, validation_indices)
                for train_indices, validation_indices in folds
                if _has_both_classes(labels, train_indices)
            ]
            if len(valid_folds) == n_folds:
                return valid_folds

    return []


def evaluate_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Evaluate simple models on exactly the same holdout split as the main model."""
    models = {
        "majority_class": DummyClassifier(strategy="prior", random_state=seed),
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=seed
        ),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        scores = classification_metrics(y_test, probabilities)
        results[name] = {"roc_auc": scores["roc_auc"], "pr_auc": scores["pr_auc"]}
    return results
