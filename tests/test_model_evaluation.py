from __future__ import annotations

import numpy as np
import pytest

from mental_health_common import train_and_evaluate
from model_evaluation import (
    classification_metrics,
    cross_validation_splits,
    smiles_to_scaffold,
    train_test_split_indices,
)


def test_classification_metrics_include_roc_and_pr_auc():
    metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])

    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["pr_auc"] == pytest.approx(5 / 6)
    assert metrics["confusion_matrix"] == [[2, 0], [1, 1]]


def test_scaffold_holdout_is_disjoint_and_reproducible(molecular_dataset):
    _, labels, dataframe = molecular_dataset
    smiles = dataframe["canonical_smiles"].tolist()

    train_indices, test_indices = train_test_split_indices(smiles, labels)
    repeated_train, repeated_test = train_test_split_indices(smiles, labels)

    np.testing.assert_array_equal(train_indices, repeated_train)
    np.testing.assert_array_equal(test_indices, repeated_test)
    train_scaffolds = {smiles_to_scaffold(smiles[index]) for index in train_indices}
    test_scaffolds = {smiles_to_scaffold(smiles[index]) for index in test_indices}
    assert train_scaffolds.isdisjoint(test_scaffolds)
    assert len(np.unique(labels[train_indices])) == 2
    assert len(np.unique(labels[test_indices])) == 2


def test_scaffold_cross_validation_keeps_folds_disjoint(molecular_dataset):
    _, labels, dataframe = molecular_dataset
    smiles = dataframe["canonical_smiles"].tolist()

    folds = cross_validation_splits(smiles, labels)

    assert len(folds) >= 2
    all_validation_indices = np.concatenate([validation for _, validation in folds])
    np.testing.assert_array_equal(
        np.sort(all_validation_indices), np.arange(len(labels))
    )
    for train_indices, validation_indices in folds:
        train_scaffolds = {smiles_to_scaffold(smiles[index]) for index in train_indices}
        validation_scaffolds = {
            smiles_to_scaffold(smiles[index]) for index in validation_indices
        }
        assert train_scaffolds.isdisjoint(validation_scaffolds)
        assert len(np.unique(labels[train_indices])) == 2


def test_training_reports_pr_auc_and_matched_baselines(molecular_dataset):
    features, labels, dataframe = molecular_dataset

    _, metrics = train_and_evaluate(
        features,
        labels,
        smiles=dataframe["canonical_smiles"].tolist(),
        split_method="scaffold",
        n_estimators=10,
    )

    assert metrics["split_method"] == "scaffold"
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["cv_pr_auc"] <= 1.0
    assert set(metrics["baselines"]) == {"majority_class", "logistic_regression"}
    assert metrics["baselines"]["majority_class"]["roc_auc"] == pytest.approx(0.5)
    assert metrics["train_size"] + metrics["test_size"] == len(labels)
    assert metrics["cv_split_method"] == "scaffold"


def test_scaffold_split_rejects_a_single_scaffold_group():
    smiles = ["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1"]

    with pytest.raises(ValueError, match="at least two distinct"):
        train_test_split_indices(smiles, [0, 1, 0, 1])


def test_scaffold_cv_signals_when_folds_are_not_supported():
    smiles = [
        "c1ccccc1",
        "Cc1ccccc1",
        "CCc1ccccc1",
        "CCCc1ccccc1",
        "C1CCCCC1",
        "CC1CCCCC1",
        "c1ccncc1",
        "Cc1ccncc1",
    ]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]

    assert cross_validation_splits(smiles, labels) == []
