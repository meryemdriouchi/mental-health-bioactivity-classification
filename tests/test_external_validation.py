from __future__ import annotations

import pytest

from mental_health_common import evaluate_external_validation, make_random_forest


def test_external_validation_reports_metrics(
    tmp_path, molecular_dataset, external_dataframe
):
    features, labels, development_df = molecular_dataset
    model = make_random_forest(n_estimators=10)
    model.fit(features, labels)
    external_path = tmp_path / "external.csv"
    external_dataframe.to_csv(external_path, index=False)

    metrics = evaluate_external_validation(model, external_path, development_df)

    assert metrics["source_file"] == "external.csv"
    assert metrics["n_compounds"] == 4
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0


def test_external_validation_rejects_compound_overlap(
    tmp_path, molecular_dataset, external_dataframe
):
    features, labels, development_df = molecular_dataset
    model = make_random_forest(n_estimators=10)
    model.fit(features, labels)
    external_dataframe.loc[0, "canonical_smiles"] = development_df.loc[
        0, "canonical_smiles"
    ]
    external_path = tmp_path / "overlapping.csv"
    external_dataframe.to_csv(external_path, index=False)

    with pytest.raises(ValueError, match="development dataset"):
        evaluate_external_validation(model, external_path, development_df)


def test_external_validation_rejects_identifier_overlap(
    tmp_path, molecular_dataset, external_dataframe
):
    features, labels, development_df = molecular_dataset
    model = make_random_forest(n_estimators=10)
    model.fit(features, labels)
    external_dataframe.loc[0, "molecule_chembl_id"] = development_df.loc[
        0, "molecule_chembl_id"
    ]
    external_path = tmp_path / "overlapping_ids.csv"
    external_dataframe.to_csv(external_path, index=False)

    with pytest.raises(ValueError, match="development dataset"):
        evaluate_external_validation(model, external_path, development_df)
