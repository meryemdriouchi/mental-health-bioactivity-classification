from __future__ import annotations

import json

import mental_health_common
import model_updater
import targets_config
from mental_health_common import clean_activity_data, load_model, predict_single
from model_updater import train_one_target
from targets_config import MentalHealthTarget


def test_clean_activity_data_uses_median_and_activity_threshold():
    import pandas as pd

    raw = pd.DataFrame(
        {
            "molecule_chembl_id": ["A", "A", "B"],
            "canonical_smiles": ["CCO", "CCO", "CCCC"],
            "standard_value": [500, 1500, 1001],
            "standard_units": ["nM", "nM", "nM"],
            "standard_type": ["IC50", "IC50", "Ki"],
        }
    )

    cleaned = clean_activity_data(raw, "chembl").set_index("molecule_chembl_id")

    assert cleaned.loc["A", "median_ic50_nm"] == 1000
    assert cleaned.loc["A", "label"] == 1
    assert cleaned.loc["B", "label"] == 0


def test_train_one_target_end_to_end(
    tmp_path, monkeypatch, molecular_dataset, external_dataframe
):
    _, _, development_df = molecular_dataset
    data_dir = tmp_path / "targets"
    models_dir = tmp_path / "models"
    manifest_path = tmp_path / "manifest.json"
    history_path = models_dir / "training_history.json"
    monkeypatch.setattr(targets_config, "DATA_DIR", data_dir)
    monkeypatch.setattr(targets_config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(mental_health_common, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(mental_health_common, "HISTORY_PATH", history_path)
    monkeypatch.setattr(model_updater, "DATA_DIR", data_dir)
    monkeypatch.setattr(model_updater, "MODELS_DIR", models_dir)

    target = MentalHealthTarget(
        key="test_target",
        condition="Test condition",
        target_name="Test protein",
        chembl_id="CHEMBLTEST",
        example_drugs=(),
        sample_file="unused.csv",
        description="Offline integration test.",
    )
    data_dir.mkdir(parents=True)
    development_df.to_csv(target.cache_path, index=False)
    external_path = tmp_path / "test_target_external.csv"
    external_dataframe.to_csv(external_path, index=False)

    original_train = model_updater.train_and_evaluate

    def fast_train(*args, **kwargs):
        return original_train(*args, **kwargs, n_estimators=10)

    monkeypatch.setattr(model_updater, "train_and_evaluate", fast_train)
    metrics = train_one_target(
        target,
        min_active=5,
        min_inactive=5,
        split_method="scaffold",
        external_validation_path=external_path,
    )

    assert metrics is not None
    assert metrics["status"] == "deployed"
    assert metrics["split_method"] == "scaffold"
    assert metrics["external_validation"]["n_compounds"] == 4
    assert target.model_path.is_file()
    assert "External PR-AUC" in target.metrics_path.read_text()
    assert "logistic_regression" in target.metrics_path.read_text()

    manifest = json.loads(manifest_path.read_text())
    saved = manifest["targets"]["test_target"]
    assert saved["test_pr_auc"] == round(metrics["pr_auc"], 4)
    assert saved["baselines"]["majority_class"]["roc_auc"] == 0.5

    history = json.loads(history_path.read_text())
    assert history[-1]["split_method"] == "scaffold"
    assert history[-1]["external_validation"]["n_compounds"] == 4

    prediction = predict_single(load_model(target), "CCO")
    assert prediction["prediction"] in {"active", "inactive"}
    assert 0.0 <= prediction["probability_active"] <= 1.0
