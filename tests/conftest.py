from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mental_health_common import smiles_to_fingerprint


@pytest.fixture
def molecular_dataset() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    scaffolds = [
        "c1ccccc1",
        "c1ccncc1",
        "c1ccoc1",
        "c1ccsc1",
        "C1CCCCC1",
        "C1CCCC1",
        "c1ccc2ccccc2c1",
        "c1ccc2cc3ccccc3cc2c1",
    ]
    smiles = []
    labels = []
    molecule_ids = []
    for scaffold_index, scaffold in enumerate(scaffolds):
        for variant_index, prefix in enumerate(("", "C", "CC")):
            smiles.append(f"{prefix}{scaffold}")
            labels.append(int(scaffold_index < 4))
            molecule_ids.append(f"CHEMBLTEST{scaffold_index}_{variant_index}")

    dataframe = pd.DataFrame(
        {
            "molecule_chembl_id": molecule_ids,
            "canonical_smiles": smiles,
            "label": labels,
        }
    )
    features = np.vstack([smiles_to_fingerprint(value) for value in smiles])
    return features, np.asarray(labels), dataframe


@pytest.fixture
def external_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "molecule_chembl_id": ["EXT1", "EXT2", "EXT3", "EXT4"],
            "canonical_smiles": [
                "CCCC",
                "CCO",
                "c1ccc2ncccc2c1",
                "CC(=O)Oc1ccccc1C(=O)O",
            ],
            "label": [0, 0, 1, 1],
        }
    )
