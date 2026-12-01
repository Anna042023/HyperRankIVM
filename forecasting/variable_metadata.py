from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List

import numpy as np


@dataclass
class OntologyBundle:
    variable_names: List[str]
    feature_names: List[str]
    target_name: str
    target_index: int
    descriptions: Dict[str, str]
    ontology_adj: np.ndarray
    groups: Dict[str, List[str]]


ETT_DESCRIPTIONS = {
    "HUFL": "The time series variable HUFL measures the high useful load of the electricity transformer.",
    "HULL": "The time series variable HULL measures the high useless load of the electricity transformer.",
    "MUFL": "The time series variable MUFL measures the middle useful load of the electricity transformer.",
    "MULL": "The time series variable MULL measures the middle useless load of the electricity transformer.",
    "LUFL": "The time series variable LUFL measures the low useful load of the electricity transformer.",
    "LULL": "The time series variable LULL measures the low useless load of the electricity transformer.",
    "OT": "The time series variable OT measures the oil temperature of the electricity transformer.",
}


def generate_variable_descriptions(dataset: str, variable_names: List[str], target_name: str) -> Dict[str, str]:
    if dataset.lower() in {"etth1", "etth2", "ettm1", "ettm2"}:
        return {n: ETT_DESCRIPTIONS.get(n, f"The time series variable {n} measures a transformer-related signal.") for n in variable_names}
    return {n: f"The time series variable {n} measures a dataset-specific signal in {dataset}." for n in variable_names}


def build_ontology_bundle(dataset: str, variable_names: List[str], train_array: np.ndarray) -> OntologyBundle:
    target_index = len(variable_names) - 1
    target_name = variable_names[target_index]
    feature_names = variable_names[:target_index]
    descriptions = generate_variable_descriptions(dataset, variable_names, target_name)

    groups: Dict[str, List[str]] = {"all": variable_names, "target": [target_name]}
    if dataset.lower() in {"etth1", "etth2", "ettm1", "ettm2"}:
        groups.update({
            "high": [n for n in variable_names if n.startswith("HU")],
            "middle": [n for n in variable_names if n.startswith("MU")],
            "low": [n for n in variable_names if n.startswith("LU")],
            "useful": [n for n in variable_names if n in {"HUFL", "MUFL", "LUFL"}],
            "useless": [n for n in variable_names if n in {"HULL", "MULL", "LULL"}],
        })

    idx = {v: i for i, v in enumerate(variable_names)}
    n = len(variable_names)
    adj = np.eye(n, dtype=np.float32)
    for members in groups.values():
        valid = [m for m in members if m in idx]
        for a, b in combinations(valid, 2):
            ia, ib = idx[a], idx[b]
            adj[ia, ib] = 1.0
            adj[ib, ia] = 1.0

    return OntologyBundle(variable_names, feature_names, target_name, target_index, descriptions, adj, groups)


def ontology_neighbors(bundle: OntologyBundle, variable_name: str) -> List[str]:
    if variable_name not in bundle.variable_names:
        return []
    idx = bundle.variable_names.index(variable_name)
    neigh = np.where(bundle.ontology_adj[idx] > 0)[0].tolist()
    return [bundle.variable_names[i] for i in neigh if i != idx]
