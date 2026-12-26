"""Experiment settings: one YAML file per experiment, which can start from another one through `base:`."""
from pathlib import Path

import yaml


def load_config(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    base = cfg.pop("base", None)
    if base is None:
        return cfg
    parent = load_config(path.parent / base)
    unknown = cfg.keys() - parent.keys()
    if unknown:
        raise ValueError(f"{path}: {sorted(unknown)} not in {base}")
    return parent | cfg
