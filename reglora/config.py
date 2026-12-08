"""YAML configs with single inheritance (`_base_: other.yaml`) and command-line overrides (`key=value`, dotted keys)."""
import copy
import os

import yaml


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop('_base_', None)
    if base:
        cfg = _merge(load_config(os.path.join(os.path.dirname(path), base)), cfg)
    for o in overrides:
        k, v = o.split('=', 1)
        d = cfg
        *parents, leaf = k.split('.')
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = yaml.safe_load(v)
    return cfg
