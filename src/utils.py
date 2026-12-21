"""Small shared helpers: config loading, seeding, device selection, labelling."""
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path):
    """Load a YAML config. If it has `base: other.yaml`, start from that file (path relative
    to this one) and override only the keys given here, e.g. configs/pilot50.yaml."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base", None)
    if base is None:
        return cfg
    return _merge(load_config(path.parent / base), cfg)


def _merge(base, override):
    out = dict(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    """Give each DataLoader worker its own numpy/random seed (so augmentations differ)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def label_from_median(median: float, benign_max: float, malignant_min: float) -> int:
    """Turn a median radiologist malignancy rating (1-5) into a binary label.

    Returns 0 (benign), 1 (malignant) or -1 (ambiguous -> excluded from training).
    """
    if median <= benign_max:
        return 0
    if median >= malignant_min:
        return 1
    return -1


def patch_numpy_for_pylidc():
    """pylidc 0.2.3 still uses np.int / np.float, which newer numpy removed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, typ in [("int", int), ("float", float), ("bool", bool)]:
            if not hasattr(np, name):
                setattr(np, name, typ)


def patch_configparser_for_pylidc():
    """pylidc 0.2.3 reads pylidc.conf with configparser.SafeConfigParser, removed in Python 3.12.

    SafeConfigParser was just an old name for ConfigParser, so point the old name at it.
    Without this, every scan fails during full extraction (reading the DICOM path).
    """
    import configparser

    if not hasattr(configparser, "SafeConfigParser"):
        configparser.SafeConfigParser = configparser.ConfigParser


def patch_pkg_resources_for_pylidc():
    """pylidc 0.2.3 does `import pkg_resources` to find its bundled pylidc.sqlite file.

    setuptools >= 81 no longer ships pkg_resources, so a fresh venv fails on `import pylidc`.
    If the real module is missing, register a tiny stand-in that provides the one function
    pylidc uses (resource_filename), built on the standard-library importlib.util.
    """
    import importlib.util
    import sys
    import types
    from pathlib import Path

    try:
        import pkg_resources  # noqa: F401  (real one available -> nothing to do)
        return
    except ImportError:
        pass

    def resource_filename(package, resource):
        spec = importlib.util.find_spec(package)
        return str(Path(spec.origin).parent / resource)

    shim = types.ModuleType("pkg_resources")
    shim.resource_filename = resource_filename
    sys.modules["pkg_resources"] = shim
