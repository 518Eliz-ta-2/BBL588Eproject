"""Load the YAML config and apply command-line overrides like  disc.refine=hough."""
from __future__ import annotations  # lets us write type hints like "str | None" on older Python

import copy                # deepcopy: duplicate a nested dict so the original stays unchanged
import os                  # read environment variables (ODOC_DATA_ROOT)
from pathlib import Path   # OS-independent file paths

import yaml                # reads the .yaml config files into Python dicts

PROJECT_ROOT = Path(__file__).resolve().parents[2]                 # project folder (2 levels above src/odoc/)
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"         # all method parameters live here
LOCAL_CONFIG = PROJECT_ROOT / "configs" / "local.yaml"   # per-computer settings (gitignored)


def _deep_update(base: dict, upd: dict) -> dict:
    """Merge dict `upd` into `base`, going inside nested sections instead of replacing them."""
    for k, v in upd.items():                                     # every key of the new settings
        if isinstance(v, dict) and isinstance(base.get(k), dict):  # both are sections -> merge inside
            _deep_update(base[k], v)                             # recursive call for the sub-section
        else:
            base[k] = v                                          # plain value -> overwrite
    return base


def set_by_path(cfg: dict, dotted: str, value) -> None:
    """Set one value given a dotted name, e.g. 'disc.refine' -> cfg['disc']['refine'] = value."""
    keys = dotted.split(".")                    # 'disc.refine' -> ['disc', 'refine']
    d = cfg                                     # start at the top of the config
    for k in keys[:-1]:                         # walk down every section except the last key
        if k not in d:                          # typo protection: refuse unknown sections
            raise KeyError(f"unknown config section {k!r} in {dotted!r}")
        d = d[k]
    if keys[-1] not in d:                       # typo protection: refuse unknown keys
        raise KeyError(f"unknown config key {dotted!r}")
    d[keys[-1]] = value                         # finally set the value


def load_config(path: str | Path | None = None, overrides: list[str] | tuple = ()) -> dict:
    """Read default.yaml, then local.yaml, then an optional extra file, then 'key=value' overrides."""
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)                                 # 1) default parameters
    if LOCAL_CONFIG.exists():
        with open(LOCAL_CONFIG, encoding="utf-8") as f:
            _deep_update(cfg, yaml.safe_load(f) or {})          # 2) this computer's settings (data path)
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        with open(path, encoding="utf-8") as f:
            _deep_update(cfg, yaml.safe_load(f) or {})          # 3) an extra config file given by the user
    for ov in overrides:                                        # 4) command-line '--set key=value' options
        key, sep, val = ov.partition("=")                       # split at the first '='
        if not sep:                                             # no '=' -> wrong format
            raise ValueError(f"override must look like key=value, got {ov!r}")
        set_by_path(cfg, key.strip(), yaml.safe_load(val))      # yaml turns "0.5" into a float, "true" into bool
    return cfg


def with_overrides(cfg: dict, overrides: dict) -> dict:
    """Copy of the config with some values changed (used by the ablation script)."""
    out = copy.deepcopy(cfg)                    # copy, so the base config is not modified
    for k, v in overrides.items():
        set_by_path(out, k, v)
    return out


def data_root(cfg: dict, cli_value: str | None = None) -> Path:
    """Folder that contains the datasets: command line > config file > environment variable."""
    root = cli_value or cfg["data"].get("root") or os.environ.get("ODOC_DATA_ROOT")  # first one that is set
    if not root:                                # none set -> stop with a helpful message
        raise SystemExit("Data folder unknown: pass --data-root, set data.root in configs/local.yaml, "
                         "or set the ODOC_DATA_ROOT environment variable.")
    return Path(root)
