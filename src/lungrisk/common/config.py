"""YAML config loading with single-parent inheritance via an ``extends:`` key.

Example::

    # configs/clinical.yaml
    extends: base.yaml
    run_name: clinical_baseline

``load_config("configs/clinical.yaml")`` returns ``base.yaml`` deep-merged with
``clinical.yaml`` (child keys win). Every config must define an integer ``seed``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS: tuple[str, ...] = ("seed",)


class ConfigError(ValueError):
    """Raised when a config file is malformed or misses a required key."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict: ``override`` merged recursively into ``base``.

    Nested dicts are merged; any other value in ``override`` replaces the base value.
    Neither input is mutated.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_yaml_chain(path: Path, seen: set[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"Circular 'extends' chain at {path}")
    seen.add(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Top level of {path} must be a mapping, got {type(data).__name__}")

    parent = data.pop("extends", None)
    if parent is None:
        return data
    return deep_merge(_load_yaml_chain(path.parent / parent, seen), data)


def validate_config(cfg: dict[str, Any]) -> None:
    """Raise :class:`ConfigError` unless ``cfg`` has every required key and an int seed."""
    missing = [key for key in REQUIRED_KEYS if cfg.get(key) is None]
    if missing:
        raise ConfigError(f"Config is missing required key(s): {missing}")
    seed = cfg["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError(f"'seed' must be an integer, got {seed!r}")


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config, resolve ``extends:``, apply ``overrides`` and validate."""
    cfg = _load_yaml_chain(Path(path), seen=set())
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate_config(cfg)
    return cfg
