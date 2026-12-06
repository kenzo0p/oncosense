from pathlib import Path

import pytest

from lungrisk.common.config import ConfigError, deep_merge, load_config

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_deep_merge_is_recursive_and_pure():
    base = {"a": 1, "nested": {"x": 1, "y": 2}}
    override = {"nested": {"y": 3}, "b": 2}
    merged = deep_merge(base, override)
    assert merged == {"a": 1, "b": 2, "nested": {"x": 1, "y": 3}}
    assert base == {"a": 1, "nested": {"x": 1, "y": 2}}  # unchanged


def test_extends_chain(tmp_path):
    write(tmp_path / "base.yaml", "seed: 1\nsplit: {test_size: 0.2, stratify: true}\n")
    child = write(tmp_path / "child.yaml", "extends: base.yaml\nsplit: {test_size: 0.3}\n")
    cfg = load_config(child)
    assert cfg == {"seed": 1, "split": {"test_size": 0.3, "stratify": True}}


def test_overrides_applied_last(tmp_path):
    cfg = load_config(write(tmp_path / "c.yaml", "seed: 1\n"), overrides={"seed": 7})
    assert cfg["seed"] == 7


@pytest.mark.parametrize("text", ["run_name: x\n", "seed: null\n", "seed: '42'\n", "seed: true\n"])
def test_seed_is_required_and_integer(tmp_path, text):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path / "c.yaml", text))


def test_circular_extends_rejected(tmp_path):
    write(tmp_path / "a.yaml", "extends: b.yaml\nseed: 1\n")
    write(tmp_path / "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ConfigError, match="Circular"):
        load_config(tmp_path / "a.yaml")


@pytest.mark.parametrize("name", ["base.yaml", "clinical.yaml", "ct.yaml", "fusion.yaml"])
def test_repo_configs_load(name):
    cfg = load_config(REPO_CONFIGS / name)
    assert isinstance(cfg["seed"], int)
    assert cfg["data"]["patient_col"] == "patient_id"
