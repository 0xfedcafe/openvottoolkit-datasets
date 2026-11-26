"""One dataset per supported layout, built in a temporary directory."""

from __future__ import annotations

from pathlib import Path

import pytest

import builders


@pytest.fixture
def antiuav_root(tmp_path: Path) -> Path:
    """Two frame-based sequences: one directly under the root, one inside a split folder."""
    return builders.antiuav_root(tmp_path / "antiuav")


@pytest.fixture
def antiuav300_root(tmp_path: Path) -> Path:
    """One video-based sequence whose frames have not been extracted."""
    return builders.antiuav300_root(tmp_path / "antiuav300")


@pytest.fixture
def lasot_root(tmp_path: Path) -> Path:
    return builders.lasot_root(tmp_path / "lasot")


@pytest.fixture
def lsotb_root(tmp_path: Path) -> Path:
    """One annotated sequence and one sequence folder that has no annotation file."""
    return builders.lsotb_root(tmp_path / "lsotb")


@pytest.fixture
def cvat_export(tmp_path: Path) -> Path:
    return builders.cvat_clip(tmp_path / "cvat_clip")


@pytest.fixture
def mot_export(tmp_path: Path) -> Path:
    return builders.mot_clip(tmp_path / "mot_clip")


@pytest.fixture
def coco_export(tmp_path: Path) -> Path:
    return builders.coco_clip(tmp_path / "coco_clip")
