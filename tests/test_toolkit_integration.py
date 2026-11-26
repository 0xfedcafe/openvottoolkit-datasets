"""The readers as the toolkit sees them: discovered through entry points, and sharing
the loader chain with the toolkit's own readers and with each other."""

from __future__ import annotations

from importlib.metadata import entry_points
from pathlib import Path

import pytest
from vot.dataset import load_dataset, sequence_reader

from builders import ANTIUAV_SEQUENCE, ANTIUAV_SPLIT_SEQUENCE, LASOT_SEQUENCE, LSOTB_SEQUENCE
from helpers import needs_datumaro
from vot_datasets import DatasetReader, annotation_tools, antiuav, lasot, lsotb_tir

READERS: dict[str, DatasetReader] = {
    "antiuav": antiuav.reader,
    "lasot": lasot.reader,
    "lsotb_tir": lsotb_tir.reader,
    "annotation_tools": annotation_tools.reader,
}

installed = pytest.mark.skipif(
    not READERS.keys() <= {entry.name for entry in entry_points(group="vot_loader")},
    reason="vot-datasets is not installed, so its entry points are not registered")


def owners(path: Path) -> list[str]:
    """The readers that take ``path`` for a sequence of theirs."""
    return [name for name, reader in READERS.items() if reader.read_sequence(path) is not None]


def indexers(path: Path) -> list[str]:
    """The readers that take ``path`` for a dataset folder of theirs."""
    return [name for name, reader in READERS.items() if reader.list_sequences(path) is not None]


@pytest.fixture
def sequences(antiuav_root: Path, lasot_root: Path, lsotb_root: Path, cvat_export: Path,
              mot_export: Path, coco_export: Path) -> dict[str, list[Path]]:
    """Sequence paths in every layout, by the name of the reader that owns them."""
    return {
        "antiuav": [antiuav_root / ANTIUAV_SEQUENCE],
        "lasot": [lasot_root / LASOT_SEQUENCE / "img"],
        "lsotb_tir": [lsotb_root / LSOTB_SEQUENCE],
        "annotation_tools": [cvat_export, mot_export, coco_export],
    }


def test_each_sequence_is_claimed_by_exactly_one_reader(
        sequences: dict[str, list[Path]]) -> None:
    for owner, paths in sequences.items():
        for path in paths:
            assert owners(path) == [owner], path


def test_each_root_is_indexed_by_exactly_one_reader(antiuav_root: Path, lasot_root: Path,
                                                    lsotb_root: Path,
                                                    cvat_export: Path) -> None:
    roots = {
        "antiuav": antiuav_root,
        "lasot": lasot_root,
        "lsotb_tir": lsotb_root,
        "annotation_tools": cvat_export,
    }

    for owner, root in roots.items():
        assert indexers(root) == [owner], root


@installed
def test_toolkit_readers_leave_these_sequences_alone(sequences: dict[str, list[Path]]) -> None:
    """The toolkit tries loaders in no fixed order, so every loader that does not own a
    path has to decline it without raising, whichever toolkit is installed."""
    own = {reader.read_sequence for reader in READERS.values()}
    foreign = [loader for _, loader in sequence_reader.items() if loader not in own]

    for paths in sequences.values():
        for path in paths:
            for loader in foreign:
                claimed = f"{loader.__module__}.{loader.__name__} claimed {path}"
                assert loader(str(path)) is None, claimed


@installed
@pytest.mark.parametrize("root_fixture, expected", [
    ("antiuav_root", {ANTIUAV_SEQUENCE.name: "antiuav", ANTIUAV_SPLIT_SEQUENCE.name: "antiuav"}),
    ("lasot_root", {LASOT_SEQUENCE.name: "lasot"}),
    ("lsotb_root", {LSOTB_SEQUENCE.name: "lsotb_tir"}),
    pytest.param("cvat_export", {"cvat_clip": "cvat"}, marks=needs_datumaro),
    pytest.param("mot_export", {"mot_clip": "mot_seq"}, marks=needs_datumaro),
    pytest.param("coco_export", {"coco_clip": "coco_instances"}, marks=needs_datumaro),
])
def test_toolkit_loads_the_dataset(request: pytest.FixtureRequest, root_fixture: str,
                                   expected: dict[str, str]) -> None:
    """``load_dataset`` finds the plugin through its entry points and reads the data."""
    root: Path = request.getfixturevalue(root_fixture)

    dataset = load_dataset(str(root))

    assert {sequence.name: sequence.metadata("format") for sequence in dataset} == expected

    for sequence in dataset:
        assert len(sequence) > 0
        assert sequence.frame(0).image() is not None
