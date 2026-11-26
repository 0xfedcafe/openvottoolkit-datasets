"""The LaSOT reader."""

from __future__ import annotations

from pathlib import Path

import pytest
from vot.dataset import DatasetException

from builders import (
    HEIGHT,
    LASOT_SEQUENCE,
    WIDTH,
    lasot_sequence,
    numbered,
    write_frames,
    write_text,
)
from helpers import boxes, frame_tags, load
from vot_datasets.lasot import reader


def test_lists_class_and_sequence_folders(lasot_root: Path) -> None:
    assert reader.list_sequences(lasot_root) == [str(LASOT_SEQUENCE / "img")]

    # A class folder can be used as the dataset root as well.
    class_folder = lasot_root / LASOT_SEQUENCE.parent
    assert reader.list_sequences(class_folder) == [str(Path(LASOT_SEQUENCE.name, "img"))]


def test_reads_boxes_and_flags(lasot_root: Path) -> None:
    sequence = load(reader, lasot_root / LASOT_SEQUENCE / "img")

    assert sequence.name == LASOT_SEQUENCE.name
    assert len(sequence) == 3
    assert sequence.size == (WIDTH, HEIGHT)
    assert boxes(sequence) == [(10, 20, 30, 15), (11, 20, 30, 15), None]
    assert frame_tags(sequence) == [[], ["out_of_view"], ["full_occlusion"]]


def test_flag_files_are_optional_and_padded(tmp_path: Path) -> None:
    folder = lasot_sequence(tmp_path / "cat-3", "1,1,5,5\n1,1,5,5\n1,1,5,5\n", frames=3,
                            out_of_view="1")

    sequence = load(reader, folder / "img")

    assert frame_tags(sequence) == [["out_of_view"], [], []]


def test_whitespace_separated_boxes(tmp_path: Path) -> None:
    folder = lasot_sequence(tmp_path / "cat-4", "1\t2 3.5   4\n", frames=1)

    assert boxes(load(reader, folder / "img")) == [(1, 2, 3.5, 4)]


@pytest.mark.parametrize("groundtruth", [
    pytest.param("1,1,5,5\n", id="fewer boxes than frames"),
    pytest.param("1,1,5,5\n1,1,5\n", id="box of three values"),
    pytest.param("1,1,5,5\n1,1,5,wide\n", id="box that is not numeric"),
])
def test_bad_groundtruth_is_an_error(tmp_path: Path, groundtruth: str) -> None:
    folder = lasot_sequence(tmp_path / "cat-5", groundtruth, frames=2)

    with pytest.raises(DatasetException):
        len(load(reader, folder / "img"))


def test_other_folders_are_not_claimed(tmp_path: Path) -> None:
    # groundtruth.txt next to the frames (no img/ folder) is another format's layout.
    folder = tmp_path / "flat"
    write_frames(folder, numbered(1, "{:08d}.jpg"))
    write_text(folder / "groundtruth.txt", "1,1,5,5\n")

    assert reader.list_sequences(tmp_path) is None
    assert reader.read_sequence(folder) is None


def test_sequence_is_addressed_by_its_frame_folder(lasot_root: Path) -> None:
    """The sequence folder itself is left to the toolkit's legacy reader, which accepts
    any folder with a groundtruth.txt; only the frame folder is unambiguous."""
    folder = lasot_root / LASOT_SEQUENCE

    assert reader.read_sequence(folder) is None
    assert reader.read_sequence(folder / "img") is not None
