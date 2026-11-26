"""The LSOTB-TIR reader."""

from __future__ import annotations

from pathlib import Path

from builders import HEIGHT, LSOTB_SEQUENCE, LSOTB_UNANNOTATED, WIDTH, numbered, write_frames
from helpers import boxes, frame_tags, load
from vot_datasets.lsotb_tir import reader


def test_lists_only_annotated_sequences(lsotb_root: Path) -> None:
    assert reader.list_sequences(lsotb_root) == [str(LSOTB_SEQUENCE)]


def test_reads_boxes_from_the_annotation_folder(lsotb_root: Path) -> None:
    sequence = load(reader, lsotb_root / LSOTB_SEQUENCE)

    assert sequence.name == LSOTB_SEQUENCE.name
    assert len(sequence) == 3
    assert sequence.size == (WIDTH, HEIGHT)
    assert boxes(sequence) == [(7, 8, 10, 5), (8, 8, 10, 5), (9, 8, 10, 5)]
    assert frame_tags(sequence) == [[], [], []]


def test_sequence_without_annotations_is_not_claimed(lsotb_root: Path) -> None:
    assert reader.read_sequence(lsotb_root / LSOTB_UNANNOTATED) is None


def test_other_folders_are_not_claimed(tmp_path: Path) -> None:
    write_frames(tmp_path / "sequences" / "x" / "img", numbered(1, "{:04d}.jpg"))

    # A sequences/ folder without the anno/ folder next to it is not LSOTB-TIR.
    assert reader.list_sequences(tmp_path) is None
    assert reader.read_sequence(tmp_path / "sequences" / "x") is None
