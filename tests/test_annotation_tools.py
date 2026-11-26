"""The Datumaro-backed reader for annotation-tool exports."""

from __future__ import annotations

from pathlib import Path

import pytest
from vot.dataset import DatasetException, Sequence

from builders import HEIGHT, WIDTH, CocoBox, coco_export, numbered, write_frames, write_text
from helpers import boxes, frame_names, load, needs_datumaro
from vot_datasets.annotation_tools import COCO, CVAT, MOT, ExportLayout, reader


def objects(sequence: Sequence) -> list[str]:
    return sorted(sequence.objects())


class TestRecognition:
    """Finding the exports; this parses nothing and needs no Datumaro."""

    @pytest.mark.parametrize("export_fixture, layout", [
        ("cvat_export", CVAT),
        ("mot_export", MOT),
        ("coco_export", COCO),
    ])
    def test_layout_is_told_from_the_files(self, request: pytest.FixtureRequest,
                                           export_fixture: str,
                                           layout: type[ExportLayout]) -> None:
        folder: Path = request.getfixturevalue(export_fixture)

        assert isinstance(reader.layout_of(folder), layout)

    def test_export_folder_is_one_sequence(self, cvat_export: Path) -> None:
        assert reader.list_sequences(cvat_export) == [str(cvat_export)]

    def test_folder_of_exports_lists_each_by_name(self, cvat_export: Path,
                                                  mot_export: Path) -> None:
        assert cvat_export.parent == mot_export.parent

        assert reader.list_sequences(cvat_export.parent) == ["cvat_clip", "mot_clip"]

    def test_sequence_records_the_datumaro_format(self, mot_export: Path) -> None:
        assert load(reader, mot_export).metadata("format") == "mot_seq"

    def test_other_folders_are_not_claimed(self, tmp_path: Path) -> None:
        write_frames(tmp_path / "plain", numbered(1))
        # A Pascal VOC style XML is not a CVAT dump.
        write_text(tmp_path / "plain" / "000001.xml",
                   "<annotation><filename>000001.jpg</filename></annotation>")

        assert reader.list_sequences(tmp_path) is None
        assert reader.read_sequence(tmp_path / "plain") is None
        assert reader.read_sequence(tmp_path / "missing") is None


@needs_datumaro
class TestCVATVideo:

    def test_tracks_become_objects(self, cvat_export: Path) -> None:
        sequence = load(reader, cvat_export)

        assert sequence.name == "cvat_clip"
        assert len(sequence) == 4
        assert sequence.size == (WIDTH, HEIGHT)
        assert objects(sequence) == ["bird_1", "drone_0"]

    def test_boxes_keep_subpixel_coordinates(self, cvat_export: Path) -> None:
        sequence = load(reader, cvat_export)

        assert boxes(sequence, "drone_0") == [
            (5.5, 6.25, 10, 8), (6.5, 6.25, 10, 8), (7.5, 6.25, 10, 8), (8.5, 6.25, 10, 8)]

    def test_outside_and_ended_tracks_are_unknown(self, cvat_export: Path) -> None:
        sequence = load(reader, cvat_export)

        # Frame 2 is marked "outside"; the track has no box at all in frame 3.
        assert boxes(sequence, "bird_1") == [(30, 20, 6, 6), (30, 21, 6, 6), None, None]

    def test_frames_follow_the_frame_numbers(self, cvat_export: Path) -> None:
        sequence = load(reader, cvat_export)

        names = [name.lower() for name in frame_names(sequence)]
        assert names == numbered(4, "frame_{:06d}.png", start=0)


@needs_datumaro
class TestMOT:

    def test_tracks_become_objects(self, mot_export: Path) -> None:
        sequence = load(reader, mot_export)

        assert len(sequence) == 3
        assert sequence.size == (WIDTH, HEIGHT)
        assert objects(sequence) == ["bird_2", "drone_1"]
        assert boxes(sequence, "drone_1") == [(5, 6, 10, 8), (6, 6, 10, 8), (7, 6, 10, 8)]
        assert boxes(sequence, "bird_2") == [(30, 20, 6, 6), None, None]


@needs_datumaro
class TestCOCO:

    def test_track_ids_become_objects(self, coco_export: Path) -> None:
        sequence = load(reader, coco_export)

        assert len(sequence) == 3
        assert sequence.size == (WIDTH, HEIGHT)
        assert objects(sequence) == ["drone_4"]
        assert boxes(sequence, "drone_4") == [(5, 6, 10, 8), (6, 6, 10, 8), (7, 6, 10, 8)]

    def test_without_track_ids_the_label_names_the_object(self, tmp_path: Path) -> None:
        annotations = [CocoBox(1, 1.0, 2.0, 3.0, 4.0), CocoBox(2, 2.0, 2.0, 3.0, 4.0)]
        folder = coco_export(tmp_path / "single", annotations, frames=2)

        sequence = load(reader, folder)

        assert objects(sequence) == ["drone"]
        assert boxes(sequence, "drone") == [(1, 2, 3, 4), (2, 2, 3, 4)]

    def test_ambiguous_boxes_without_track_ids_are_an_error(self, tmp_path: Path) -> None:
        annotations = [CocoBox(1, 1.0, 2.0, 3.0, 4.0), CocoBox(1, 9.0, 2.0, 3.0, 4.0)]
        folder = coco_export(tmp_path / "ambiguous", annotations, frames=2)

        with pytest.raises(DatasetException, match="track ids"):
            len(load(reader, folder))
