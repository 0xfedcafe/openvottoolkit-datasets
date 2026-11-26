"""The Anti-UAV reader, on the frame-based releases and on the video-based one."""

from __future__ import annotations

from pathlib import Path

import pytest
from vot.dataset import DatasetException

from builders import (
    ANTIUAV300_SEQUENCE,
    ANTIUAV_SEQUENCE,
    ANTIUAV_SPLIT_SEQUENCE,
    HEIGHT,
    WIDTH,
    antiuav300_sequence,
    antiuav_sequence,
    grey,
    numbered,
    write_frames,
    write_text,
)
from helpers import boxes, frame_names, frame_tags, load
from vot_datasets.antiuav import CHALLENGE, main, reader


class TestFrameBasedReleases:

    def test_lists_sequences_at_root_and_inside_a_split(self, antiuav_root: Path) -> None:
        listed = reader.list_sequences(antiuav_root)

        assert listed == [str(ANTIUAV_SEQUENCE), str(ANTIUAV_SPLIT_SEQUENCE)]

    def test_reads_boxes_and_absent_frames(self, antiuav_root: Path) -> None:
        sequence = load(reader, antiuav_root / ANTIUAV_SEQUENCE)

        assert sequence.name == ANTIUAV_SEQUENCE.name
        assert len(sequence) == 4
        assert sequence.size == (WIDTH, HEIGHT)
        assert sequence.metadata("fps") == 25
        assert boxes(sequence) == [(10.5, 12, 8, 6), (11, 12, 8, 6), None, (13, 12, 8, 6)]
        assert frame_tags(sequence) == [[], [], ["absent"], []]

    def test_frames_are_served_in_name_order(self, antiuav_root: Path) -> None:
        sequence = load(reader, antiuav_root / ANTIUAV_SEQUENCE)

        assert frame_names(sequence) == numbered(4)

        image = sequence.frame(1).image()
        assert image is not None
        assert image.shape == (HEIGHT, WIDTH, 3)
        # JPEG is lossy.
        assert abs(int(image[0, 0, 0]) - grey(1)) <= 2

    def test_zero_box_is_unknown(self, antiuav_root: Path) -> None:
        sequence = load(reader, antiuav_root / ANTIUAV_SPLIT_SEQUENCE)

        assert boxes(sequence) == [(5, 5, 4, 4), None]

    def test_frame_flagged_present_with_a_zero_box_is_absent(self, tmp_path: Path) -> None:
        # Anti-UAV410 has such frames; a tracker cannot be reset on them.
        label = {"exist": [1, 1, 1], "gt_rect": [[1, 2, 3, 4], [0, 0, 0, 0], [2, 2, 3, 4]]}
        folder = antiuav_sequence(tmp_path / "seq", label, frames=3)

        sequence = load(reader, folder)

        assert boxes(sequence) == [(1, 2, 3, 4), None, (2, 2, 3, 4)]
        assert frame_tags(sequence) == [[], ["absent"], []]

    def test_missing_exist_flags_mean_always_present(self, tmp_path: Path) -> None:
        label = {"gt_rect": [[1, 2, 3, 4], [2, 2, 3, 4]]}
        folder = antiuav_sequence(tmp_path / "seq", label, frames=2)

        sequence = load(reader, folder)

        assert boxes(sequence) == [(1, 2, 3, 4), (2, 2, 3, 4)]
        assert frame_tags(sequence) == [[], []]

    def test_cst_label_names_and_frame_attributes(self, tmp_path: Path) -> None:
        # CST Anti-UAV: boxes under "gt", absent frames as zero boxes, a 0/1 list per attribute.
        label = {
            "exist": [1, 0, 1],
            "gt": [[392, 8, 26, 25], [0, 0, 0, 0], [390, 16, 25, 23]],
            "OC": [0, 0, 1],
            "FM": [1, 0, 0],
            "SIZE": [3, 0, 3],
        }
        folder = antiuav_sequence(tmp_path / "building_66", label, frames=3)
        write_text(folder / "gt.txt", "392,8,26,25\n0,0,0,0\n390,16,25,23\n")

        assert reader.list_sequences(tmp_path) == ["building_66"]

        sequence = load(reader, folder)

        assert boxes(sequence) == [(392, 8, 26, 25), None, (390, 16, 25, 23)]
        assert frame_tags(sequence) == [["FM"], ["absent"], ["OC"]]

    @pytest.mark.parametrize("label", [
        pytest.param({"exist": [1], "gt_rect": [[1, 2, 3, 4]]}, id="fewer boxes than frames"),
        pytest.param({"exist": [1], "gt_rect": [[1, 2, 3, 4], [2, 2, 3, 4]]},
                     id="fewer exist flags than boxes"),
        pytest.param({"exist": [1, 1]}, id="no boxes"),
    ])
    def test_inconsistent_label_file_is_an_error(self, tmp_path: Path,
                                                 label: dict[str, object]) -> None:
        folder = antiuav_sequence(tmp_path / "seq", label, frames=2)

        with pytest.raises(DatasetException):
            len(load(reader, folder))

    def test_other_folders_are_not_claimed(self, tmp_path: Path) -> None:
        write_frames(tmp_path / "plain", numbered(1))

        assert reader.list_sequences(tmp_path) is None
        assert reader.read_sequence(tmp_path / "plain") is None
        assert reader.read_sequence(tmp_path / "missing") is None

    def test_needs_no_extraction(self, antiuav_root: Path) -> None:
        assert reader.extract_frames(antiuav_root) == {}


class TestVideoBasedRelease:
    """Anti-UAV300: frames have to be extracted once before a sequence can be read."""

    def test_video_without_frames_says_how_to_extract(self, antiuav300_root: Path) -> None:
        assert reader.list_sequences(antiuav300_root) == [str(ANTIUAV300_SEQUENCE)]

        sequence = load(reader, antiuav300_root / ANTIUAV300_SEQUENCE)

        with pytest.raises(DatasetException, match=r"vot_datasets\.antiuav extract"):
            len(sequence)

    def test_extracted_frames_line_up_with_the_labels(self, antiuav300_root: Path) -> None:
        folder = antiuav300_root / ANTIUAV300_SEQUENCE
        extracted = numbered(5, "{:06d}.png")

        assert reader.extract_frames(antiuav300_root) == {folder: 5}
        assert sorted(file.name for file in (folder / "IR").iterdir()) == extracted

        sequence = load(reader, folder)

        assert len(sequence) == 5
        assert sequence.size == (WIDTH, HEIGHT)
        assert boxes(sequence) == [(5 + index, 6, 10, 8) for index in range(5)]
        assert frame_names(sequence) == extracted

        for index in range(5):
            image = sequence.frame(index).image()
            assert image is not None
            # Video coding is lossy.
            assert abs(int(image[HEIGHT // 2, WIDTH // 2, 0]) - grey(index)) <= 6

    def test_extraction_is_repeatable(self, antiuav300_root: Path) -> None:
        folder = antiuav300_root / ANTIUAV300_SEQUENCE

        assert reader.extract_frames(antiuav300_root) == {folder: 5}
        assert reader.extract_frames(antiuav300_root) == {}
        assert reader.extract_frames(folder, overwrite=True) == {folder: 5}

    def test_video_and_label_length_mismatch_is_an_error(self, tmp_path: Path) -> None:
        folder = antiuav300_sequence(tmp_path / "seq", frames=5, boxes=[[1, 1, 4, 4]] * 4)

        with pytest.raises(DatasetException, match="5 frames"):
            reader.extract_frames(folder)

    def test_frames_extracted_by_another_tool_are_found(self, antiuav300_root: Path) -> None:
        """``vot sequences extract-frames <video> <sequence>/IR`` nests frames in color/."""
        folder = antiuav300_root / ANTIUAV300_SEQUENCE
        write_frames(folder / "IR" / "color", numbered(5, "{:08d}.jpg"))

        assert len(load(reader, folder)) == 5
        assert reader.extract_frames(antiuav300_root) == {}

    def test_earlier_release_file_names(self, tmp_path: Path) -> None:
        folder = antiuav300_sequence(tmp_path / "seq", frames=3, release=CHALLENGE)

        assert reader.extract_frames(folder) == {folder: 3}
        assert sorted(file.name for file in (folder / "infrared").iterdir()) == numbered(
            3, "{:06d}.png")
        assert len(load(reader, folder)) == 3

    def test_nothing_to_extract_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetException):
            reader.extract_frames(tmp_path)

    def test_command_line(self, antiuav300_root: Path,
                          capsys: pytest.CaptureFixture[str]) -> None:
        main(["extract", str(antiuav300_root)])
        assert "5 frames" in capsys.readouterr().out

        main(["extract", str(antiuav300_root)])
        assert "Nothing to extract" in capsys.readouterr().out
