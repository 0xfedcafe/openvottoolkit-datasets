"""The pieces every reader is built from: boxes, frame files and sequence content."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from vot.dataset import DatasetException
from vot.region import Special
from vot.region.shapes import Rectangle

from builders import HEIGHT, WIDTH, numbered, write_frames, write_text
from vot_datasets import SequenceContent
from vot_datasets.boxes import Box, unknown
from vot_datasets.frames import FileListChannel, folders_where, images_in

FRAMES = [Path("1.jpg"), Path("2.jpg")]


class TestBox:

    @pytest.mark.parametrize("line", ["1,2,3.5,4", "1;2;3.5;4", "1\t2 3.5   4", " 1, 2, 3.5, 4 \n"])
    def test_fields_are_separated_by_commas_semicolons_or_whitespace(self, line: str) -> None:
        assert Box.parse(line) == Box(1, 2, 3.5, 4)

    @pytest.mark.parametrize("line", ["", "1,2,3", "1,2,3,4,5", "1,2,3,wide"])
    def test_line_without_four_numbers_is_an_error(self, line: str) -> None:
        with pytest.raises(DatasetException):
            Box.parse(line)

    def test_box_with_an_extent_is_a_rectangle(self) -> None:
        region = Box(1.5, 2, 3, 4).region()

        assert isinstance(region, Rectangle)
        assert (region.x, region.y, region.width, region.height) == (1.5, 2, 3, 4)

    @pytest.mark.parametrize("box", [
        Box(0, 0, 0, 0),
        Box(1, 2, -3, 4),
        Box(1, 2, 3, 0),
        Box(float("nan"), 2, 3, 4),
        Box(1, 2, float("inf"), 4),
    ])
    def test_box_without_an_extent_is_unknown(self, box: Box) -> None:
        assert isinstance(box.region(), Special)

    def test_file_holds_one_box_per_line(self, tmp_path: Path) -> None:
        write_text(tmp_path / "boxes.txt", "1,2,3,4\n\n5,6,7,8\n")

        assert Box.read_file(tmp_path / "boxes.txt") == [Box(1, 2, 3, 4), Box(5, 6, 7, 8)]


class TestFrameFiles:

    def test_images_are_listed_in_natural_order(self, tmp_path: Path) -> None:
        write_frames(tmp_path, ["frame10.jpg", "frame2.jpg", "Frame1.PNG", ".hidden.jpg"])
        write_text(tmp_path / "notes.txt", "not an image")

        names = [image.name for image in images_in(tmp_path)]

        assert names == ["Frame1.PNG", "frame2.jpg", "frame10.jpg"]

    def test_missing_folder_holds_no_images(self, tmp_path: Path) -> None:
        assert images_in(tmp_path / "missing") == []

    def test_search_stops_at_an_accepted_folder(self, tmp_path: Path) -> None:
        for folder in ("a", "split/b", "split/c/inner", "split/deeper/still/d"):
            (tmp_path / folder).mkdir(parents=True)

        def accept(folder: Path) -> bool:
            return len(folder.name) == 1

        found = [folder.relative_to(tmp_path)
                 for folder in folders_where(tmp_path, accept, depth=2)]

        assert found == [Path("a"), Path("split/b"), Path("split/c")]

    def test_channel_serves_the_files_it_was_given(self, tmp_path: Path) -> None:
        names = ["b.jpg", "a.jpg"]
        write_frames(tmp_path, names)

        channel = FileListChannel([tmp_path / name for name in names])

        assert len(channel) == 2
        assert channel.size == (WIDTH, HEIGHT)
        assert [Path(channel.filename(index)).name for index in range(2)] == names

    def test_channel_converts_frames_to_rgb(self, tmp_path: Path) -> None:
        blue, green, red = 10, 20, 30
        image = np.full((HEIGHT, WIDTH, 3), (blue, green, red), dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / "frame.png"), image)

        frame = FileListChannel([tmp_path / "frame.png"]).frame(0)

        assert frame is not None
        assert frame[0, 0].tolist() == [red, green, blue]

    def test_channel_has_no_frame_out_of_range(self, tmp_path: Path) -> None:
        write_frames(tmp_path, numbered(1))
        channel = FileListChannel(images_in(tmp_path))

        assert channel.frame(1) is None
        assert channel.frame(-1) is None

        with pytest.raises(DatasetException):
            channel.filename(1)

    def test_channel_needs_readable_images(self, tmp_path: Path) -> None:
        write_text(tmp_path / "broken.jpg", "not an image")

        with pytest.raises(DatasetException):
            FileListChannel([])

        with pytest.raises(DatasetException):
            FileListChannel([tmp_path / "broken.jpg"])


class TestSequenceContent:

    def test_complete_content_passes(self) -> None:
        content = SequenceContent.single_object(
            FRAMES, [unknown(), unknown()], {"absent": [True, True]})

        content.check(Path("sequence"))

    def test_sequence_needs_frames(self) -> None:
        content = SequenceContent.single_object([], [])

        with pytest.raises(DatasetException, match="No frames"):
            content.check(Path("sequence"))

    def test_object_has_to_cover_every_frame(self) -> None:
        content = SequenceContent.single_object(FRAMES, [unknown()])

        with pytest.raises(DatasetException, match="Object 'object'"):
            content.check(Path("sequence"))

    def test_tag_has_to_cover_every_frame(self) -> None:
        content = SequenceContent.single_object(
            FRAMES, [unknown(), unknown()], {"absent": [True]})

        with pytest.raises(DatasetException, match="Tag 'absent'"):
            content.check(Path("sequence"))
