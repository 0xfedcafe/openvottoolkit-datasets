"""Reader for the Anti-UAV thermal infrared drone benchmarks (300, 410 and 600) and
CST Anti-UAV, which follows the same layout.

Anti-UAV410 and Anti-UAV600 ship frames, as read by the benchmark's own code
(``datasets/antiuav410.py`` in https://github.com/ZhaoJ9014/Anti-UAV)::

    <root>/[<split>/]<sequence>/
        000001.jpg, 000002.jpg, ...     frames, taken in sorted name order
        IR_label.json                   {"exist": [1, 0, ...], "gt_rect": [[x, y, w, h], ...]}

Anti-UAV300 ships one video per modality instead (``Eval/test.py`` in the same
repository)::

    <root>/[<split>/]<sequence>/
        IR.mp4, IR_label.json           infrared video and its labels
        RGB.mp4, RGB_label.json         visible video and its labels (not read)

The toolkit hands trackers the path of each frame's image file, so a video cannot be
read in place. :meth:`AntiUAVReader.extract_frames`
(``python -m vot_datasets.antiuav extract <root>``) decodes the infrared video once into
``<sequence>/IR/``; after that the sequence reads like the frame-based releases. Frames
extracted by other means are found as well, in the sequence folder, in ``IR/`` or in
``IR/color/``.

CST Anti-UAV (https://github.com/PCwenyue/CST-Anti-UAV) ships frames like Anti-UAV410.
Its ``IR_label.json`` names the boxes ``gt`` instead of ``gt_rect`` and adds one 0/1
list per frame-level attribute (``OC``, ``OV``, ``SV``, ``TC``, ``DBC``, ``CDB``,
``FM``), which are read as tags of the same names.

``exist`` flags whether the drone is in the frame; a frame without it, or with a box of
no extent, is read as an unknown region and tagged ``absent``. Only the infrared
modality is read: the visible video has its own boxes and resolution, so it is a
different sequence, not a second channel of this one.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar

import cv2
from vot.dataset import DatasetException
from vot.region import Region, Special

from .boxes import Box, unknown
from .frames import folders_where, images_in
from .reader import DatasetReader, SequenceContent

#: Extracted frames are written losslessly: the targets are a few pixels across.
EXTRACTED_FRAME = "{:06d}.png"


@dataclass(frozen=True)
class Release:
    """The names a release of the benchmark gives to the infrared data of a sequence."""

    label: str
    video: str
    #: The folder that extracted frames go to.
    frames: str


#: The naming in the benchmark's repository.
REPOSITORY = Release(label="IR_label.json", video="IR.mp4", frames="IR")
#: The naming in its earlier challenge releases.
CHALLENGE = Release(label="infrared.json", video="infrared.mp4", frames="infrared")


@dataclass(frozen=True)
class Label:
    """An infrared label file: a box and a presence flag for every frame."""

    #: ``[x, y, width, height]`` per frame; empty where a release stores no box.
    boxes: list[list[float] | None]
    exist: list[bool]
    #: Everything the file holds, for the per-frame attribute lists of CST Anti-UAV.
    content: dict[str, Any]

    #: The key that holds the boxes: Anti-UAV 300/410/600 first, CST Anti-UAV second.
    BOX_KEYS: ClassVar[tuple[str, ...]] = ("gt_rect", "gt")
    EXIST_KEY: ClassVar[str] = "exist"

    @classmethod
    def read(cls, file: Path) -> Label:
        """Reads a label file; without presence flags the target counts as always present.

        :raises DatasetException: If the file holds no boxes, or not one flag per box.
        """
        content = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(content, dict):
            raise DatasetException(f"Expected a JSON object in {file}")

        boxes = next((content[key] for key in cls.BOX_KEYS if isinstance(content.get(key), list)),
                     None)
        if boxes is None:
            raise DatasetException(f"Missing '{cls.BOX_KEYS[0]}' in {file}")

        exist = content.get(cls.EXIST_KEY)
        if exist is None:
            exist = [True] * len(boxes)

        if len(exist) != len(boxes):
            raise DatasetException(f"{file} has {len(boxes)} boxes but {len(exist)} exist flags")

        return cls(boxes, [bool(flag) for flag in exist], content)

    def regions(self) -> list[Region]:
        """The region of every frame, unknown where the target is absent."""
        pairs = zip(self.exist, self.boxes, strict=True)
        return [self._region(present, box) for present, box in pairs]

    def flags(self, name: str) -> list[bool] | None:
        """The 0/1 list stored under ``name`` as flags, or ``None`` if the file has no
        such list with one entry per frame."""
        values = self.content.get(name)
        if not isinstance(values, list) or len(values) != len(self.boxes):
            return None

        return [bool(value) for value in values]

    @staticmethod
    def _region(present: bool, box: list[float] | None) -> Region:
        # An absent target is stored as an empty list or a zero box, depending on the release.
        if not present or not box or len(box) != 4:
            return unknown()

        x, y, width, height = map(float, box)
        return Box(x, y, width, height).region()


@dataclass(frozen=True)
class InfraredSequence:
    """The infrared modality of one sequence folder."""

    folder: Path
    release: Release

    @property
    def label(self) -> Path:
        return self.folder / self.release.label

    @property
    def video(self) -> Path:
        return self.folder / self.release.video

    @property
    def frame_folder(self) -> Path:
        return self.folder / self.release.frames

    def frames(self) -> list[Path]:
        """The frame images, from the first of the places they are known to be put in."""
        for folder in (self.folder, self.frame_folder, self.frame_folder / "color"):
            images = images_in(folder)
            if images:
                return images

        return []

    def extract_frames(self) -> int:
        """Decodes the video into :attr:`frame_folder`.

        :raises DatasetException: If the video cannot be decoded, or does not hold as
            many frames as the label file has boxes.
        :returns: The number of frames written.
        """
        expected = len(Label.read(self.label).boxes)

        count = self._decode()
        if count != expected:
            raise DatasetException(
                f"{self.video} decoded to {count} frames but {self.release.label} has "
                f"{expected} boxes; the frames were left in {self.frame_folder}")

        return count

    def _decode(self) -> int:
        """Writes every frame of the video and returns how many there were.

        Frames are decoded one after another with OpenCV, the way the benchmark's own
        evaluation reads them, so frame ``i`` lines up with label ``i``.
        """
        capture = cv2.VideoCapture(str(self.video))
        if not capture.isOpened():
            raise DatasetException(f"Unable to open video {self.video}")

        self.frame_folder.mkdir(parents=True, exist_ok=True)

        count = 0
        try:
            while True:
                decoded, image = capture.read()
                if not decoded:
                    return count

                count += 1
                target = self.frame_folder / EXTRACTED_FRAME.format(count)
                if not cv2.imwrite(str(target), image):
                    raise DatasetException(f"Unable to write {target}")
        finally:
            capture.release()


@dataclass(frozen=True, kw_only=True)
class AntiUAVReader(DatasetReader):
    """Reads the infrared modality of Anti-UAV and CST Anti-UAV sequence folders."""

    format: str = "antiuav"
    #: The benchmark was recorded at 25 frames per second.
    fps: float = 25

    #: The namings a sequence folder is checked for, in this order.
    releases: tuple[Release, ...] = (REPOSITORY, CHALLENGE)
    #: Per-frame attributes of CST Anti-UAV, read as tags: occlusion, out of view, scale
    #: variation, thermal crossover, dynamic background clutter, complex dynamic
    #: background, fast motion.
    attributes: tuple[str, ...] = ("OC", "OV", "SV", "TC", "DBC", "CDB", "FM")
    #: The tag of the frames that hold no target.
    absent_tag: str = "absent"

    def infrared(self, folder: Path) -> InfraredSequence | None:
        """The infrared data of ``folder``, or ``None`` if it holds no infrared label file."""
        for release in self.releases:
            if (folder / release.label).is_file():
                return InfraredSequence(folder, release)

        return None

    def sequence_folder(self, path: Path) -> Path | None:
        return path if self.infrared(path) is not None else None

    def find_sequences(self, root: Path) -> list[Path]:
        """The sequence folders in ``root``, directly or one split level down."""
        return list(folders_where(root, lambda folder: self.infrared(folder) is not None, depth=2))

    def load(self, folder: Path) -> SequenceContent:
        sequence = self._require(folder)

        frames = sequence.frames()
        if not frames and sequence.video.is_file():
            raise DatasetException(
                f"{folder} holds a video but no frames. The toolkit gives trackers image files, "
                f"so extract them once with: python -m vot_datasets.antiuav extract {folder}")

        label = Label.read(sequence.label)
        regions = label.regions()

        # Absence follows the region, not the flag: Anti-UAV410 flags frames with a zero
        # box as present, and a tracker must not be reset on one of those.
        tags = {self.absent_tag: [isinstance(region, Special) for region in regions]}

        for name in self.attributes:
            flags = label.flags(name)
            if flags is not None:
                tags[name] = flags

        return SequenceContent.single_object(frames, regions, tags)

    def extract_frames(self, path: str | PathLike[str], overwrite: bool = False) -> dict[Path, int]:
        """Extracts the infrared video of every Anti-UAV300 sequence under ``path`` into
        lossless frames in ``<sequence>/IR/``.

        Sequences that already have frames are left alone unless ``overwrite`` is set, so
        the call can be repeated and is harmless on the frame-based releases.

        :param path: A sequence folder or a dataset root.
        :param overwrite: Extract again even if frames are present.

        :raises DatasetException: If nothing is found, a video cannot be decoded, or a
            video does not hold as many frames as its label file has boxes.
        :returns: The number of frames written, by sequence folder.
        """
        root = Path(path)
        folders = [root] if self.infrared(root) is not None else self.find_sequences(root)
        if not folders:
            raise DatasetException(f"No Anti-UAV sequences found in {root}")

        written: dict[Path, int] = {}
        for folder in folders:
            sequence = self._require(folder)
            if not sequence.video.is_file():
                continue
            if sequence.frames() and not overwrite:
                continue

            written[folder] = sequence.extract_frames()

        return written

    def _require(self, folder: Path) -> InfraredSequence:
        sequence = self.infrared(folder)
        if sequence is None:
            raise DatasetException(f"No infrared label file in {folder}")

        return sequence


#: The instance registered with the toolkit.
reader = AntiUAVReader()


def main(arguments: Sequence[str] | None = None) -> None:
    """Command line entry: ``python -m vot_datasets.antiuav extract <path>``."""
    parser = argparse.ArgumentParser(
        prog="python -m vot_datasets.antiuav",
        description="Prepare Anti-UAV data for the VOT toolkit.")
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser(
        "extract", help="Decode the infrared videos of Anti-UAV300 into frames, once")
    extract.add_argument("path", type=Path, help="A sequence folder or the dataset root")
    extract.add_argument("--overwrite", action="store_true",
                         help="Extract again even if frames exist")

    options = parser.parse_args(arguments)

    written = reader.extract_frames(options.path, overwrite=options.overwrite)
    for folder, count in written.items():
        print(f"{folder}: {count} frames")

    if not written:
        print("Nothing to extract: every sequence already has frames.")


if __name__ == "__main__":
    main()
