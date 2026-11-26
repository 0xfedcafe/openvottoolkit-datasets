"""An export folder as Datumaro parses it. Importing this module needs Datumaro."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from datumaro.components.annotation import AnnotationType, Bbox, LabelCategories
from datumaro.components.dataset import Dataset
from vot import get_logger
from vot.dataset import DatasetException
from vot.region import Region

from .boxes import Box, unknown
from .frames import natural_key

if TYPE_CHECKING:
    from datumaro.components.dataset_base import DatasetItem

#: Sorts items by frame number and, where there is none, by name after the numbered ones.
FrameOrder = tuple[int, int, tuple[int | str, ...]]

#: The label of a box whose label Datumaro does not know.
UNLABELLED = "object"


@dataclass
class Tracks:
    """The regions of every object over the frames of a sequence.

    A frame in which an object was not placed holds an unknown region for it.
    """

    #: The export folder, named in the errors.
    source: Path
    length: int
    regions: dict[str, list[Region]] = field(default_factory=dict)

    _placed: set[tuple[str, int]] = field(default_factory=set, repr=False)

    def place(self, name: str, frame: int, region: Region) -> None:
        """Sets the region of an object in a frame.

        :raises DatasetException: If the object already has a region in that frame.
        """
        if (name, frame) in self._placed:
            raise DatasetException(
                f"Frame {frame} of {self.source} holds several '{name}' boxes that cannot "
                f"be told apart; export with track ids")

        self._placed.add((name, frame))

        if name not in self.regions:
            self.regions[name] = [unknown() for _ in range(self.length)]

        self.regions[name][frame] = region


class Export:
    """An export folder read as one sequence, with one object per track."""

    def __init__(self, folder: Path, datumaro_format: str) -> None:
        """Parses the export.

        :param folder: The export folder.
        :param datumaro_format: The name of the Datumaro format to parse it as.

        :raises DatasetException: If the export holds more than one subset.
        """
        self._folder = folder

        dataset = Dataset.import_from(str(folder), datumaro_format)
        self._items = sorted(dataset, key=self._frame_order)
        self._labels = self._label_names(dataset)

        subsets = sorted({str(item.subset) for item in self._items})
        if len(subsets) > 1:
            raise DatasetException(
                f"{folder} holds several subsets ({', '.join(subsets)}); "
                f"one export is read as one sequence")

    def frames(self) -> list[Path]:
        """The image file of every frame, in frame order.

        :raises DatasetException: If the images were not exported with the annotations.
        """
        files: list[Path] = []
        for item in self._items:
            image = self._existing(getattr(item.media, "path", None))
            if image is None:
                raise DatasetException(
                    f"No image for item '{item.id}' in {self._folder}; "
                    f"export the images with the annotations")

            files.append(image)

        return files

    def tracks(self) -> dict[str, list[Region]]:
        """The regions of every track, by object name.

        :raises DatasetException: If there are no boxes, or boxes that cannot be told apart.
        """
        tracks = Tracks(self._folder, len(self._items))
        skipped = 0

        for frame, item in enumerate(self._items):
            for annotation in item.annotations:
                if not isinstance(annotation, Bbox):
                    skipped += 1
                    continue

                tracks.place(self._object_name(annotation), frame, self._region(annotation))

        if not tracks.regions:
            raise DatasetException(f"No bounding boxes found in {self._folder}")

        if skipped:
            get_logger().warning("Skipped %d annotations that are not bounding boxes in %s",
                                 skipped, self._folder)

        return tracks.regions

    def _object_name(self, box: Bbox) -> str:
        """``<label>_<track id>``, or the label alone for a box without a track id."""
        label = UNLABELLED
        if box.label is not None and box.label < len(self._labels):
            label = self._labels[box.label]

        track = box.attributes.get("track_id")
        return label if track is None else f"{label}_{track}"

    @staticmethod
    def _region(box: Bbox) -> Region:
        """The region of a box, unknown where CVAT marks the track as outside the frame."""
        if box.attributes.get("outside"):
            return unknown()

        return Box(box.x, box.y, box.w, box.h).region()

    @staticmethod
    def _label_names(dataset: Dataset) -> list[str]:
        categories = dataset.categories().get(AnnotationType.label)
        if not isinstance(categories, LabelCategories):
            return []

        # Datumaro types the label list loosely (names or category records), so read both.
        return [str(getattr(label, "name", label)) for label in categories.items]

    @staticmethod
    def _frame_order(item: DatasetItem) -> FrameOrder:
        """Orders items by frame: CVAT's frame number, a numeric item or image id, and
        the item name as the last resort."""
        frame = item.attributes.get("frame")
        if isinstance(frame, int):
            return (0, frame, ())

        name = str(item.id)
        if name.isdigit():
            return (0, int(name), ())

        image_id = item.attributes.get("id")
        if isinstance(image_id, int):
            return (0, image_id, ())

        return (1, 0, natural_key(name))

    @staticmethod
    def _existing(path: str | None) -> Path | None:
        """The image file at ``path``, tolerating a differently cased name (CVAT writes
        ``.PNG`` while the annotations may say ``.png``)."""
        if not path:
            return None

        file = Path(path)
        if file.is_file():
            return file

        if not file.parent.is_dir():
            return None

        return next((candidate for candidate in file.parent.iterdir()
                     if candidate.name.lower() == file.name.lower()), None)
