"""Frame images on disk: finding them in a folder and serving them to the toolkit."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy.typing as npt
from vot.dataset import Channel, DatasetException

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp"})

_NUMBER = re.compile(r"(\d+)")


def natural_key(name: str) -> tuple[int | str, ...]:
    """Sort key that orders embedded numbers by value (``frame2`` before ``frame10``)."""
    parts = _NUMBER.split(name)

    # Splitting on a captured group puts the numbers at the odd positions.
    return tuple(int(part) if index % 2 else part.lower() for index, part in enumerate(parts))


def _visible(folder: Path) -> list[Path]:
    """Entries of ``folder`` that are not hidden, in natural name order."""
    entries = [entry for entry in folder.iterdir() if not entry.name.startswith(".")]
    return sorted(entries, key=lambda entry: natural_key(entry.name))


def images_in(folder: Path) -> list[Path]:
    """Image files directly inside ``folder``, in natural name order."""
    if not folder.is_dir():
        return []

    return [entry for entry in _visible(folder)
            if entry.suffix.lower() in IMAGE_SUFFIXES and entry.is_file()]


def subfolders(folder: Path) -> list[Path]:
    """Visible folders directly inside ``folder``, in natural name order."""
    return [entry for entry in _visible(folder) if entry.is_dir()]


def folders_where(root: Path, accept: Callable[[Path], bool], depth: int = 1) -> Iterator[Path]:
    """Finds the folders under ``root`` that ``accept`` approves of.

    An accepted folder is not searched further, so a sequence folder is never mistaken
    for a group of sequences.

    :param root: The folder to search; it is not a candidate itself.
    :param accept: Tells whether a folder is one of those looked for.
    :param depth: How many levels below ``root`` to look.

    :returns: The accepted folders, in natural name order.
    """
    for folder in subfolders(root):
        if accept(folder):
            yield folder
        elif depth > 1:
            yield from folders_where(folder, accept, depth - 1)


class FileListChannel(Channel):
    """A channel backed by an explicit, ordered list of image files.

    The toolkit's own file channel needs a numbered ``printf`` pattern; datasets whose
    frames are named differently are served through this class instead.
    """

    def __init__(self, files: Sequence[Path]) -> None:
        """Initializes the channel and reads the frame size from the first image.

        :param files: The image file of every frame, in order.

        :raises DatasetException: If there are no files or the first one is not an image.
        """
        super().__init__()

        if not files:
            raise DatasetException("Empty sequence, no frames found.")

        self._files = [str(file.absolute()) for file in files]

        height, width = self._read(0).shape[:2]
        self._size = (width, height)

    def __len__(self) -> int:
        return len(self._files)

    def frame(self, index: int) -> npt.NDArray[Any] | None:
        """The image of a frame as an RGB array, ``None`` out of range."""
        if not 0 <= index < len(self):
            return None

        return cv2.cvtColor(self._read(index), cv2.COLOR_BGR2RGB)

    def filename(self, index: int) -> str:
        """The absolute path of a frame's image file.

        :raises DatasetException: If the index is out of range.
        """
        if not 0 <= index < len(self):
            raise DatasetException(f"Frame index {index} is out of bounds")

        return self._files[index]

    @property
    def size(self) -> tuple[int, int]:
        """Frame size as ``(width, height)``."""
        return self._size

    def _read(self, index: int) -> npt.NDArray[Any]:
        image = cv2.imread(self._files[index])
        if image is None:
            raise DatasetException(f"Unable to read image {self._files[index]}")

        return image
