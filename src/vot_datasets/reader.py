"""The reader interface: what a dataset layout has to answer for the toolkit to read it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

from vot.dataset import BasedSequence, DatasetException, SequenceData
from vot.region import Region

from .frames import FileListChannel

#: Every sequence has one channel, under the name of the toolkit's default channel.
CHANNEL = "color"
#: The object of a sequence that tracks a single target, as the toolkit names it.
SINGLE_OBJECT = "object"


@dataclass(frozen=True)
class SequenceContent:
    """The frames and annotations of one sequence, as a reader finds them on disk."""

    #: The image file of every frame, in order.
    frames: list[Path]
    #: One region per frame for every object, by object name.
    objects: dict[str, list[Region]]
    #: One flag per frame for every tag, by tag name.
    tags: dict[str, list[bool]] = field(default_factory=dict)

    @classmethod
    def single_object(cls, frames: list[Path], regions: list[Region],
                      tags: dict[str, list[bool]] | None = None) -> SequenceContent:
        """The content of a sequence that tracks one target."""
        return cls(frames, {SINGLE_OBJECT: regions}, tags or {})

    def check(self, source: Path) -> None:
        """Checks that there are frames and that every object and tag covers them all.

        :param source: The sequence folder, named in the error.

        :raises DatasetException: If the content does not make a sequence.
        """
        if not self.frames:
            raise DatasetException(f"No frames found in {source}")

        for name, regions in self.objects.items():
            if len(regions) != len(self.frames):
                raise DatasetException(
                    f"Object '{name}' has {len(regions)} annotations "
                    f"for {len(self.frames)} frames in {source}")

        for name, flags in self.tags.items():
            if len(flags) != len(self.frames):
                raise DatasetException(
                    f"Tag '{name}' has {len(flags)} entries "
                    f"for {len(self.frames)} frames in {source}")


@dataclass(frozen=True, kw_only=True)
class DatasetReader(ABC):
    """A dataset layout that the toolkit can read in place.

    A subclass describes its layout with three methods: :meth:`sequence_folder` tells
    whether a path is a sequence, :meth:`find_sequences` finds the sequences of a
    dataset folder and :meth:`load` reads one. The names of the files and folders of the
    layout are fields, so that a variant of it is read by an instance with other values.

    :meth:`list_sequences` and :meth:`read_sequence` of an instance are what gets
    registered with the toolkit.
    """

    #: Recorded as the ``format`` of the sequences read.
    format: str
    #: Frame rate of the sequences; none of the layouts stores it with the data.
    fps: float = 30

    @abstractmethod
    def sequence_folder(self, path: Path) -> Path | None:
        """Recognises a sequence of this layout.

        :param path: The path under which the toolkit knows the sequence.

        :returns: The folder that holds the sequence, or ``None`` if ``path`` is not a
            sequence of this layout.
        """

    @abstractmethod
    def find_sequences(self, root: Path) -> Iterable[Path]:
        """Finds the sequences of a dataset folder.

        :param root: An existing folder.

        :returns: A path for every sequence, such that :meth:`sequence_folder`
            recognises it; ``root`` itself or paths inside it.
        """

    @abstractmethod
    def load(self, folder: Path) -> SequenceContent:
        """Reads the frame list and the annotations of a sequence.

        :param folder: A folder that :meth:`sequence_folder` returned.

        :raises DatasetException: If the data is incomplete or malformed.
        """

    def list_sequences(self, path: str | PathLike[str]) -> list[str] | None:
        """Lists the sequences of a dataset folder; the toolkit's indexer entry point.

        :param path: The dataset folder.

        :returns: The sequence paths, or ``None`` if the folder holds no data of this
            layout.
        """
        root = Path(path)
        if not root.is_dir():
            return None

        found = [self._listed(sequence, root) for sequence in self.find_sequences(root)]
        return found or None

    def read_sequence(self, path: str | PathLike[str]) -> BasedSequence | None:
        """Reads one sequence; the toolkit's loader entry point.

        The data is loaded when it is first needed.

        :param path: The path of the sequence, as :meth:`list_sequences` gave it.

        :returns: The sequence, or ``None`` if ``path`` is not a sequence of this layout.
        """
        folder = self.sequence_folder(Path(path))
        if folder is None:
            return None

        return BasedSequence(folder.name, self._load, self.metadata(folder))

    def metadata(self, folder: Path) -> dict[str, Any]:
        """The metadata that the toolkit keeps for the sequence in ``folder``."""
        return {
            "name": folder.name,
            "root": str(folder),
            "fps": self.fps,
            "format": self.format,
            "channel.default": CHANNEL,
        }

    @staticmethod
    def _listed(sequence: Path, root: Path) -> str:
        """The path of a sequence the way the toolkit expects it listed.

        The toolkit joins a relative path to the dataset folder. A dataset folder that
        is itself the sequence is listed by its absolute path, which keeps its name.
        """
        if sequence == root:
            return str(root.absolute())

        return str(sequence.relative_to(root))

    def _load(self, metadata: dict[str, Any]) -> SequenceData:
        """The loader of a :class:`BasedSequence`; it also records the frame size and
        the length in the metadata, where the toolkit looks for them."""
        folder = Path(metadata["root"])

        content = self.load(folder)
        content.check(folder)

        channel = FileListChannel(content.frames)
        metadata["width"], metadata["height"] = channel.size
        metadata["length"] = len(channel)

        return SequenceData({CHANNEL: channel}, content.objects, content.tags, {}, len(channel))
