"""Reader for the LaSOT single-object tracking benchmark.

Layout::

    <root>/<class>/<class>-<n>/
        img/00000001.jpg, ...           frames, numbered from 1
        groundtruth.txt                 one "x,y,w,h" line per frame
        full_occlusion.txt              one line of comma-separated 0/1 flags, one per frame
        out_of_view.txt                 one line of comma-separated 0/1 flags, one per frame

The two flag files become the per-frame tags ``full_occlusion`` and ``out_of_view``.
Boxes are kept as annotated; a box without a positive extent is read as unknown.

A sequence is addressed by its frame folder, ``<sequence>/img``, not by the sequence
folder. The toolkit offers a folder to every reader in no fixed order, and its own legacy
reader accepts any folder that holds a ``groundtruth.txt``; the frame folder is one that
only this reader recognises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .boxes import Box
from .frames import folders_where, images_in
from .reader import DatasetReader, SequenceContent

_SEPARATOR = re.compile(r"[,\s]+")


@dataclass(frozen=True, kw_only=True)
class LaSOTReader(DatasetReader):
    """Reads LaSOT sequence folders, addressed by their frame folders."""

    format: str = "lasot"

    groundtruth: str = "groundtruth.txt"
    frames: str = "img"
    #: Flag files of a sequence, by the tag they become; each is ``<tag>.txt``.
    flags: tuple[str, ...] = ("full_occlusion", "out_of_view")

    def is_sequence(self, folder: Path) -> bool:
        """True for a folder that holds a groundtruth file and a frame folder."""
        return (folder / self.groundtruth).is_file() and (folder / self.frames).is_dir()

    def sequence_folder(self, path: Path) -> Path | None:
        if path.name == self.frames and self.is_sequence(path.parent):
            return path.parent

        return None

    def find_sequences(self, root: Path) -> list[Path]:
        """The frame folders of the ``<class>/<sequence>`` folders in ``root``, or of
        the sequence folders directly inside it."""
        return [folder / self.frames for folder in folders_where(root, self.is_sequence, depth=2)]

    def load(self, folder: Path) -> SequenceContent:
        frames = images_in(folder / self.frames)
        regions = [box.region() for box in Box.read_file(folder / self.groundtruth)]

        tags: dict[str, list[bool]] = {}
        for name in self.flags:
            file = folder / f"{name}.txt"
            if file.is_file():
                tags[name] = self._read_flags(file, len(regions))

        return SequenceContent.single_object(frames, regions, tags)

    @staticmethod
    def _read_flags(file: Path, length: int) -> list[bool]:
        """Reads ``length`` flags from a flag file; missing trailing flags count as not set."""
        fields = _SEPARATOR.split(file.read_text(encoding="utf-8").strip())

        flags = [field != "0" for field in fields if field][:length]
        return flags + [False] * (length - len(flags))


#: The instance registered with the toolkit.
reader = LaSOTReader()
