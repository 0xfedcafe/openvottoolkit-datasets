"""Reader for the evaluation set of the LSOTB-TIR thermal infrared benchmark.

Layout, as used by the benchmark's own toolkit
(``configSeqs.m`` and ``anno/`` in https://github.com/QiaoLiuHit/LSOTB-TIR)::

    <root>/
        sequences/<name>/img/0001.jpg, ...      frames, numbered from 1
        anno/<name>.txt                         one "x,y,w,h" line per frame

The annotations live next to the ``sequences`` folder, not inside each sequence. The
per-sequence attribute flags in ``anno/att`` are not read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .boxes import Box
from .frames import images_in, subfolders
from .reader import DatasetReader, SequenceContent


@dataclass(frozen=True, kw_only=True)
class LSOTBTIRReader(DatasetReader):
    """Reads the sequence folders of an LSOTB-TIR root."""

    format: str = "lsotb_tir"

    sequences: str = "sequences"
    annotations: str = "anno"
    frames: str = "img"

    def annotation_file(self, folder: Path) -> Path:
        """The annotation file of the sequence folder ``<root>/sequences/<name>``."""
        root = folder.parent.parent
        return root / self.annotations / f"{folder.name}.txt"

    def sequence_folder(self, path: Path) -> Path | None:
        is_sequence = (
            path.parent.name == self.sequences
            and (path / self.frames).is_dir()
            and self.annotation_file(path).is_file()
        )
        return path if is_sequence else None

    def find_sequences(self, root: Path) -> list[Path]:
        """The sequences of ``root`` that have both frames and annotations."""
        sequences = root / self.sequences
        if not sequences.is_dir() or not (root / self.annotations).is_dir():
            return []

        return [folder for folder in subfolders(sequences)
                if self.sequence_folder(folder) is not None]

    def load(self, folder: Path) -> SequenceContent:
        frames = images_in(folder / self.frames)
        regions = [box.region() for box in Box.read_file(self.annotation_file(folder))]

        return SequenceContent.single_object(frames, regions)


#: The instance registered with the toolkit.
reader = LSOTBTIRReader()
