"""Bounding boxes as the benchmarks write them, and the toolkit regions they become."""

from __future__ import annotations

import math
import re
from dataclasses import astuple, dataclass
from pathlib import Path

from vot.dataset import DatasetException
from vot.region import Region, Special
from vot.region.shapes import Rectangle

#: ``Special`` code of a frame that holds no region (target absent or not annotated).
UNKNOWN_CODE = 0

_SEPARATOR = re.compile(r"[,;\s]+")


def unknown() -> Region:
    """The region of a frame in which the object has no annotation."""
    return Special(UNKNOWN_CODE)


@dataclass(frozen=True, slots=True)
class Box:
    """An axis-aligned box given by its top left corner and its extent."""

    x: float
    y: float
    width: float
    height: float

    @classmethod
    def parse(cls, line: str) -> Box:
        """Parses an ``x, y, width, height`` line; the fields may be separated by
        commas, semicolons or whitespace.

        :raises DatasetException: If the line does not hold four numbers.
        """
        fields = [field for field in _SEPARATOR.split(line.strip()) if field]
        if len(fields) != 4:
            raise DatasetException(f"Expected four values in annotation line '{line.strip()}'")

        try:
            x, y, width, height = map(float, fields)
        except ValueError:
            raise DatasetException(f"Malformed annotation line '{line.strip()}'") from None

        return cls(x, y, width, height)

    @classmethod
    def read_file(cls, file: Path) -> list[Box]:
        """Reads a text file with one box per line; empty lines are skipped."""
        lines = file.read_text(encoding="utf-8").splitlines()
        return [cls.parse(line) for line in lines if line.strip()]

    @property
    def has_extent(self) -> bool:
        """True for a box of finite coordinates and positive width and height."""
        return all(map(math.isfinite, astuple(self))) and self.width > 0 and self.height > 0

    def region(self) -> Region:
        """The box as a rectangle region, or unknown if it has no extent."""
        if not self.has_extent:
            return unknown()

        return Rectangle(self.x, self.y, self.width, self.height)
