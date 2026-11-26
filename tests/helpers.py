"""Assertions on toolkit sequences, using only API shared by the official toolkit and forks."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import pytest
from vot.dataset import Sequence
from vot.region import Special
from vot.region.shapes import Rectangle

from vot_datasets import DatasetReader
from vot_datasets.boxes import UNKNOWN_CODE

#: ``(x, y, width, height)`` of a rectangle region, ``None`` for an unknown region.
BoxOrUnknown = tuple[float, float, float, float] | None

#: For the tests that parse an export; recognising one needs no Datumaro.
needs_datumaro = pytest.mark.skipif(find_spec("datumaro") is None,
                                    reason="Datumaro is not installed")


def load(reader: DatasetReader, path: Path) -> Sequence:
    """Reads ``path``, failing the test if the reader declines it."""
    sequence = reader.read_sequence(path)
    assert sequence is not None, f"{type(reader).__name__} did not recognise {path}"

    return sequence


def frame_names(sequence: Sequence) -> list[str]:
    """The file name of every frame's image, in sequence order."""
    names: list[str] = []

    for index in range(len(sequence)):
        filename = sequence.frame(index).filename()
        assert filename is not None
        names.append(Path(filename).name)

    return names


def boxes(sequence: Sequence, name: str = "object") -> list[BoxOrUnknown]:
    """The region of an object in every frame."""
    result: list[BoxOrUnknown] = []

    for index in range(len(sequence)):
        region = sequence.object(name, index)

        if isinstance(region, Rectangle):
            result.append((region.x, region.y, region.width, region.height))
        else:
            assert isinstance(region, Special), f"unexpected region {region!r}"
            assert int(region.code) == UNKNOWN_CODE
            result.append(None)

    return result


def frame_tags(sequence: Sequence) -> list[list[str]]:
    """The sorted tag names of every frame."""
    return [sorted(sequence.tags(index)) for index in range(len(sequence))]
