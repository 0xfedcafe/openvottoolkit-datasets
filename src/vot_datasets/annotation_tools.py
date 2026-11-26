"""Reader for annotation-tool exports, parsed with Datumaro.

One export folder is one sequence. Three layouts are recognised:

* **CVAT for video 1.1** -- an ``.xml`` file with ``<track>`` elements next to the images.
* **MOT** -- ``gt/gt.txt`` with an ``img1/`` folder (MOT challenge layout).
* **COCO** -- ``annotations/instances_*.json`` with the images, where each annotation
  carries a ``track_id`` attribute (as written by CVAT for a video task).

Every track becomes one object of the sequence, named ``<label>_<track id>``. A frame in
which a track has no box, or in which CVAT marks it as ``outside``, holds an unknown
region for that object. Only bounding boxes are read; other shapes are skipped with a
warning. An export without track ids is accepted when no frame holds two boxes of the
same label, and the label then names the object.

Datumaro is imported only when a sequence's data is needed, so the other readers of this
package work without it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from vot.dataset import DatasetException

from .frames import subfolders
from .reader import DatasetReader, SequenceContent


class ExportLayout(ABC):
    """The layout of an export folder that Datumaro has a parser for."""

    #: The name under which Datumaro knows the format.
    datumaro_format: ClassVar[str]

    @abstractmethod
    def matches(self, folder: Path) -> bool:
        """True if the existing folder ``folder`` is an export in this layout."""


class MOT(ExportLayout):
    """MOT challenge layout: ``gt/gt.txt`` with an ``img1/`` folder."""

    datumaro_format = "mot_seq"

    def matches(self, folder: Path) -> bool:
        return (folder / "gt" / "gt.txt").is_file() and (folder / "img1").is_dir()


class COCO(ExportLayout):
    """COCO instances: ``annotations/instances_*.json`` with the images."""

    datumaro_format = "coco_instances"

    def matches(self, folder: Path) -> bool:
        return any((folder / "annotations").glob("instances_*.json"))


class CVAT(ExportLayout):
    """CVAT for video 1.1: an ``.xml`` annotation dump next to the images."""

    datumaro_format = "cvat"

    def matches(self, folder: Path) -> bool:
        return any(self._is_dump(file) for file in folder.iterdir()
                   if file.suffix.lower() == ".xml")

    @staticmethod
    def _is_dump(file: Path) -> bool:
        """True if the XML file starts like a CVAT annotation dump."""
        try:
            with file.open(encoding="utf-8", errors="ignore") as handle:
                return "<annotations" in handle.read(4096)
        except OSError:
            return False


@dataclass(frozen=True, kw_only=True)
class AnnotationToolReader(DatasetReader):
    """Reads export folders in any of the layouts it is given."""

    #: Recorded only if an export's layout is unknown; see :meth:`metadata`.
    format: str = "annotation_tools"

    #: The first layout that an export folder matches decides how it is parsed.
    layouts: tuple[ExportLayout, ...] = (MOT(), COCO(), CVAT())

    def layout_of(self, folder: Path) -> ExportLayout | None:
        """The layout of the export in ``folder``, or ``None`` if it is not an export."""
        if not folder.is_dir():
            return None

        return next((layout for layout in self.layouts if layout.matches(folder)), None)

    def sequence_folder(self, path: Path) -> Path | None:
        return path if self.layout_of(path) is not None else None

    def find_sequences(self, root: Path) -> list[Path]:
        """``root`` itself if it is an export, otherwise the exports directly inside it."""
        if self.layout_of(root) is not None:
            return [root]

        return [folder for folder in subfolders(root) if self.layout_of(folder) is not None]

    def metadata(self, folder: Path) -> dict[str, Any]:
        """Records the Datumaro format of the export as the format of the sequence."""
        metadata = super().metadata(folder)

        layout = self.layout_of(folder)
        if layout is not None:
            metadata["format"] = layout.datumaro_format

        return metadata

    def load(self, folder: Path) -> SequenceContent:
        layout = self.layout_of(folder)
        if layout is None:
            raise DatasetException(f"{folder} is not an annotation-tool export")

        try:
            from ._datumaro import Export
        except ImportError as error:
            raise DatasetException(
                "Reading annotation-tool exports needs Datumaro: "
                "pip install 'vot-datasets[datumaro]'") from error

        export = Export(folder, layout.datumaro_format)
        return SequenceContent(export.frames(), export.tracks())


#: The instance registered with the toolkit.
reader = AnnotationToolReader()
