"""Small datasets in each supported layout, written into a folder.

The layouts follow the sources cited in the reader modules. They are synthetic: they
show that a reader handles the documented structure, not that it was run on the full
benchmark.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from vot_datasets.antiuav import REPOSITORY, Release

WIDTH, HEIGHT = 60, 40
VIDEO_FPS = 25

#: The sequences of :func:`antiuav_root`: one in the root, one inside a split folder.
ANTIUAV_SEQUENCE = Path("20190925_101846_1_1")
ANTIUAV_SPLIT_SEQUENCE = Path("test", "20190925_133630_1_2")
#: The sequence of :func:`antiuav300_root`.
ANTIUAV300_SEQUENCE = Path("20190925_111757_1_1")
#: The sequence of :func:`lasot_root`.
LASOT_SEQUENCE = Path("airplane", "airplane-1")
#: The annotated sequence of :func:`lsotb_root`, and the one without an annotation file.
LSOTB_SEQUENCE = Path("sequences", "bird_H_001")
LSOTB_UNANNOTATED = Path("sequences", "not_annotated")


def grey(index: int) -> int:
    """The grey level of frame ``index``; every frame is uniformly grey."""
    return 20 * (index + 1)


def image(index: int) -> npt.NDArray[np.uint8]:
    return np.full((HEIGHT, WIDTH, 3), grey(index), dtype=np.uint8)


def numbered(count: int, pattern: str = "{:06d}.jpg", start: int = 1) -> list[str]:
    """``count`` file names, numbered from ``start``."""
    return [pattern.format(number) for number in range(start, start + count)]


def write_frames(folder: Path, names: Iterable[str]) -> None:
    """Writes one small image per name."""
    folder.mkdir(parents=True, exist_ok=True)

    for index, name in enumerate(names):
        assert cv2.imwrite(str(folder / name), image(index))


def write_text(file: Path, text: str) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")


def write_json(file: Path, content: object) -> None:
    write_text(file, json.dumps(content))


def write_video(file: Path, frames: int) -> None:
    """Writes a short video; skips the test if this OpenCV build cannot encode one."""
    file.parent.mkdir(parents=True, exist_ok=True)

    codec = cv2.VideoWriter.fourcc("m", "p", "4", "v")
    writer = cv2.VideoWriter(str(file), codec, VIDEO_FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4 video")

    for index in range(frames):
        writer.write(image(index))

    writer.release()


def antiuav_sequence(folder: Path, label: Mapping[str, object], frames: int) -> Path:
    """A frame-based Anti-UAV sequence folder with the given label file content."""
    write_frames(folder, numbered(frames))
    write_json(folder / REPOSITORY.label, label)

    return folder


def antiuav_root(root: Path) -> Path:
    first = [[10.5, 12, 8, 6], [11, 12, 8, 6], [], [13, 12, 8, 6]]
    antiuav_sequence(root / ANTIUAV_SEQUENCE, {"exist": [1, 1, 0, 1], "gt_rect": first}, frames=4)

    second = [[5, 5, 4, 4], [0, 0, 0, 0]]
    antiuav_sequence(root / ANTIUAV_SPLIT_SEQUENCE, {"exist": [1, 1], "gt_rect": second}, frames=2)

    return root


def antiuav300_sequence(folder: Path, frames: int = 5,
                        boxes: Sequence[Sequence[float]] | None = None,
                        release: Release = REPOSITORY) -> Path:
    """An Anti-UAV300 sequence folder: a video and its label file, no frames."""
    if boxes is None:
        boxes = [[5 + index, 6, 10, 8] for index in range(frames)]

    write_video(folder / release.video, frames)
    write_json(folder / release.label, {"exist": [1] * len(boxes), "gt_rect": boxes})

    return folder


def antiuav300_root(root: Path) -> Path:
    folder = antiuav300_sequence(root / ANTIUAV300_SEQUENCE)

    # The visible modality sits next to the infrared one and is not read.
    write_json(folder / "RGB_label.json", {"exist": [1], "gt_rect": [[0, 0, 9, 9]]})

    return root


def lasot_sequence(folder: Path, groundtruth: str, frames: int, **flags: str) -> Path:
    """A LaSOT sequence folder; ``flags`` give the content of each ``<name>.txt``."""
    write_frames(folder / "img", numbered(frames, "{:08d}.jpg"))
    write_text(folder / "groundtruth.txt", groundtruth)

    for name, text in flags.items():
        write_text(folder / f"{name}.txt", text)

    return folder


def lasot_root(root: Path) -> Path:
    folder = lasot_sequence(
        root / LASOT_SEQUENCE, "10,20,30,15\n11,20,30,15\n0,0,0,0\n", frames=3,
        full_occlusion="0,0,1\n", out_of_view="0,1,0\n")
    write_text(folder / "nlp.txt", "white airplane landing on ground\n")

    return root


def lsotb_root(root: Path) -> Path:
    name = LSOTB_SEQUENCE.name

    write_frames(root / LSOTB_SEQUENCE / "img", numbered(3, "{:04d}.jpg"))
    write_text(root / "anno" / f"{name}.txt", "7,8,10,5\n8,8,10,5\n9,8,10,5\n")
    write_text(root / "anno" / "att" / f"{name}.txt", "0,0,0,0,1,1,1,1,0,0,0,0,0,0,0,1")

    write_frames(root / LSOTB_UNANNOTATED / "img", numbered(1, "{:04d}.jpg"))

    return root


@dataclass(frozen=True)
class CvatBox:
    """A ``<box>`` of a track in a "CVAT for video 1.1" dump."""

    frame: int
    x: float
    y: float
    width: float
    height: float
    outside: bool = False
    occluded: bool = False

    def xml(self) -> str:
        return (
            f'    <box frame="{self.frame}" outside="{int(self.outside)}" '
            f'occluded="{int(self.occluded)}" keyframe="1" '
            f'xtl="{self.x:.2f}" ytl="{self.y:.2f}" '
            f'xbr="{self.x + self.width:.2f}" ybr="{self.y + self.height:.2f}" z_order="0"></box>\n'
        )


def cvat_export(folder: Path, tracks: Mapping[str, Sequence[CvatBox]], frames: int) -> Path:
    """A "CVAT for video 1.1" dump with one track per label, numbered from 0."""
    write_frames(folder / "images", numbered(frames, "frame_{:06d}.PNG", start=0))

    labels = "".join(
        f"        <label><name>{label}</name><attributes></attributes></label>\n"
        for label in tracks)
    dumped = "".join(
        f'  <track id="{number}" label="{label}" source="manual">\n'
        f'{"".join(box.xml() for box in boxes)}'
        f"  </track>\n"
        for number, (label, boxes) in enumerate(tracks.items()))

    write_text(folder / "annotations.xml", f"""<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta>
    <task>
      <id>7</id><name>clip</name><size>{frames}</size><mode>interpolation</mode><overlap>5</overlap>
      <start_frame>0</start_frame><stop_frame>{frames - 1}</stop_frame><frame_filter></frame_filter>
      <labels>
{labels}      </labels>
      <original_size><width>{WIDTH}</width><height>{HEIGHT}</height></original_size>
    </task>
  </meta>
{dumped}</annotations>
""")

    return folder


def cvat_clip(folder: Path) -> Path:
    """A drone track over four frames and a bird track that leaves the view
    (``outside``) in the third."""
    drone = [CvatBox(frame, 5.5 + frame, 6.25, 10, 8) for frame in range(4)]
    bird = [
        CvatBox(0, 30, 20, 6, 6),
        CvatBox(1, 30, 21, 6, 6, occluded=True),
        CvatBox(2, 30, 21, 6, 6, outside=True),
    ]

    return cvat_export(folder, {"drone": drone, "bird": bird}, frames=4)


def mot_clip(folder: Path) -> Path:
    """MOT challenge layout; a line is frame, track, x, y, w, h, confidence, class,
    visibility."""
    write_frames(folder / "img1", numbered(3))
    write_text(folder / "gt" / "gt.txt", (
        "1,1,5.0,6.0,10.0,8.0,1,1,1.0\n"
        "1,2,30.0,20.0,6.0,6.0,1,2,1.0\n"
        "2,1,6.0,6.0,10.0,8.0,1,1,1.0\n"
        "3,1,7.0,6.0,10.0,8.0,1,1,1.0\n"))
    write_text(folder / "gt" / "labels.txt", "drone\nbird\n")

    return folder


@dataclass(frozen=True)
class CocoBox:
    """An annotation of a COCO instances file; ``image`` counts from 1."""

    image: int
    x: float
    y: float
    width: float
    height: float
    #: Written as the ``track_id`` attribute, the way CVAT does for a video task.
    track: int | None = None

    def json(self, number: int) -> dict[str, object]:
        attributes = {} if self.track is None else {"track_id": self.track}

        return {
            "id": number,
            "image_id": self.image,
            "category_id": 1,
            "bbox": [self.x, self.y, self.width, self.height],
            "area": self.width * self.height,
            "iscrowd": 0,
            "segmentation": [],
            "attributes": attributes,
        }


def coco_export(folder: Path, boxes: Sequence[CocoBox], frames: int) -> Path:
    """COCO instances of a single ``drone`` category."""
    names = numbered(frames)
    write_frames(folder / "images" / "default", names)

    images = [{"id": number, "file_name": name, "width": WIDTH, "height": HEIGHT}
              for number, name in enumerate(names, start=1)]
    annotations = [box.json(number) for number, box in enumerate(boxes, start=1)]

    write_json(folder / "annotations" / "instances_default.json", {
        "licenses": [],
        "info": {},
        "categories": [{"id": 1, "name": "drone", "supercategory": ""}],
        "images": images,
        "annotations": annotations,
    })

    return folder


def coco_clip(folder: Path) -> Path:
    boxes = [CocoBox(image, 4.0 + image, 6.0, 10.0, 8.0, track=4) for image in (1, 2, 3)]

    return coco_export(folder, boxes, frames=3)
