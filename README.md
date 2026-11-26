# vot-datasets

**Run the VOT toolkit on public tracking benchmarks and on your own annotations,
without converting anything.**

A plugin for the official [votchallenge/toolkit](https://github.com/votchallenge/toolkit)
and for its fork [0xfedcafe/openvottoolkit](https://github.com/0xfedcafe/openvottoolkit).

The toolkit reads only its own dataset format. This plugin teaches it the layouts that
Anti-UAV, LaSOT and LSOTB-TIR are distributed in, and the exports of CVAT and other
annotation tools. Data is read where it lies: no copies, no conversion scripts, no
changes to the toolkit.

```sh
# into the environment that holds the toolkit
pip install git+https://github.com/0xfedcafe/openvottoolkit-datasets
```

```yaml
# config.yaml of a toolkit workspace
sequences: /data/Anti-UAV410/test
```

That is all: the toolkit picks the matching reader by itself. The same works from
Python with `vot.dataset.load_dataset("/data/LaSOT")`.

## What it reads

| Data | You get |
| --- | --- |
| Anti-UAV300, 410, 600 | infrared frames and boxes; frames without the drone are unknown regions tagged `absent` |
| CST Anti-UAV | the same, plus its frame attributes (`OC`, `OV`, `SV`, `TC`, `DBC`, `CDB`, `FM`) as tags |
| LaSOT | frames and boxes; `full_occlusion` and `out_of_view` as tags |
| LSOTB-TIR, evaluation set | frames and boxes |
| CVAT for video 1.1, MOT, COCO with `track_id` | one sequence per export folder, one object per track, named `<label>_<track id>` |

The exports in the last row are parsed with
[Datumaro](https://github.com/open-edge-platform/datumaro), an optional dependency:

```sh
# Python 3.11+
pip install "vot-datasets[datumaro] @ git+https://github.com/0xfedcafe/openvottoolkit-datasets"
```

## Anti-UAV300 ships videos

The toolkit hands trackers image files, so the videos are decoded to frames once:

```sh
python -m vot_datasets.antiuav extract /data/Anti-UAV300
```

Frames are written losslessly to `<sequence>/IR/` and counted against the label file.
Sequences that already have frames are skipped, so the command can be repeated.

## Limits

- Infrared only for Anti-UAV; the visible-light videos are a different sequence, not a
  second channel.
- Boxes only for the exports; masks and polygons are skipped with a warning.
- An export without track ids is read only if no frame holds two boxes of one label.
- An export with several tracks is a multi-object sequence. For single-object
  experiments keep one track per export, or split the objects with the toolkit's
  transformer.
- Give LaSOT as the dataset root. A single LaSOT sequence is addressed by its frame
  folder, `<sequence>/img`, because the toolkit's legacy reader would claim the
  sequence folder.

## How far it is tested

The Anti-UAV reader was used on all of Anti-UAV300, Anti-UAV410 and CST Anti-UAV and on
the annotated part of Anti-UAV600. The LaSOT, LSOTB-TIR and export readers follow the
layouts of each benchmark's own code (cited in the module docstrings) and are tested on
small synthetic datasets only: before publishing numbers from them, load the real data
once and compare a few boxes with the source files.

The suite passes with votchallenge/toolkit 0.9.0 and with openvottoolkit 0.9.2.

## Adding a reader

A reader is a `DatasetReader` subclass with three methods; the file names of the layout
are fields, so a variant is another instance rather than another class.

```python
@dataclass(frozen=True, kw_only=True)
class MyBenchmarkReader(DatasetReader):
    format: str = "my_benchmark"
    groundtruth: str = "boxes.txt"

    def sequence_folder(self, path: Path) -> Path | None:
        return path if (path / self.groundtruth).is_file() else None

    def find_sequences(self, root: Path) -> list[Path]:
        return [folder for folder in subfolders(root) if self.sequence_folder(folder)]

    def load(self, folder: Path) -> SequenceContent:
        regions = [box.region() for box in Box.read_file(folder / self.groundtruth)]
        return SequenceContent.single_object(images_in(folder), regions)


reader = MyBenchmarkReader()
```

Register `reader.list_sequences` and `reader.read_sequence` in `pyproject.toml` and add
the reader to `tests/test_toolkit_integration.py`, which checks that no reader claims
another reader's data.

## Development

```sh
pip install -e ".[datumaro,test]"
pytest
ruff check .
pyright
```

The toolkit tries readers in an order that depends on Python's hash seed, so run the
suite under a few: `PYTHONHASHSEED=1 pytest`.

## License

GPL-3.0-or-later, the license of the toolkit it extends.
