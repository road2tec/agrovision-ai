# Dataset sources and preparation

## Source
**CornWeed Dataset: A dataset for training maize and weed object detectors for agricultural machines**
- Authors: Naeem Iqbal, Christoph Manss, Christian Scholz, Daniel Koenig, Matthias Igelbrink, Arno Ruckelshausen
  (DFKI; University of Applied Sciences Osnabrueck)
- Zenodo record: https://zenodo.org/records/7961764 (DOI 10.5281/zenodo.7961764), published 2023-05-23
- License: **CC-BY-4.0** (attribution required; redistribution permitted)
- Download: `python scripts/download_dataset.py` (resume + MD5 of the full archive `9b409e835b51c0f7b01524dcb1dfeda6`)
- Content: 3,574 hand-labelled field images (YOLO + COCO boxes; 720x1280 and 480x640; Langsenkamp site, recordings
  2021-07-22 / 07-27 / 08-02) + 4,981 unlabelled test images (not used).

## Why this dataset
The paper's own dataset (3,042 UAV images) is **not released**: the official repository contains source code only.
CornWeed is a genuine public maize/weed field detection dataset with box annotations, a compatible two-class definition
and an open license. It is ground-robot imagery (not UAV), so it is a different domain from the paper's.

## Class mapping (verified visually: see results/dataset_check/)
Source `0 = Weeds, 1 = Maize` (data.yaml/README) -> project `0 = corn, 1 = weed`. A third "crop-row" instance mentioned by the
authors did not occur in the labels (0 dropped). No non-corn plant was auto-labelled as weed: weed = the source's "Weeds" class.

## Preparation (`scripts/prepare_dataset.py`)
1. Only labelled frames with an existing label file are used (a missing label is never treated as "no objects").
2. Corrupt images / invalid label lines removed; boxes clipped to the image; degenerate boxes dropped.
3. Frames are consecutive video frames, so a random split would leak. Frames are grouped per recording stream into
   contiguous 60-frame blocks; whole blocks go to train / val / test (~80/10/10), with a 4-frame buffer trimmed from
   held-out blocks. `scripts/validate_dataset.py` re-checks there is no neighbouring-frame leakage and no identical file across splits.
4. Every 3rd frame kept inside a block + dHash near-duplicate removal (2 removed).
5. Converted PNG -> JPEG (quality 95), original resolution kept; letterboxed to 640 at train/inference time.
6. **Augmentation is training-only and online** (Ultralytics: mosaic, scale, translate, rotation +-10 deg, horizontal flip,
   HSV/brightness, small perspective; Albumentations: Gaussian noise, motion blur, brightness/contrast). Val/test are never augmented.

## Result
| split | images | corn boxes | weed boxes |
|---|---|---|---|
| train | 974 | 6,594 | 68,825 |
| val | 108 | 698 | 7,496 |
| test | 85 | 528 | 7,391 |
| total | 1,167 | 7,820 | 83,712 |

Notes: the data are strongly imbalanced (about 10 weed boxes per corn box; dense, very small weeds) and contain no
negative images (every frame has objects). Test split is small (85 images) so test metrics have wide uncertainty.
Integrity: the 7,149 labelled entries were CRC32-verified from a partial download (the unlabelled `testing/` part, unused, was not downloaded).
Full statistics: `dataset_statistics.json`.
