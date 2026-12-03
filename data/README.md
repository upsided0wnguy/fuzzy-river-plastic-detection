# Data

This project uses 2,589 images with 20,259 annotated floating-litter boxes (one class) from three
public sites. The images are not stored in git; the annotations and the exact split are.

| Path | What it is | In git |
|---|---|---|
| `source/data/manifests/<site>.json` | annotations: image path, size and boxes (pixels, x1 y1 x2 y2) | yes |
| `source/data/splits.json` | the exact train/val/test split used in the paper | yes |
| `source/data/splits_by_file.csv` | the same split, listed by file name with its recording session | yes |
| `source/data/raw/<site>/` | original images, from `tools/download_data.py` | no |
| `yolo/` | YOLO-format dataset built by step 01 (about 1.5 GB) | no; in the GitHub release |

## Getting the images

**Route A: the release.** Download `dataset_yolo.zip` (or all `dataset_yolo_part*.zip` files)
from the repository's Releases page and extract it into this `data/` folder, giving
`data/yolo/images/...`, `data/yolo/labels/...` and `data/yolo/data.yaml`. Then start the
pipeline at step 02 or 03 (see the main README). The release zips hold the images after step 01:
resized so that the longer side is at most 1,920 px, with boxes converted to YOLO format.

**Route B: the original sources.** Run `python tools/download_data.py`. It downloads the three
archives below (about 2.6 GB), unpacks them into `source/data/raw/` and checks that every image
of the split is there. Step 01 then builds `yolo/`. If the automatic download fails, the top of
`tools/download_data.py` explains how to download the files in a browser and use `--zips`.

| Site | Record | File used | Licence |
|---|---|---|---|
| TUD-GV | [10.5281/zenodo.13730228](https://doi.org/10.5281/zenodo.13730228) | `images.zip` (840 MB) | CC BY 4.0 |
| Oostpoort | [10.5281/zenodo.13730298](https://doi.org/10.5281/zenodo.13730298) | `images.zip` (1.1 GB) | CC BY 4.0 |
| Jakarta | [10.5281/zenodo.3817117](https://doi.org/10.5281/zenodo.3817117) | `riverplasticdetection-3.zip` (624 MB) | GPL-3.0, as stated in the repository README |

## Sites

* **TUD-GV**: semi-controlled experiments with action cameras and a phone over a drainage canal
  on the TU Delft campus (The Green Village), 2021. 1,920 x 1,080 px.
* **Oostpoort**: time-lapse images from action cameras mounted outside the windows of a tower
  over a canal in Delft, 2022. 3,840 x 2,160 and 1,920 x 1,440 px; shrunk to 1,920 px wide in step 01.
* **Jakarta**: cameras on bridges over five waterways in Jakarta, 2018, from the repository of
  van Lieshout et al. (The Ocean Cleanup). 1,920 x 1,080 and 2,560 x 1,440 px.

## How the split was made

Images are grouped by recording session: the experiment number for TUD-GV and Oostpoort, and
camera location plus date for Jakarta. Whole sessions are assigned 70/10/20 to train, validation
and test (seed 0), so frames from one session never appear in two splits. This gives 1,912 / 217 /
460 images (74 / 8 / 18%). The split comes from our earlier cross-site floating-litter project;
`splits.json` also lists three test-only sites (Groningen, Amsterdam, Ho Chi Minh City) that this
project does not use.

## Attribution

The images and annotations remain the work of their creators. When you use them, cite:

* T. Jia, R. de Vries, Z. Kapelan, T. H. M. van Emmerik and R. Taormina, "Detecting floating
  litter in freshwater bodies with semi-supervised deep learning," *Water Research*, vol. 266,
  122405, 2024, doi:10.1016/j.watres.2024.122405. The TUD-GV and Oostpoort records ask for this citation.
* T. Jia, A. J. Vallendar, R. de Vries, Z. Kapelan and R. Taormina, "Advancing deep learning-based
  detection of floating litter using a novel open dataset," *Frontiers in Water*, vol. 5, 1298465,
  2023, doi:10.3389/frwa.2023.1298465 (TUD-GV).
* C. van Lieshout, K. van Oeveren, T. van Emmerik and E. Postma, "Automated river plastic
  monitoring using deep learning and cameras," *Earth and Space Science*, vol. 7, no. 8,
  e2019EA000960, 2020, doi:10.1029/2019EA000960, and the data record doi:10.5281/zenodo.3817117 (Jakarta).

Changes made here: annotations converted to JSON manifests and to YOLO format, images larger
than 1,920 px resized, file names prefixed with the site name.
