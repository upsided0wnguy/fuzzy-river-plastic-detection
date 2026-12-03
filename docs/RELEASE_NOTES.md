Dataset, trained detectors and the results reported in the paper.

**Files**

* `dataset_yolo.zip` (or `dataset_yolo_part*.zip`): 2,589 images (1,912 train / 217 val / 460 test) with 20,259 floating-litter boxes in YOLO format, as built by step 01 (images resized to at most 1,920 px). Extract into the repository's `data/` folder so that `data/yolo/data.yaml` exists.
* `yolov8n_best.pt`, `yolov8s_best.pt`: the trained detectors used in the paper. Put them in `weights/`, then run `python run_pipeline.py --from 3`.
* `SHA256SUMS.txt`: checksums of the files above.

**Data licences and attribution**

* TUD-GV and Oostpoort: CC BY 4.0, doi:10.5281/zenodo.13730228 and doi:10.5281/zenodo.13730298. Please cite Jia et al. (2024), *Water Research* 266, 122405.
* Jakarta: from the repository of van Lieshout et al. (2020, *Earth and Space Science* 7(8), e2019EA000960), doi:10.5281/zenodo.3817117, GPL-3.0 as stated in its README.
* Changes: images resized, annotations converted to YOLO format, file names prefixed with the site name.
