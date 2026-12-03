# Trained detectors

Put `yolov8n_best.pt` and `yolov8s_best.pt` here. They are attached to the repository's
GitHub release (they are not stored in git). Step 02 (`scripts/02_train_detector.py`) also
writes its trained models here.

With these files and the dataset from the release, `python run_pipeline.py --from 3`
reproduces the paper's tables without training.
