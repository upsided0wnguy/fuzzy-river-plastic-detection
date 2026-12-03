# Fuzzy Confidence Refinement for Floating River Plastic Detection

Course project for **CSE ___: Neural Network and Fuzzy System**, Department of Computer Science and
Engineering, Bangladesh University of Business and Technology (BUBT), Fall 2026.

A YOLOv8 detector proposes candidate boxes of floating litter, and a **Mamdani fuzzy inference
system** with 14 readable rules rescores each box from five cues: detector confidence, specular
glare inside the box, water turbidity, relative box size and colour contrast with the surrounding
water. The membership functions are either set by hand from training-data percentiles (P1) or
tuned on validation data by random search and a (1+1) evolution strategy (P2).

```mermaid
flowchart LR
    A[Camera frame] --> B["YOLOv8<br/>candidates with c ≥ 0.05"]
    B --> C["Cues: glare g, turbidity t,<br/>size s, contrast k"]
    C --> D["Mamdani FIS<br/>14 rules → p"]
    D --> E{"p + 0.001c ≥ τ?"}
    E -->|yes| F[Kept detection]
    V["Validation set"] -. tunes .-> D
    V -. chooses .-> E
```

The paper is in [`paper/`](paper/) ([PDF](paper/Fuzzy_River_Plastic_IEEE_Paper.pdf), IEEE two-column LaTeX source).

## Results

Test set: 460 images with 3,906 litter items from three sites. B1 is YOLOv8 at its default
threshold of 0.25 and B2 is YOLOv8 with a threshold tuned on the validation set. P1 and P2
rescore the same candidates. FPPI is false positives per image. All thresholds were chosen on
the validation set.

| Detector | Method | Threshold | Precision | Recall | F1 | FPPI | AP50 |
|---|---|---|---|---|---|---|---|
| YOLOv8n | B1 | 0.250 | 0.743 | 0.730 | 0.736 | 2.15 | 0.766 |
| YOLOv8n | B2 | 0.274 | 0.762 | 0.712 | 0.736 | 1.88 | 0.766 |
| YOLOv8n | P1 | 0.411 | 0.651 | 0.747 | 0.695 | 3.40 | 0.725 |
| YOLOv8n | P2 | 0.500 | 0.800 | 0.684 | **0.737** | **1.45** | 0.766 |
| YOLOv8s | B1 | 0.250 | 0.728 | 0.800 | 0.762 | 2.53 | 0.798 |
| YOLOv8s | B2 | 0.395 | 0.817 | 0.725 | 0.768 | **1.38** | 0.798 |
| YOLOv8s | P1 | 0.478 | 0.756 | 0.736 | 0.746 | 2.02 | 0.770 |
| YOLOv8s | P2 | 0.500 | 0.806 | 0.740 | **0.772** | 1.51 | 0.775 |

What the experiment shows:

* **Hand-designed membership functions (P1) made detection worse** for both detectors. Their
  rescue rules promoted low-confidence boxes in murky water, and most of those were false.
* **Tuned membership functions (P2) matched the tuned threshold (B2) in F1.** With YOLOv8n they
  cut false positives per image by 23% overall and by 37% on glare-dominated images, where F1
  rose from 0.675 to 0.736. F1 also rose at the two Delft canal sites (TUD-GV 0.857 to 0.880,
  Oostpoort 0.652 to 0.701) but fell in Jakarta (0.684 to 0.670). With YOLOv8s the gains
  disappeared.
* **The tuned rules effectively switched off the glare and turbidity cues** and acted as a
  size-aware threshold that rejects small boxes of medium confidence. The glare cue also fires
  on white plastic, and an image-level turbidity value cannot separate boxes within one image.
* AP50 did not improve, so P2 changes which boxes are kept rather than ranking them better.
  Each detector was trained once, so differences below about 0.01 F1 are ties.

![Change of P1 and P2 relative to B2](paper/figures/fig_delta_vs_b2.png)

Every table and figure of the run is in [`results/`](results/): `results/summary.md` has all
subsets, `results/<model>/ablation.md` the ablation, `fuzzy_system_P1.md` and
`fuzzy_system_P2.md` the full membership functions and rules, and `figures/` the plots.

## Repository layout

```
├── fuzzyplastic/          # library: features, Mamdani FIS, metrics, evaluation
├── scripts/               # pipeline steps 00-09 (see the table below)
├── tools/
│   ├── download_data.py   # downloads the source images from Zenodo
│   └── package_release.py # packs the dataset and weights for a GitHub release
├── tests/                 # FIS vs scikit-fuzzy, metric tests
├── data/
│   ├── README.md          # sources, licences, how to get the data
│   └── source/data/       # annotations (manifests) and the exact train/val/test split
├── results/               # outputs of the run reported in the paper
├── paper/                 # IEEE paper: LaTeX source, figures, PDF
├── docs/                  # project proposal, publishing guide
├── weights/               # put the trained detectors here (from the release)
├── config.yaml            # main experiment settings
├── config_demo.yaml       # small synthetic smoke test
└── run_pipeline.py        # runs steps 01-09 in order (run_all.bat on Windows)
```

## Getting started

### 1. Install

```bash
git clone https://github.com/upsided0wnguy/fuzzy-river-plastic-detection.git
cd fuzzy-river-plastic-detection
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on Linux/macOS
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU build; see pytorch.org
pip install -r requirements.txt
```

RTX 50-series GPUs need a PyTorch build for CUDA 12.8 or newer. Check with
`python -c "import torch; print(torch.cuda.is_available())"`.

### 2. Get the data

Choose one route (details in [`data/README.md`](data/README.md)):

* **A. Ready-made dataset (fastest).** Download `dataset_yolo*.zip` from this repository's
  [Releases](../../releases) page and extract it into `data/`, so that `data/yolo/data.yaml`
  exists. Put `yolov8n_best.pt` and `yolov8s_best.pt` from the same release into `weights/`.
* **B. From the original sources.** `python tools/download_data.py` downloads the images
  (about 2.6 GB) from Zenodo; the annotations and the split are already in this repository.

### 3. Run

| Goal | Data route | Command |
|---|---|---|
| Reproduce the paper's tables without training | A, with weights | `python run_pipeline.py --from 3` |
| Train the detectors again and run everything | A | `python run_pipeline.py --from 2` |
| Everything, starting from the original images | B | `python run_pipeline.py` |
| Quick check that the code runs (synthetic data) | none | `python run_pipeline.py --config config_demo.yaml --demo` |

On Windows, `run_all.bat` and `run_demo.bat` do the same. A retrained detector gives slightly
different numbers, because GPU training is not bit-for-bit repeatable.

| Step | Script | Output |
|---|---|---|
| 01 | `scripts/01_prepare_dataset.py` | `data/yolo/` with the paper's split |
| 02 | `scripts/02_train_detector.py` | `weights/<model>_best.pt` |
| 03 | `scripts/03_extract_detections.py` | candidate boxes and the five cues |
| 04 | `scripts/04_tag_conditions.py` | Normal / Glare / Turbid tags, contact sheets |
| 05 | `scripts/05_init_membership.py` | P1 membership functions |
| 06 | `scripts/06_tune_membership.py` | P2 membership functions (random search + (1+1)-ES) |
| 07 | `scripts/07_evaluate.py` | `results_test.md/.csv`, `summary.md` |
| 08 | `scripts/08_ablation.py` | `ablation.md/.csv` |
| 09 | `scripts/09_visualize.py` | figures |

New runs write to `outputs/`, so the paper's results in `results/` stay untouched. The rules
live in `RULES` in `fuzzyplastic/fuzzy_system.py`; after editing them, re-run from step 05.
Check the fuzzy engine with `python tests/test_fuzzy_vs_skfuzzy.py`.

## Data and licences

| Site | Images (train / val / test) | Boxes | Source | Licence |
|---|---|---|---|---|
| TUD-GV (Delft) | 1,139 / 117 / 245 | 8,181 | [doi:10.5281/zenodo.13730228](https://doi.org/10.5281/zenodo.13730228) | CC BY 4.0 |
| Oostpoort (Delft) | 409 / 40 / 113 | 1,014 | [doi:10.5281/zenodo.13730298](https://doi.org/10.5281/zenodo.13730298) | CC BY 4.0 |
| Jakarta | 364 / 60 / 102 | 11,064 | [doi:10.5281/zenodo.3817117](https://doi.org/10.5281/zenodo.3817117) | GPL-3.0 (repository README) |

The images and annotations belong to their creators and keep their original licences; the
licence of this repository covers only our code. If you use the data, cite the original works
(see [`data/README.md`](data/README.md)).

## Citation

```bibtex
@misc{fuzzyriverplastic2026,
  title  = {Fuzzy Confidence Refinement for Floating River Plastic Detection Under Glare and Turbid Water},
  author = {Mohaimin, Nabil and Rahman, Md. Ashiqur and Sadia, Mst. and Nabila, Nusrat Jahan and Lorin, Shajnin Akter},
  year   = {2026},
  note   = {Course project, Department of CSE, Bangladesh University of Business and Technology}
}
```

## Team

Nabil Mohaimin, Md. Ashiqur Rahman, Mst. Sadia, Nusrat Jahan Nabila and Shajnin Akter Lorin
(Intake 51, Section 05). Course teacher: Saddaduzzaman, Assistant Professor, Department of CSE, BUBT.

## License

Code: [MIT](LICENSE). Datasets: their original licences (see above). Paper and proposal:
© the authors.
