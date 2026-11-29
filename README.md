# Nucleus Segmentation and Counting on the 2018 Data Science Bowl Dataset

**How reliably can an instance-segmentation model detect and count cell nuclei across different microscope images?**

This project tests that question on the [2018 Data Science Bowl](https://www.kaggle.com/c/data-science-bowl-2018) (DSB 2018) nuclei images. It builds a classical image-processing baseline, fine-tunes two YOLOv8 segmentation models, scores all of them against the original per-nucleus annotations, and then inspects where the best model goes wrong.

On 101 held-out test images, the fine-tuned YOLOv8n-seg model reached a detection F1 of 0.843 (baseline: 0.621) and was off by 6.3 nuclei per image on average (baseline: 11.2). The error analysis matters as much as the headline numbers: a few dense images account for many of the worst errors, and a prediction can overlap the right pixels while still getting individual nuclei wrong.

> **Scope.** The task is *nucleus* segmentation: finding the nucleus of each cell, not the whole cell. This is a portfolio project, not a medical or clinical tool. The train/validation/test split is made at the image level, so the results do not show how the model would perform on entirely new experiments (see [Limitations](#limitations)).

## Key results

Held-out **test set** (101 images). YOLOv8n used a confidence threshold of 0.25, chosen on validation data.

| Method | Mean pixel Dice | Detection precision | Detection recall | Detection F1 | Count MAE |
|---|---:|---:|---:|---:|---:|
| Image-processing baseline | 0.731 | 0.673 | 0.577 | 0.621 | 11.218 |
| **YOLOv8n-seg (fine-tuned)** | **0.901** | **0.818** | **0.869** | **0.843** | **6.307** |

- **Count MAE** is the mean absolute difference between predicted and annotated nuclei counts per image (lower is better). YOLOv8n's is about 44% lower than the baseline's. For scale, a test image has roughly 47 annotated nuclei on average.
- **Detection precision, recall and F1** come from a one-to-one instance match at IoU ≥ 0.5, pooled over all test images.
- **Mean pixel Dice** is computed per image on the union of all nuclei and then averaged. It measures foreground overlap, not whether individual nuclei were separated or counted correctly, and it is not accuracy. See [How results are measured](#how-results-are-measured).

Read these numbers with three caveats:

- The test set was inspected during error analysis. Any further tuning based on it would weaken its independence.
- The baseline is a single fixed configuration that assumes bright nuclei on a dark background. It is a reference point, not a tuned classical pipeline.
- The split is by image, not by experiment (see [Limitations](#limitations)).

![Original image, nucleus annotations, and YOLOv8n predictions](prediction_example.png)

*Example validation image showing the original image, annotated nuclei, and YOLOv8n predictions.*

## Why this is hard

- **Touching nuclei.** A foreground mask cannot say how many nuclei a blob contains. Counting requires splitting touching objects into separate instances.
- **Varied appearance.** The dataset covers many experiments with different stains, magnifications and image styles ([Caicedo et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6919559/)). The notebook's own error analysis includes dim grayscale images with bright nuclei and purple-stained images with darker nuclei.
- **Density.** Images range from a handful of nuclei to hundreds; one training image has 369 annotated nuclei.
- **Metric choice.** Good pixel overlap does not guarantee a good count (see below).

## Dataset and split

The data is the labeled `stage1_train` set of the 2018 Data Science Bowl: **670 images**, each with a separate mask file for every annotated nucleus. The dataset paper calls these annotations "target masks" rather than ground truth. The full challenge dataset described in the paper is larger; this project uses only these 670 images.

| Split | Images | YOLO polygon labels |
|---|---:|---:|
| Train | 468 | 20,285 |
| Validation | 101 | 4,405 |
| Test | 101 | 4,752 |
| Total | 670 | 29,442 |

- The split is made **at the image level** with scikit-learn's `train_test_split` and a fixed seed of 42: 15% for test first, then 15% of the full dataset for validation. The notebook asserts that no image appears in two splits and saves the IDs to `split_ids.json`.
- An image-level split can put related images from the same experiment into different splits, so test performance may be optimistic for genuinely new experiments.
- The dataset is **not included** in this repository. Obtain it from the [Kaggle competition page](https://www.kaggle.com/c/data-science-bowl-2018) and follow Kaggle's access requirements and the dataset's terms.

**Mask-to-polygon conversion (an approximation).** YOLO segmentation expects one polygon per object, so each nucleus mask is converted with OpenCV `findContours`. The conversion keeps only the largest external contour and cannot represent holes. Its report over all 670 images (about 29,461 masks):

| Conversion outcome | Masks |
|---|---:|
| Holes dropped | 425 (about 1.4%) |
| More than one component (largest kept) | 11 |
| Empty or degenerate polygon (skipped) | 19 |

The 19 skipped masks are missing from the training labels (and from the polygon counts above) but remain in the original-mask ground truth used for evaluation. The one exception is Ultralytics' built-in validation metrics, which use the converted polygons.

## Workflow

Everything lives in `cell_segmentation.ipynb`.

1. **Exploration.** Load an image and its per-nucleus masks, combine them into a foreground mask and a labeled instance image, and overlay them.
2. **Split.** Create the 468/101/101 image-level split and save `split_ids.json`.
3. **Baseline.** Grayscale conversion, Gaussian smoothing (sigma 1), global Otsu threshold (nuclei assumed bright), hole filling, removal of components under 20 pixels, Euclidean distance transform, peak detection (minimum distance 5) for markers, and watershed on the negative distance map. The predicted count is the number of watershed regions. One fixed configuration was used throughout.
4. **Mask conversion.** Write a YOLO-format dataset (`yolo_nuclei/`, RGB PNG images and polygon labels, one class: `nucleus`) plus a `data.yaml`.
5. **Training.** Fine-tune pretrained `yolov8n-seg.pt`, after a 3-epoch smoke test that confirmed GPU training worked. Then train `yolov8s-seg.pt` for comparison. Both runs used 50 epochs, image size 640, batch size 4, seed 42 and otherwise Ultralytics defaults (recorded in each run's `args.yaml`). On the original machine each run took about 0.24 hours.
6. **Evaluation.** Score every method against the original masks at the original image resolution (see below). Choose the confidence threshold on validation data, then evaluate once on test.
7. **Error analysis.** Rank images by count error and by unmatched annotations and predictions, overlay matched and unmatched instances, and flag possible merged nuclei with a coverage heuristic.

**Environment used** (not a requirement): Jupyter in WSL, Python 3.10.12, Ultralytics 8.4.21, PyTorch 2.10.0 (CUDA 12.8 build), and an NVIDIA GeForce RTX 5060 Laptop GPU.

## How results are measured

- **Predictions.** YOLO models run at image size 640 with `retina_masks=True` (masks at the original image size), `max_det=1000` and masks binarized at 0.5. Baseline regions are treated as one mask each.
- **One-to-one matching.** Every annotated nucleus is compared with every predicted nucleus by IoU. Pairs with IoU ≥ 0.5 are candidates, and the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) picks matches so each annotation and each prediction is used at most once, maximizing the number of matches first and their IoU second.
- **TP / FP / FN.** Matched pairs are true positives. Unmatched predictions are false positives and unmatched annotations are false negatives. Precision, recall and F1 are computed from totals pooled over all images. These labels are the matching rule's verdicts: a poorly overlapping prediction counts as both a false positive and a false negative even if it targets a real nucleus.
- **Mean pixel Dice.** Per image, Dice between the union of all annotated nuclei and the union of all predictions, averaged over images. Instance identity is ignored.
- **Count MAE.** Mean over images of |predicted count − annotated count|.

**Why Dice alone is not enough.** If two touching nuclei are predicted as one blob, the pixels overlap almost perfectly, but the count is off and neither nucleus is likely to match at IoU 0.5. The notebook shows this in practice. One validation image scored a baseline pixel Dice of 0.867 while 55 of its 125 annotated nuclei were unmatched. Pixel overlap and per-nucleus matching measure different things.

**Confidence threshold (validation set, YOLOv8n).** The notebook fixes 0.25 for later evaluations. Of the four thresholds tried, it has the lowest count MAE and the smallest mean count bias. Higher thresholds trade recall for precision:

| Confidence | Count MAE | Mean pixel Dice | Precision | Recall | F1 | Mean count bias |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 14.129 | 0.900 | 0.678 | 0.886 | 0.768 | +13.317 |
| **0.25** | **5.475** | 0.900 | 0.802 | 0.864 | 0.831 | +3.376 |
| 0.40 | 5.574 | 0.892 | 0.906 | 0.826 | 0.864 | −3.851 |
| 0.60 | 13.465 | 0.806 | 0.963 | 0.673 | 0.792 | −13.129 |

Count bias is mean (predicted − annotated) per image, so positive means overcounting.

## YOLOv8n vs. YOLOv8s (validation set)

These are **validation** results, not test results. Both models were evaluated at confidence 0.25 on the 101 validation images. YOLOv8s was not evaluated on the test set.

| Model | Mean pixel Dice | Detection precision | Detection recall | Detection F1 | Count MAE |
|---|---:|---:|---:|---:|---:|
| YOLOv8n-seg (3.3M parameters) | 0.900 | 0.802 | **0.864** | 0.831 | **5.475** |
| YOLOv8s-seg (11.8M parameters) | 0.897 | **0.815** | 0.854 | **0.834** | 5.851 |

The two models trade places. YOLOv8n has the lower count error and slightly higher recall; YOLOv8s has slightly higher precision and F1. On per-image count error, YOLOv8n was better on 37 images, YOLOv8s on 33, and they tied on 31. Ultralytics' own validation metrics (computed on the converted polygon labels) are similarly close: mask mAP50 of 0.858 for the n model vs. 0.860 for the s model, and mask mAP50-95 of 0.504 vs. 0.522.

The differences are modest and come from one training run per model. The threshold was also chosen using YOLOv8n and applied unchanged to YOLOv8s, and the validation set was used for Ultralytics' checkpoint selection. This comparison does not show that the larger model is worse, or that it is better.

## Findings and failure analysis

**The learned model beats the baseline on every test metric.** The biggest gains are in recall (0.577 to 0.869) and count error (11.2 to 6.3), with precision also higher (0.673 to 0.818).

**The gain is not uniform.** On validation images, YOLOv8n's largest improvements came where the baseline failed outright (count error 185 to 7, 53 to 2, 44 to 1). But the baseline had the lower count error on some images. In the five largest such cases, the baseline's error was 1–6 nuclei and YOLOv8n's was 24–33. The cause was not investigated.

**Baseline failures are partly about fixed assumptions.** In the lowest-Dice validation image (a purple-stained image with nuclei darker than the background), the baseline appears to label the light background as foreground, which is consistent with its fixed bright-nuclei setting. In a dim grayscale image with 196 annotated nuclei, it segmented a large contiguous region and predicted 11 nuclei. Both observations come from the notebook's figures for individual images, not from a systematic study.

**YOLOv8n's largest errors on the test set** (selected from the notebook's lists of largest errors; ID prefixes shown):

| Image | Annotated | Predicted | Unmatched predictions | Unmatched annotations | Pixel Dice |
|---|---:|---:|---:|---:|---:|
| `4e07a653352b` | 136 | 75 | 30 | 91 | 0.768 |
| `c395870ad9f5` | 114 | 71 | 10 | 53 | 0.811 |
| `3a3fee427e6e` | 56 | 89 | 35 | 2 | 0.856 |
| `f29fd9c52e04` | 199 | 210 | 147 | 136 | 0.645 |

- **Both directions occur.** `c395870ad9f5` is undercounted, while `3a3fee427e6e` is overcounted with few missed annotations.
- **Count error can hide instance errors.** `f29fd9c52e04` has a count error of only 11, yet 147 predictions and 136 annotations are unmatched. A low count error does not mean the nuclei were found one by one.
- **`4e07a653352b` is the worst count error and a hard example, not typical performance.** 45 instances matched. The coverage heuristic (a prediction covering at least 25% of two or more annotations) flagged 30 predictions as possible merges. These are possible merges, not confirmed ones, and the notebook does not establish why the other annotations went unmatched. Unmatched does not necessarily mean missed or spurious: poor boundary overlap also prevents a match.

![YOLOv8n error analysis showing matched, unmatched, and possible merged nuclei](error_analysis.png)

*Error analysis on a difficult test image. Possible merges are flagged by a coverage heuristic and require visual confirmation.*

## Reproducing the project

The notebook is **not turnkey**. It contains machine-specific paths and was run across several kernel sessions, so it has not been verified as a clean top-to-bottom run.

### What you need

| Item | Role | How to get it |
|---|---|---|
| `cell_segmentation.ipynb` | All code | This repository |
| `stage1_train/` | Original images and per-nucleus masks | Download from [Kaggle](https://www.kaggle.com/c/data-science-bowl-2018) under its access terms |
| `split_ids.json` | Exact train/val/test image IDs | Included in this repository.; otherwise the notebook regenerates it (seed 42) |
| `yolo_nuclei/` and `data.yaml` | Generated YOLO-format dataset | Generated by the notebook; not redistributed here (it contains converted copies of dataset images) |
| `yolov8n-seg.pt`, `yolov8s-seg.pt` | **Pretrained** Ultralytics weights (not trained by this project) | Downloaded automatically by Ultralytics on first use |
| `runs/yolov8n_seg/weights/best.pt` | **Fine-tuned** YOLOv8n checkpoint behind the test results | Produced by training; no download link is provided |

TODO: update this table to match what is actually committed.

### Setup

The notebook installs packages with `%pip` cells and the repository has no requirements file. This command is assembled from the notebook's imports (scikit-learn, pandas and Jupyter are inferred from the imports, and their versions were not recorded):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ultralytics opencv-python-headless pyyaml scipy scikit-image scikit-learn pandas matplotlib jupyter
```

Versions in the original run: Ultralytics 8.4.21, PyTorch 2.10.0+cu128, NumPy 2.2.6, SciPy 1.15.3, scikit-image 0.25.2, OpenCV (headless) 4.13.0.92, Pillow 12.1.1, Matplotlib 3.10.8. For GPU training, install a PyTorch build that matches your CUDA setup.

### Edit before running

| What | Where | Change to |
|---|---|---|
| `data_dir` (hard-coded `/mnt/d/...` WSL path) | Several cells | Your `stage1_train` folder |
| `project_dir` (hard-coded `/mnt/d/...` WSL path) | Training and evaluation cells | This project folder |
| `device=0` | Training and inference cells | Your GPU index, or `"cpu"` if you have no CUDA GPU (expect much slower training) |

Also:

- **Launch Jupyter from the project folder** (`jupyter notebook cell_segmentation.ipynb`). The notebook writes `split_ids.json` and `yolo_nuclei/` to the working directory and later looks for them under `project_dir`.
- **Stale conversion outputs.** The conversion cell raises `FileExistsError` if `yolo_nuclei/` already exists. Delete or rename it to regenerate.
- **Regenerate `data.yaml`** with the notebook's dataset-config cell. It stores an absolute path, so a file from another machine will not work.
- **Existing training runs.** If `runs/yolov8n_seg` or `runs/yolov8s_seg` already exist, Ultralytics typically saves a new run in a numbered folder, while later cells still point to the original folder names.

### Run order

Run the notebook in order: exploration, split, baseline, mask conversion, dataset config, training (YOLOv8n), validation and confidence sweep, test evaluation, error analysis, then YOLOv8s training and comparison. Training uses a fixed seed with deterministic mode on, but results may not match the reported numbers exactly across different hardware or library versions.

### Using a trained checkpoint

This snippet uses the same prediction settings as the notebook's evaluation. Replace the placeholder paths and `device` as needed.

```python
from ultralytics import YOLO

model = YOLO("runs/yolov8n_seg/weights/best.pt")  # your fine-tuned checkpoint
result = model.predict(
    source="path/to/image.png",
    conf=0.25,
    imgsz=640,
    device=0,            # or "cpu"
    retina_masks=True,
    max_det=1000,
)[0]
print("Predicted nuclei:", 0 if result.masks is None else len(result.masks))
```

## Limitations

- **No cross-experiment evidence.** The split is by image, so related images may sit in different splits.
- **Single runs.** Each model was trained once with one seed, and no confidence intervals are reported. Per-image error varies widely across 101 test images.
- **Reused data.** The validation set drove checkpoint selection and the confidence threshold, so validation numbers are optimistic. The test set was viewed during error analysis, so further tuning on it would not be independent.
- **Weak baseline by design.** One fixed configuration with a bright-nuclei assumption, no per-image-type tuning. The comparison shows a fixed classical pipeline against a learned model, not the limit of classical methods.
- **Approximate training labels.** Holes are dropped, multi-part masks reduced to their largest component, and 19 masks skipped.
- **Metric scope.** Matching uses a single IoU threshold (0.5). Count MAE is absolute and not normalized by density. Results are not broken down by image type or experiment.
- **Not diagnostic.** This is nucleus segmentation on a public benchmark, not a clinical or whole-cell analysis tool.

## Future work

- Evaluate on experiment-level or image-group-level splits (this needs a way to group images by experiment; check what metadata the dataset provides).
- Report results per image type, and add relative count error.
- Build a stronger classical baseline (per-image polarity, adaptive thresholds).
- Train with multiple seeds and report spread; tune the confidence threshold per model.
- Visually review the flagged possible merges and unmatched instances to separate genuine misses from boundary mismatches.
- Evaluate at several IoU thresholds, not just 0.5.

## References

- Kaggle competition: [2018 Data Science Bowl](https://www.kaggle.com/c/data-science-bowl-2018)
- Dataset paper: Caicedo et al., "Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl," *Nature Methods* 16, 1247–1253 (2019). [Open-access version](https://pmc.ncbi.nlm.nih.gov/articles/PMC6919559/), DOI 10.1038/s41592-019-0612-7
- Ultralytics: [documentation](https://docs.ultralytics.com/)

## License

The code in this repository is licensed under the GNU AGPL-3.0 License.
The dataset is subject to its own terms.
