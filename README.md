# Nuclei Segmentation & Counting with YOLOv8

**Biomedical computer vision · Instance segmentation · Classical image processing**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![YOLOv8](https://img.shields.io/badge/YOLOv8-Instance%20Segmentation-142D49) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white) ![License](https://img.shields.io/badge/License-AGPL--3.0-blue)

An applied computer vision project exploring automated nucleus segmentation and counting in microscopy images using YOLOv8 and a classical image-processing baseline. The project connects pixel-level image analysis with object-level counting, illustrating the advantages and limitations of learned segmentation in biomedical imagery.

[Overview](#overview) · [Methodology](#methodology) · [Predictions](#prediction-gallery) · [Evaluation](#evaluation) · [Getting started](#getting-started)

## Overview

Identifying individual nuclei in microscopy images is a challenging task when objects overlap, vary in size, or have weak boundaries. Automated segmentation can help reduce repetitive manual analysis and provide a foundation for quantitative image measurements.

This project investigates two complementary approaches:

| Approach | Purpose |
|---|---|
| Classical image processing | Establish a non-deep-learning reference for segmentation and counting |
| YOLOv8 segmentation | Predict individual nucleus instances using a learned computer vision model |

The objective is not simply to detect nuclei, but to distinguish individual instances and estimate their number in an image.

## Methodology

```mermaid
flowchart TD
    A[Microscopy image] --> B[Classical image processing]
    A --> C[YOLOv8 segmentation]
    B --> D[Baseline segmentation and count]
    C --> E[Predicted instance masks and count]
    D --> F[Qualitative and quantitative comparison]
    E --> F
```

### Classical baseline

Traditional image-processing methods provide a useful reference because they do not require a learned model. Their effectiveness depends on image contrast, noise, object separation and the selected processing parameters. The notebooks contain the project-specific implementation.

### YOLOv8 instance segmentation

Unlike semantic segmentation, which assigns a class to pixels, instance segmentation aims to distinguish separate objects belonging to the same class. YOLOv8 segmentation produces object predictions with associated masks, making it suitable for investigating individual nuclei and deriving object counts.

### Nucleus counting

Counting depends on the quality of instance separation. Missed nuclei, duplicate predictions and merged instances can all affect the final count, even when a segmentation appears visually plausible.

## Prediction gallery

The following visualization showcases the actual experimental output from the nuclei segmentation and counting pipeline.

<p align="center">
  <img src="./prediction_example.png" alt="Nuclei segmentation and prediction mapping" width="100%">
</p>

<p align="center">
  <em>Figure 1. Experimental nuclei segmentation and prediction visualization.</em>
</p>

Explore the [project notebooks](https://github.com/acelin009/nuclei-segmentation-yolov8) for the complete implementation and experimental outputs.

## Evaluation

A meaningful comparison should consider both segmentation quality and counting accuracy. The following metrics provide a framework for interpreting results; consult the notebooks for the metrics actually computed in this project.

| Metric | Interpretation |
|---|---|
| Intersection over Union (IoU) | Overlap between predicted and reference masks |
| Dice coefficient | Agreement between predicted and reference foreground regions |
| Precision and recall | False detections and missed nuclei |
| Mean absolute count error | Average absolute difference between predicted and reference counts |

For predicted mask P and reference mask G:

$$\mathrm{IoU}=\frac{|P\cap G|}{|P\cup G|}$$

$$\mathrm{Dice}=\frac{2|P\cap G|}{|P|+|G|}$$

Qualitative inspection is also important, especially for touching nuclei, faint boundaries and crowded regions. Numerical results should be interpreted in the context of the dataset, annotation quality and evaluation protocol.

## Technology stack

- **Python** — experimental implementation and image analysis
- **YOLOv8** — learned instance segmentation
- **Jupyter Notebook** — reproducible experimental workflow and visualization
- **Classical image processing** — reference segmentation and counting approach

## Getting started

Clone the repository:

```bash
git clone https://github.com/acelin009/nuclei-segmentation-yolov8.git
cd nuclei-segmentation-yolov8
```

Open the notebooks in Jupyter or a compatible notebook environment. Follow their dependency installation, dataset preparation, model setup and execution cells in order. Dataset and model-weight availability may affect reproducibility.

## Limitations and future directions

- Overlapping nuclei and low-contrast boundaries can complicate instance separation.
- Performance may vary across microscopy modalities, staining protocols and datasets.
- Counting accuracy and mask accuracy should be assessed separately.
- External validation and comparison with additional segmentation architectures would strengthen the experimental evidence.

This is a research and educational computer vision project, not a clinically validated diagnostic system.

## Author

**Acelin Nazareth** — M.Tech Data Science, MIT Manipal

[GitHub](https://github.com/acelin009) · [LinkedIn](https://www.linkedin.com/in/acelin-nazareth-a7666a281/)

## License

See the repository's license file for the applicable terms (AGPL-3.0 as listed on the repository profile). Dataset and model assets may have separate licensing requirements.
