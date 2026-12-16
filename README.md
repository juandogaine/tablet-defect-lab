# Tablet Defect Lab

[![Test](https://github.com/juandogaine/sentez_veri_seti_2/actions/workflows/test.yml/badge.svg)](https://github.com/juandogaine/sentez_veri_seti_2/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*[Turkish](README.tr.md)*

A small teaching and research tool for image classification:

- **Generate** synthetic images of pharmaceutical tablets with five kinds of surface defects, with controlled randomness.
- **Train** the same CNN at several input resolutions and **compare** how resolution affects which defects can be seen.
- **Predict** the class of new images with a saved model.

| Class | Description |
|---|---|
| Normal | Defect-free tablet |
| Cracked | A crack line across the surface |
| Chipped | A piece broken off the rim |
| Discolored | Yellowish discoloration |
| Speckled | Small dark speckles on the surface |

![Sample images](docs/results/sample_images.png)

> **Not for real quality control.** The models here are trained on synthetic images only. They are meant for learning and experimentation, not for inspecting real products.

## Installation

```bash
git clone https://github.com/juandogaine/sentez_veri_seti_2.git
cd sentez_veri_seti_2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # exact versions used for the results below
pip install .
```

Tested with Python 3.14.3 on macOS and Linux.

## Quick start

```bash
# Generate a synthetic dataset (200 images per class) in ./dataset
tablet-defect-lab generate

# Train and compare 224x224 and 64x64 (about 15 minutes on a laptop CPU)
tablet-defect-lab train

# Classify images with the trained 224x224 model
tablet-defect-lab predict my_tablet.png
```

`train` generates the dataset itself if `./dataset` does not exist, so the first step is optional. You can also run the tool as `python -m tablet_defect_lab`.

## Commands

### `tablet-defect-lab generate`

| Option | Default | Description |
|---|---|---|
| `--out` | `dataset` | Output folder |
| `--images-per-class` | `200` | Images per class |
| `--seed` | `42` | Random seed (same seed, same images) |
| `--overwrite` | | Replace the folder even if it was not created by this tool |

The tool never deletes a non-empty folder it did not create, unless you pass `--overwrite`.

### `tablet-defect-lab train`

| Option | Default | Description |
|---|---|---|
| `--sizes` | `224 64` | Input resolutions to compare |
| `--epochs` | `150` | Maximum epochs; early stopping usually ends sooner |
| `--batch-size` | `16` | Batch size |
| `--seed` | `42` | Random seed |
| `--data-dir` | `dataset` | Dataset folder |
| `--images-per-class` | `200` | Images per class if a synthetic dataset is generated |
| `--out-dir` | `outputs` | Folder for figures and models |
| `--show` | | Also open each figure in a window |
| `--no-save-model` | | Do not save the trained models |
| `--use-saved` | | Evaluate saved models instead of training, where they exist |

Outputs in `--out-dir`:

- `sample_images.png`: six images per class
- `confusion_matrix_<size>.png`: confusion matrix on the test set
- `misclassified_<size>.png`: the misclassified test images
- `models/cnn_<size>.keras`: the trained models

Example: a finer resolution sweep

```bash
tablet-defect-lab train --sizes 32 48 64 96 128 224
```

### `tablet-defect-lab predict`

```bash
tablet-defect-lab predict image1.png image2.png
tablet-defect-lab predict --model outputs/models/cnn_64.keras image.png
```

Images are resized to the resolution the model was trained on.

## Python API

```python
from tablet_defect_lab import generate_dataset, run_experiment, predict_images

generate_dataset("dataset", images_per_class=200, seed=42)
result = run_experiment(64, data_dir="dataset", out_dir="outputs")
print(result["accuracy"], result["macro_f1"])

for path, cls, prob in predict_images("outputs/models/cnn_64.keras", ["image.png"]):
    print(path, cls, prob)
```

Other building blocks: `generate_tablet_image`, `dataset_status`, `ensure_dataset`, `load_images`, `load_split`, `build_cnn`, `CLASSES`.

## Using your own images

Put the images in one folder per class:

```
my_data/
  Normal/
  Cracked/
  Chipped/
  Discolored/
  Speckled/
```

and train on them:

```bash
tablet-defect-lab train --data-dir my_data
```

If the folder holds real data, no synthetic data is generated.

## Results

Synthetic dataset, 200 images per class, stratified split into 700 train / 150 validation / 150 test images (30 per class in the test set), seed 42.

| Resolution | Accuracy | Macro F1 | Misclassified |
|---|---|---|---|
| 224x224 | 100% | 1.000 | 0 / 150 |
| 64x64 | 98.67% | 0.987 | 2 / 150 |

| 224x224 | 64x64 |
|---|---|
| ![224x224 confusion matrix](docs/results/confusion_matrix_224.png) | ![64x64 confusion matrix](docs/results/confusion_matrix_64.png) |

Both errors at 64x64 are **Chipped** tablets predicted as **Normal**. The same images are classified correctly at 224x224, so the errors come from the lower resolution.

![Misclassified at 64x64](docs/results/misclassified_64.png)

The hyperparameters were chosen on the validation set only; the test set was used once, at the end. The 1.3% error at 64x64 was left as it is rather than tuned away on the test set.

## Model

- 4 convolution blocks (5 for inputs of 128x128 and up), each Conv2D + ReLU + MaxPooling
- Global average and global max pooling together, so that small, local defects are not averaged away
- Dropout 0.3, Dense 128, softmax output
- Adam (learning rate 1e-3), up to 150 epochs
- EarlyStopping (patience 20, best weights restored) and ReduceLROnPlateau

### Known issue: BatchNormalization

With TensorFlow 2.22, Keras 3.16 and Python 3.14, a version of this model with BatchNormalization reached about 83% accuracy on the training images in training mode but only about 32% on the same images in inference mode. Random augmentation layers (flip, rotation, zoom) also stopped the model from learning Normal / Cracked / Chipped. Both are therefore left out. This may be specific to that setup.

## History

The project started as a single script whose model predicted “Normal” for every test image (7.1% accuracy at both resolutions). The problems found and fixed:

| Problem | Effect | Fix |
|---|---|---|
| The augmentation block locked to 224x224 on first use | The 64x64 experiment crashed | Rebuilt per model, later removed |
| Data was reshuffled every epoch before `take`/`skip` | Train, validation and test sets mixed | One fixed, stratified split |
| Four classes were 60 copies of one image | Test images were copies of training images | New generator, every image different |
| BatchNormalization collapsed in inference mode | Results changed from run to run | BatchNormalization removed |

The commit history shows each step.

## Limitations

All results are on synthetic data. Accuracy on real tablet photos would very likely be lower.

## License

[MIT](LICENSE)
