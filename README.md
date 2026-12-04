# NeuroMap AI

NeuroMap AI is a software-based research prototype for brain MRI tumor-region
segmentation and volumetric analysis. The initial release uses a multimodal
2D U-Net and a Streamlit interface.

The project is not a medical diagnostic or treatment system.

## Stage A scope

- Medical Segmentation Decathlon `Task01_BrainTumour`.
- Four MRI modalities in NIfTI format.
- Binary whole-tumor-region segmentation.
- Patient-level train, validation, and test splits.
- Held-out evaluation using segmentation and volumetric metrics.
- Streamlit visualization, measurement, and export workflow.

## Stage A results (2026-11-20)

Six duplicate-label cases were excluded, leaving 478 patients split into 334
training, 72 validation, and 72 held-out test patients. Both augmented models
were trained for 50 epochs on the same frozen split. Thresholds and model
selection used validation patients only; each model was evaluated once on the
test patients.

| Model | Best validation loss (epoch) | Validation threshold | Validation Dice | Test Dice | Test IoU | Test sensitivity | Mean test volume error (mL) | Test volume R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Multimodal (T1, T1ce, T2, FLAIR) | 0.64624 (42) | 0.65 | 0.87488 | 0.83988 | 0.73530 | 0.82409 | 11.45096 | 0.92411 |
| FLAIR-only | 0.68018 (43) | 0.80 | 0.83272 | 0.78764 | 0.66807 | 0.78042 | 13.57767 | 0.88967 |

The multimodal model was selected using its higher validation Dice; test
metrics are reported for comparison and were not used to select the model.
`Volume R²` measures cohort-level agreement of predicted versus reference
volumes, not segmentation overlap. Dice and IoU remain the primary
segmentation metrics. These results are research-prototype findings and do
not establish clinical performance.

## Project structure

```text
NeuroMap/
├── app.py                         # Streamlit entry point
├── train.py                       # Training entry point
├── prepare_data.py                # Split and dataset audit entry point
├── evaluate.py                    # Evaluation entry point
├── tune_threshold.py              # Validation-only threshold selection
├── requirements.txt               # Python dependencies
├── PROJECT_BRIEF.md               # Partner-facing project definition
├── configs/
│   ├── task_a_multimodal.yaml     # Four-modality experiment
│   └── task_a_flair.yaml          # FLAIR-only comparison
├── src/
│   └── neuromap/
│       ├── application.py
│       ├── data_loader.py
│       ├── preprocessing.py
│       ├── model.py
│       ├── training.py
│       ├── inference.py
│       ├── metrics.py
│       ├── volume.py
│       └── visualization.py
├── tests/
├── artifacts/
│   └── checkpoints/
├── reports/
└── data/
```

Large datasets, checkpoints, and generated reports are kept out of source
control. See `.gitignore`.

## Frameworks and libraries

| Tool | Role |
|---|---|
| Python | Application and experiment language |
| PyTorch | Neural network training and inference |
| MONAI | Medical imaging datasets and transforms |
| NiBabel | NIfTI loading and spatial metadata |
| NumPy | Array operations |
| SciPy | Supporting image processing |
| Streamlit | Interactive application |
| Matplotlib and Plotly | Visualization |
| pandas | Tabular reports |
| PyYAML | Configuration loading |
| pytest | Focused tests |

Dependency versions will be pinned after the Python interpreter and GPU
environment are confirmed.

## External resources

- [Medical Segmentation Decathlon](https://medicaldecathlon.com/)
- [Task01_BrainTumour AWS registry](https://registry.opendata.aws/msd/)
- [MONAI documentation](https://monai.readthedocs.io/)
- [PyTorch documentation](https://pytorch.org/docs/)
- [Streamlit documentation](https://docs.streamlit.io/)

The dataset must be downloaded from an official source and stored locally or
in approved cloud storage. It must not be committed to GitHub.

## Reproducible Stage A workflow

Create a Python environment and install the project dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Extract the MSD Task01_BrainTumour dataset locally, then create and freeze a
deduplicated patient-level manifest. Six cases with identical binary labels
were excluded before the 334/72/72 train/validation/test split:

```powershell
python prepare_data.py `
    --data-root data/raw/Task01_BrainTumour `
    --config configs/task_a_multimodal.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --deduplicate-identical-labels
```

Train both augmented models against that same manifest:

```powershell
python train.py `
    --data-root data/raw/Task01_BrainTumour `
    --config configs/task_a_multimodal.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --output artifacts/checkpoints/task_a_multimodal_augmented_deduplicated.pt
python train.py `
    --data-root data/raw/Task01_BrainTumour `
    --config configs/task_a_flair.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --output artifacts/checkpoints/task_a_flair_augmented_deduplicated.pt
```

Each epoch shuffles slices within patients and applies paired random in-plane
flips to training images and masks; validation remains unaugmented. Checkpoints
and per-epoch loss histories are local outputs and are not committed.

Select one threshold per model using validation patients only:

```powershell
python tune_threshold.py `
    --checkpoint artifacts/checkpoints/task_a_multimodal_augmented_deduplicated.pt `
    --config configs/task_a_multimodal.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --output reports/task_a_multimodal_augmented_thresholds.json
python tune_threshold.py `
    --checkpoint artifacts/checkpoints/task_a_flair_augmented_deduplicated.pt `
    --config configs/task_a_flair.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --output reports/task_a_flair_augmented_thresholds.json
```

Choose the comparison model from validation results before looking at test
metrics. Evaluate each final model once on the held-out test patients, using
its validation-selected threshold:

```powershell
$multimodalThreshold = (Get-Content reports/task_a_multimodal_augmented_thresholds.json | ConvertFrom-Json).selected_threshold
$flairThreshold = (Get-Content reports/task_a_flair_augmented_thresholds.json | ConvertFrom-Json).selected_threshold
python evaluate.py `
    --checkpoint artifacts/checkpoints/task_a_multimodal_augmented_deduplicated.pt `
    --config configs/task_a_multimodal.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --threshold $multimodalThreshold `
    --output reports/task_a_multimodal_augmented_test.json
python evaluate.py `
    --checkpoint artifacts/checkpoints/task_a_flair_augmented_deduplicated.pt `
    --config configs/task_a_flair.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --threshold $flairThreshold `
    --output reports/task_a_flair_augmented_test.json
```

Predictions are resized to each scan's native in-plane grid before 3D
segmentation metrics and absolute volume error in mL are calculated. The
reports include per-patient results and macro averages. They also report
`volume_r2`, the coefficient of determination between predicted and reference
tumor volumes across test patients. This is a secondary volume-agreement
statistic, not a standard segmentation-quality metric; Dice and IoU remain the
primary overlap metrics. `volume_r2` is undefined when all reference volumes
are identical.

Run the app after the multimodal checkpoint is present:

```powershell
$env:NEUROMAP_CHECKPOINT = "artifacts/checkpoints/task_a_multimodal_augmented_deduplicated.pt"
$env:NEUROMAP_CONFIG = "configs/task_a_multimodal.yaml"
.\.venv\Scripts\streamlit.exe run app.py
```

The multipage Streamlit UI, demo manifest, selected 2D/3D checkpoints,
training histories, threshold reports, and test reports are included in the
Git repository so the same demo experience can be cloned and run on another
Windows laptop. Do not upload the large `data/raw/Task01_BrainTumour` dataset
to Git; provide or download it locally before using data-dependent demo pages.

Run the focused automated tests with `.\.venv\Scripts\python.exe -m pytest -q`.

## GPU training in Google Colab

The baseline can run on a free Colab GPU. Upload the project source (without
the local `data/` directory) to Colab, select **Runtime > Change runtime type >
T4 GPU**, then run:

```python
!nvidia-smi
!pip install -r requirements.txt
```

Download and extract the dataset in the Colab runtime:

```bash
!mkdir -p data/raw
!wget -c https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar \
    -O data/raw/Task01_BrainTumour.tar
!tar -xf data/raw/Task01_BrainTumour.tar -C data/raw
```

Regenerate the split manifest in Colab because the local manifest contains
Windows paths:

```bash
!python prepare_data.py --data-root data/raw/Task01_BrainTumour
!python train.py \
    --data-root data/raw/Task01_BrainTumour \
    --manifest artifacts/splits/task01_brain_tumour.json \
    --output artifacts/checkpoints/baseline.pt
```

The seed remains `42`, so the patient assignment is identical to the local
manifest while using paths valid in Colab.
