# NeuroMap AI

NeuroMap AI is a software-based research prototype for brain MRI tumor-region
segmentation and volumetric analysis. The project compares unaugmented and
augmented multimodal 2D U-Nets, a FLAIR-only 2D U-Net, and a patch-based
multimodal 3D U-Net through a Streamlit interface.

The project is not a medical diagnostic or treatment system.

## Project team

- Fizza Fatima (24i-3077)
- Irtaza Abid (24i-3085)
- Hamza Ahmad (24i-3104)

## Stage A scope

- Medical Segmentation Decathlon `Task01_BrainTumour`.
- Four MRI modalities in NIfTI format.
- Binary whole-tumor-region segmentation.
- Patient-level train, validation, and test splits.
- Validation-only threshold and model selection before held-out testing.
- Held-out evaluation using segmentation and volumetric metrics.
- Streamlit visualization, measurement, and export workflow.

## Project structure

```text
NeuroMap/
├── app.py                         # Streamlit entry point
├── train.py                       # Training entry point
├── train_3d.py                    # Patch-based 3D training entry point
├── prepare_data.py                # Split and dataset audit entry point
├── evaluate.py                    # Evaluation entry point
├── evaluate_3d.py                 # Sliding-window 3D evaluation
├── tune_threshold.py              # 2D validation threshold selection
├── tune_threshold_3d.py           # 3D validation threshold selection
├── compare_validation_models.py   # Validation-only model selection
├── requirements.txt               # Python dependencies
├── PROJECT_BRIEF.md               # Partner-facing project definition
├── configs/
│   ├── baseline.yaml              # Reproducible 2D baseline configuration
│   └── task_a_3d.yaml             # Patch-based 3D configuration
├── src/
│   └── neuromap/
│       ├── data_loader.py
│       ├── data_loader_3d.py
│       ├── preprocessing.py
│       ├── model.py
│       ├── model_3d.py
│       ├── training.py
│       ├── training_3d.py
│       ├── inference.py
│       ├── inference_3d.py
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

## Local setup

The verified training environment uses Python 3.11, PyTorch 2.11.0 with CUDA
12.8, and MONAI 1.6.1. Dependency names are listed in `requirements.txt`; install
a PyTorch build compatible with the local GPU and driver before running the
experiments. Dataset files, checkpoints, and generated JSON reports are
machine-local and are intentionally not included in the repository.

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest -q
```

To run the app, first place the dataset and trained checkpoints at the
configured local paths (or set the `NEUROMAP_*` path overrides documented
below). The split manifest is local and machine-specific; regenerate it on the
target computer rather than copying the ignored manifest.

## External resources

- [Medical Segmentation Decathlon](https://medicaldecathlon.com/)
- [Task01_BrainTumour AWS registry](https://registry.opendata.aws/msd/)
- [MONAI documentation](https://monai.readthedocs.io/)
- [PyTorch documentation](https://pytorch.org/docs/)
- [Streamlit documentation](https://docs.streamlit.io/)

The dataset must be downloaded from an official source and stored locally or
in approved cloud storage. It must not be committed to GitHub. Local datasets
and checkpoints are ignored by Git. The generated split manifest also contains
machine-specific absolute data paths and is ignored; recreate it on each
machine from the documented seed and data root.

## Task A status and experiment reproduction

As of December 2, 2026, the local Stage A research workflow is implemented:
the corrected patient split is frozen, four model experiments completed 50
epochs, validation-only model/threshold selection is complete, each model has
one held-out evaluation, and the local Streamlit app supports inference,
visual review, measurement, and export. The compatible Python 3.11 test run
passed 44 tests.

The selected augmented multimodal 2D model achieved held-out mean Dice 0.84895,
IoU 0.75002, sensitivity 0.83788, derived patient-wise precision 0.87727, and
mean absolute volume error 11.676 mL on 72 patients. These are research
segmentation metrics, not clinical diagnostic accuracy.

Remaining release gates are hosted inference, adding the group number, and
uploading the required ZIP to GCR. On December 2, 2026, the hosted app loaded
after its wake-up delay but warned that validation comparison and threshold
reports were unavailable and showed `baseline_deduplicated.pt`, not the
validation-selected augmented checkpoint. Uploading a public validation scan
showed a modality-confirmation prompt without a visible control to continue, so
no hosted inference was verified. See `reports/task_a_status.md` for current
blockers. The commands below document how to reproduce the experiments on a
fresh machine; they are not a request to retrain or reevaluate the current
held-out test set.

The error analysis found exact duplicate binary labels whose MRI volumes match
after per-modality intensity normalization, including duplicates across the
original split boundaries. The final experiments used a fresh deduplicated
manifest. To reproduce that split on a new machine:

```powershell
python prepare_data.py `
    --data-root data/raw/Task01_BrainTumour `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --deduplicate-identical-labels
python train.py `
    --data-root data/raw/Task01_BrainTumour `
    --config configs/task_a_multimodal.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --output artifacts/checkpoints/baseline_deduplicated.pt
```

This changes patient membership; start a fresh run rather than using `--resume`
with the old checkpoint. Training slices are shuffled each epoch and receive
paired random in-plane flips; validation remains unaugmented. Losses are saved
to a CSV beside the checkpoint (or to `--history` if supplied). See
`reports/error_analysis.md` and its overlays for the findings behind this
change. The original held-out metrics are provisional because of the
cross-split duplicates.

The FLAIR-only comparison uses the same frozen manifest and can be trained
independently:

```powershell
python train.py `
    --data-root data/raw/Task01_BrainTumour `
    --config configs/task_a_flair.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --output artifacts/checkpoints/flair_deduplicated.pt
```

For each checkpoint, choose a threshold using only its corrected validation
patients, then use that fixed threshold on test:

```powershell
python tune_threshold.py `
    --checkpoint artifacts/checkpoints/baseline_deduplicated.pt `
    --config configs/task_a_multimodal.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --output reports/task_a_multimodal_thresholds.json
python tune_threshold.py `
    --checkpoint artifacts/checkpoints/flair_deduplicated.pt `
    --config configs/task_a_flair.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --output reports/task_a_flair_thresholds.json
```

To continue an interrupted run from the checkpoint in `artifacts/checkpoints/baseline.pt`
through the configured epoch count, add `--resume`:

```powershell
python train.py --data-root data/raw/Task01_BrainTumour --resume
```

Each completed epoch is saved for resumption, while `model_state_dict` remains
the best-validation model for inference.

Evaluate the best checkpoint on the patient-level test split recorded in the
manifest. Predictions are resized back to each scan's native in-plane grid
before calculating 3D segmentation metrics and absolute volume error in mL:

```powershell
python evaluate.py `
    --checkpoint artifacts/checkpoints/baseline_deduplicated.pt `
    --config configs/task_a_multimodal.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --threshold 0.5 `
    --output reports/task_a_multimodal_test.json
```

The per-patient results and macro averages are written to
the selected output file. Replace `0.5` with the validation-selected
threshold, then run the equivalent evaluation for the FLAIR checkpoint.

## Patch-based 3D comparison

The 3D experiment uses 96 x 96 x 64 patches, a batch size of one, and two
patches per training patient per epoch. CUDA bfloat16 is used when supported.
Validation loss is measured on a fixed foreground-centered patch per patient;
threshold selection uses full-volume validation predictions. Final predictions
are reconstructed with overlapping, Gaussian-weighted sliding windows. The
3D model and its optimizer can be resumed from the checkpoint.

```powershell
python train_3d.py `
    --config configs/task_a_3d.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --output artifacts/checkpoints/unet_3d_deduplicated.pt
```

Add `--resume` to continue an interrupted 3D training run. After training,
choose a threshold on validation only, then evaluate once on the held-out test
split:

```powershell
python tune_threshold_3d.py `
    --checkpoint artifacts/checkpoints/unet_3d_deduplicated.pt `
    --config configs/task_a_3d.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json
python compare_validation_models.py `
    --candidate baseline=reports/task_a_multimodal_unaugmented_thresholds.json `
    --candidate augmented=reports/task_a_multimodal_augmented_thresholds.json `
    --candidate flair=reports/task_a_flair_thresholds.json `
    --candidate 3d=reports/task_a_3d_thresholds.json
python evaluate_3d.py `
    --checkpoint artifacts/checkpoints/unet_3d_deduplicated.pt `
    --config configs/task_a_3d.yaml `
    --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
    --threshold <validation-selected-threshold>
```

The comparison command chooses a model using validation Dice, with lower mean
volume error as the tie-breaker. Do not select a model or threshold using test
metrics. Evaluate each candidate once with its validation-selected threshold;
report test results descriptively after model selection is frozen.

## Interactive app

The interface defaults to a dark radiology palette and provides a multipage
brain MRI workspace, case comparison, and study/recall mode. The sidebar lets
the user choose the unaugmented or augmented multimodal 2D model, the
FLAIR-only 2D model, or the 3D model. The app explains each model's MRI inputs
and method in plain language. When the validation comparison report exists,
its winning candidate becomes the default model, and a comparison table shows
cohort-level validation metrics. These averages are not scores for the
uploaded patient and are not clinical accuracy. Each model loads its
validation-selected mask threshold from its corresponding threshold report.

The sidebar also provides a safe-use guide, an everyday-language MRI glossary,
and an MRI image/overlay reading guide. The glossary can be searched and has an
interactive sequence explainer. These pages describe the workflow, privacy
cautions, and general terms; they are educational, not patient-specific medical
advice. The workspace reports the physical volume of the highlighted region;
when a reference mask is present, the exported summary also includes overlap
metrics. Volume is not tumor severity, cancer probability, or the percentage
of the brain affected. Users with scan questions are directed to the ordering
clinician or a radiologist, who can determine whether specialist follow-up is
appropriate.

The uploaded 4D NIfTI must contain T1, T1ce, T2, and FLAIR channels in that
order; the FLAIR-only model uses only the FLAIR channel. A reference mask is
optional; without one, overlap-comparison metrics cannot be calculated.
Override model paths with `NEUROMAP_CHECKPOINT` / `NEUROMAP_CONFIG` for
unaugmented 2D, `NEUROMAP_AUGMENTED_CHECKPOINT` /
`NEUROMAP_AUGMENTED_CONFIG` for augmented 2D, `NEUROMAP_FLAIR_CHECKPOINT` /
`NEUROMAP_FLAIR_CONFIG` for FLAIR-only 2D, and `NEUROMAP_3D_CHECKPOINT` /
`NEUROMAP_3D_CONFIG` for 3D.

The output is a binary mask of the model-estimated whole-tumor region. The
model uses image-intensity and spatial patterns in the selected MRI sequences;
it does not use symptoms, blood tests, or medical history, and it does not
provide a reliable case-specific feature explanation. It does not diagnose
cancer or identify tumor type, grade, cause, or treatment. The volume is the
physical volume of highlighted voxels. Dice and IoU describe mask overlap with
a reference label, sensitivity describes how much of that reference region was
captured, and volume error is the absolute difference from the reference volume.

## Run the local MRI workspace

From the NeuroMap project directory in PowerShell, start the app with:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py `
    --server.address 127.0.0.1 `
    --server.port 8501
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). The app provides
multiplanar views, synchronized slice controls, a Plotly 3D intensity volume,
validation-only demo cases, model/reference overlays, scan comparison, and an
anatomy study glossary. Segmentation stays disabled until the selected
checkpoint's `<checkpoint-stem>_history.csv` confirms all configured epochs
have completed.

### Manual smoke test

1. Select **Validation demo** and choose `BRATS_029`. Confirm the model status
   reports a complete training history and the scan grid and spacing appear.
2. Select each available MRI series (**T1**, **T1ce**, **T2**, **FLAIR**).
   Move the axial, sagittal, and coronal sliders and use the `−` / `+` step
   buttons. Adjust **Window**, **Level**, and **Zoom**; verify the 2D
   cross-reference lines update with the slice positions.
3. In the 3D panel, rotate and zoom the volume, change overlay opacity, try
   **Isolate mask surface** after inference, and test **Reset 3D view**.
   The rendered volume is MRI intensity, not a registered anatomy atlas.
4. Click **Run segmentation** and wait for it to finish. Select **AI estimate**
   in the overlay control, then switch to **Reference label** to compare it
   visually with the supplied annotation. They are separate layers.
5. Expand **Export mask and measurement summary**. Download the NIfTI mask and
   CSV; confirm the study ID and spacing. With a supplied reference mask, the
   CSV includes Dice, IoU, sensitivity, and volume error. These are comparison
   metrics for this annotated example, not a diagnosis.
6. Open **Case / Scan Comparison**, change both validation studies, switch
   series, move the matched-slice slider, and toggle reference labels. Then
   open **Study & Recall Mode** and try search, category filters, **Pin
   Markers**, and **Study / Practice** with **Reveal answer**.
7. Optionally select **Upload NIfTI** and provide a four-channel MRI plus an
   optional spatially aligned reference mask. A three-channel image or
   mismatched reference geometry should be rejected with an explanatory
   message. DICOM and ADC are not supported.

For quantitative model evaluation, use the per-patient held-out reports in
`reports/`, not visual inspection of one demo case. Thresholds and model choice
were selected on validation data. The held-out test mean Dice for the selected
augmented multimodal model is about 0.849 across 72 patients; this cohort score
does not guarantee accuracy on an individual scan. Review
[`reports/error_analysis.md`](./reports/error_analysis.md) for failure cases.
The prototype has not been clinically validated and must not be used for
diagnosis or treatment decisions.

Uploads currently support a single four-channel NIfTI in T1, T1ce, T2, FLAIR
order, plus an optional spatially aligned reference mask. DICOM and ADC are not
implemented. The anatomy glossary is educational and is not spatially
registered to the displayed scan; no lobar, vascular, ventricle, or tract atlas
overlay is available. The visible AI and reference masks are the only
spatially rendered overlays. Change from the default dark theme with the
sidebar light-mode toggle.

Set `NEUROMAP_CHECKPOINT` / `NEUROMAP_CONFIG`,
`NEUROMAP_AUGMENTED_CHECKPOINT` / `NEUROMAP_AUGMENTED_CONFIG`,
`NEUROMAP_FLAIR_CHECKPOINT` / `NEUROMAP_FLAIR_CONFIG`, or
`NEUROMAP_3D_CHECKPOINT` / `NEUROMAP_3D_CONFIG` to override local model paths.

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

## Deployed Streamlit app

Open the deployed NeuroMap app at
[neuromap-ai-ykwthcitvmhafuyomhtqtx.streamlit.app](https://neuromap-ai-ykwthcitvmhafuyomhtqtx.streamlit.app/).
At the December 2, 2026 check, the hosted app loaded after its wake-up delay.
However, it reported unavailable validation comparison/threshold data and
showed the baseline checkpoint. A public validation scan upload reached a
modality-confirmation prompt, but no visible control allowed the workflow to
continue. Hosted inference is not verified; use the local run instructions
above for current functional testing. Once the selected model artifacts and
complete app workflow are deployed, use this quick exhibition workflow:

1. Select **Upload a 4D NIfTI**.
2. Upload one Task01_BrainTumour image from `imagesTr` (`.nii` or `.nii.gz`).
3. Confirm that the last image axis is ordered T1, T1ce, T2, FLAIR.
4. Choose a segmentation model, then click **Run segmentation**.
5. Review the MRI overlay and volume/segmentation metrics.
6. Test both the NIfTI mask and CSV download buttons.

The app's validation-comparison and threshold notices explain when it falls
back to the unaugmented model or configured threshold. If either notice is
shown, confirm the matching validation JSON reports are available to the
deployed app before presenting its model-selection results. The preloaded-sample option requires the split manifest and dataset paths,
which are not included in the public repository; a prior manual check
reported a missing manifest on the deployed app. Model checkpoints are also
excluded from Git, so confirm the deployed runtime has its checkpoint before
treating successful upload as proof that inference works.

## Final submission materials

The report, editable presentation, qualitative validation figure, and
evaluator handoff notes are in [`submission/`](./submission/). They were
updated against the AI2002 project statement and Software Category rubric.
The presentation has 13 slides and includes both aggregate metrics and an
individual validation overlay example.

The deployment URL above was provided by the team. The latest check found the
service eventually loads, but the deployed UI lacks validation reports and
shows the baseline rather than the selected model. A public validation scan
upload did not expose a path to run inference. Hosted inference and exports
remain unverified. The final one-ZIP upload to GCR remains outstanding. Add
the actual group number before submission if required; all three members'
names and roll numbers are included in the local app, report, and
presentation. The model archive is included in the submission package, not in
Git; the public dataset must be downloaded separately.

The portable submission bundle containing source code, report, presentation,
evaluation evidence, and the model archive is
`artifacts/NeuroMap_AI_Submission.zip`. The report still has a group-number
placeholder because the number was not provided; fill it in before GCR upload
if required by the instructor. The ZIP does not contain the dataset.

The four trained checkpoints and their histories, configurations, and
validation reports are bundled locally as
`artifacts/submission_models_2026-11-25.zip`. This generated archive is ignored
by Git. If GCR limits require separate transfer, share it through
instructor-approved storage. The dataset is not included; download it from the
official MSD source and regenerate the machine-specific split manifest as described in
[`submission/artifact_access.md`](./submission/artifact_access.md).
