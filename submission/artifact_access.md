# Dataset and model artifact handoff

## Dataset

The experiment uses the labeled **Medical Segmentation Decathlon,
Task01_BrainTumour** dataset. The dataset must be obtained from the official
challenge or AWS Open Data source and stored locally; it is not included in
GitHub or the model archive.

Official sources:

- <https://medicaldecathlon.com/>
- <https://registry.opendata.aws/msd/>
- <https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar>

Extract the dataset so the project can find:

```text
data/raw/Task01_BrainTumour/imagesTr/
data/raw/Task01_BrainTumour/labelsTr/
data/raw/Task01_BrainTumour/imagesTs/
```

Recreate the deterministic deduplicated patient split on the recipient's
machine; do not copy the existing manifest because it contains absolute paths
from the training machine:

```powershell
python prepare_data.py `
  --data-root data/raw/Task01_BrainTumour `
  --manifest artifacts/splits/task01_brain_tumour_deduplicated.json `
  --deduplicate-identical-labels
```

The resulting labeled cohort contains 478 cases after six duplicate-label
cases are removed. With seed 42, the expected split sizes are 334 train, 72
validation, and 72 test. Verify the generated counts before reproducing
training or evaluation.

## Trained model checkpoints

The GitHub repository and GCR submission ZIP include the trained checkpoints,
their histories, configs, and evaluation reports under `artifacts/`. No
separate model archive is needed. The GCR ZIP excludes only the large raw
dataset and the split manifest containing machine-specific absolute paths.

## Runtime and demonstration

The verified environment was Python 3.11, PyTorch 2.11.0+cu128, MONAI 1.6.1,
and Streamlit 1.67.0. Install dependencies according to `README.md`, restore
the dataset and checkpoint archive, then start the app:

```powershell
streamlit run app.py
```

The public app is
<https://neuromap-ai-ykwthcitvmhafuyomhtqtx.streamlit.app/>. Its Study & Recall
page and MRI upload interface load. On December 4, 2026, the hosted app
successfully processed the public `BRATS_457.nii.gz` sample after its channel
order was confirmed. It displayed an 86.143 mL predicted volume; the NIfTI
mask and CSV summary downloads were verified. The Cloud instance does not
include the full dataset, so preloaded validation studies and scan-comparison
samples are unavailable. Local CUDA inference and exports were also tested.
The app is a research prototype, not a clinical service.
