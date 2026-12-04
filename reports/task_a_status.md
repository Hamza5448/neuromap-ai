# Task A status

Last updated: December 4, 2026; includes a fresh local UI smoke test and
Group 8 submission metadata.

Latest release check: the local Streamlit app is intentionally running at
`http://127.0.0.1:8501/`; its health endpoint returned HTTP 200. The current
test run passed all 44 tests in 11.81 seconds. Hosted inference and the GCR
upload remain unverified/outstanding.

## Completed

- Removed six duplicated binary-label cases before generating the fixed
  334/72/72 train/validation/test manifest.
- Completed the fresh unaugmented multimodal run: 50/50 epochs; best validation
  loss 0.64583 at epoch 49. Its checkpoint and full CSV history are saved.
- Implemented slice-level training shuffling that retains patient-local
  volume caching, paired random in-plane image/mask flips, epoch-loss CSVs,
  FLAIR-only model input, and validation-only threshold selection.
- Implemented the Streamlit workflow for MRI upload/sample selection,
  multimodal 2D, FLAIR-only 2D, and 3D model selection, modality and slice
  navigation, overlays, reference metrics, and export.
- The full test suite passed: 44 tests, including 3D patch loading,
  sliding-window inference, checkpoint loading, validation-only model
  selection, and inference gating until all configured training epochs finish.
- Reran the full suite from the project root using the available compatible
  Python 3.11 environment: 44 passed in 5.93 seconds. Python compileall and
  `git diff --check` also passed.
- Evaluated the clean unaugmented baseline once on the corrected 72-patient
  held-out test split using its validation-selected threshold of 0.65:
  mean Dice 0.83444, IoU 0.72762, sensitivity 0.81923, and absolute volume
  error 11.30874 mL. Detailed results are in
  `reports/task_a_multimodal_test.json`.
- Reviewed the original model's lowest-Dice and largest-volume-error cases;
  those original test metrics remain provisional because of duplicate cases.
- Added a patch-based 3D U-Net training/evaluation pipeline. A real-patient 3D
  patch and short mixed-precision GPU training benchmark completed successfully.
- All four experiments' training is complete: the unaugmented and augmented
  multimodal 2D, FLAIR-only 2D, and patch-based 3D models each trained 50/50
  epochs on the deduplicated manifest.
- Validation-only threshold sweeps and the four-model comparison are complete.
  Augmented multimodal 2D ranked first on validation (Dice 0.88615, volume
  error 9.79871 mL) and was selected before considering test results. Selected
  thresholds are 0.65 (unaugmented 2D), 0.75 (augmented 2D), 0.75 (FLAIR-only),
  and 0.80 (3D).
- All four models have completed exactly one evaluation on the 72-patient
  held-out test split, using their validation-selected thresholds. Test Dice:
  augmented 2D 0.84895, unaugmented 2D 0.83444, FLAIR-only 2D 0.78574, and 3D
  0.83741. Validation selection remains frozen on augmented 2D.
- Patient-wise precision was derived from the saved Dice and sensitivity
  values without rerunning held-out evaluation: augmented 2D 0.87727,
  unaugmented 2D 0.87035, FLAIR-only 2D 0.79705, and 3D 0.83173.
- Polished and visually reviewed the Streamlit interface. The local app passed
  end-to-end smoke runs on validation patient BRATS_029 with augmented 2D and
  3D inference, overlays, measurements, and CUDA. The app health endpoint
  returned HTTP 200, and inference remains gated on complete training history.
- The latest browser check confirmed all four MRI series, slice stepping,
  comparison and study navigation, Practice-mode reveal, and the light/dark
  toggle. On BRATS_029, the AI estimate rendered with a predicted volume of
  17.552 mL; the AI/reference overlay selector, enabled mask-isolation toggle,
  and 3D reset control were exercised. The theme changed between the expected
  dark (#090D14) and light (#F3F7FA) backgrounds.
- An earlier browser run downloaded and checked both exports. On December 4,
  the NIfTI mask was freshly downloaded and verified as binary, 240 x 240 x
  155 with 1 mm spacing. The CSV control was exercised, but a fresh CSV file
  was not confirmed; the previously downloaded November 26 CSV and its fields
  had been checked earlier.
- Updated the app sidebar with Group 8 and all three team members; improved
  alert contrast.
  Browser inspection measured at least 11.6:1 contrast for the info message
  styling against both ends of its gradient background.
- Reran the full test suite on December 4 using the complete Python 3.11
  environment: 44 passed. Started the local Streamlit app at
  `http://127.0.0.1:8501/`; its health endpoint returned HTTP 200.
- Tested the current local app with validation study BRATS_029. The
  validation-selected augmented multimodal 2D model ran on the NVIDIA RTX
  4000 Ada GPU after confirming 50/50 training epochs, displayed the MRI and
  segmentation overlay, and returned a 17.55 mL estimate with no inference
  error.
- Set the group number to 8 and added the group and all three members to the
  report, presentation, project brief, submission checklist, and app sidebar.
- Final results and error-analysis docs include the 3D held-out metrics. The
  final test suite passed (44 tests), and Python compileall succeeds.
- Rebuilt and integrity-checked
  `artifacts/NeuroMap_AI_Submission_Group8.zip` after the final document
  updates. It contains 64 files, including the refreshed report, presentation,
  app/theme source, tests, and model archive; the dataset and Python environment
  are excluded. `ZipFile.testzip()` passed.

## Blocked or pending

- The project-local `.venv` remains incomplete. The current app and full test
  suite were verified using the available external Python 3.11 environment at
  `E:\NeuroMap\.venv`; rebuild the project-local `.venv` from documented
  requirements for a portable setup.

- The latest code is on the project-specific
  `docs/final-submission-materials` branch, not yet merged into `main`. Final
  report, presentation, pipeline diagram, qualitative validation figure, and
  artifact-access instructions are in `submission/`. The official project
  statement, Software Category rubric, and recommendations were reviewed from
  the supplied course files; the requirement audit is in `submission/README.md`.
- The December 4 hosted-app check woke and loaded the deployment, but it
  reported missing validation comparison/threshold reports and selected
  `baseline_deduplicated.pt`. Uploading public validation case BRATS_029 and
  confirming its channel order displayed the expected 240 x 240 x 155 volume
  with 1 mm spacing, then reported the checkpoint missing and left
  **Run segmentation** disabled. The sample was removed and the page reloaded.
  Hosted inference remains unverified; deploy the selected checkpoint and
  reports, then verify inference and exports.
- The project branch has not been included in the hosted deployment.
- Group 8 is set; the report lists Fizza Fatima (24i-3077), Irtaza Abid
  (24i-3085), and Hamza Ahmad (24i-3104).
- The Group 8 ZIP is prepared for team upload but has not been submitted to GCR.
- The four final checkpoints and histories are packaged locally in the
  Git-ignored `artifacts/submission_models_2026-11-25.zip` (SHA-256 is in
  `submission/artifact_access.md`). Share that archive using
  instructor-approved storage. The dataset is available from the official MSD
  source and must be downloaded by the evaluator; do not commit it or the
  machine-specific split manifest.
- Do not push the dataset or model archive. See
  [GITHUB_PUSH_REMINDER.txt](./GITHUB_PUSH_REMINDER.txt); never push the parent
  `C:\Users\Lab` repository.

These are research-prototype results and require expert review before any
clinical use.
