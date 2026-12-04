# NeuroMap submission package

Updated December 4, 2026 against the supplied AI2002 Project Statement,
Software Category Evaluation Rubric, and Recommendations. The Recommendations
document contains illustrative project examples; the Project Statement and
Rubric define the mandatory deliverables and evaluation criteria.

The report and presentation identify Path A (Software-Based), Group 8, and
Fizza Fatima (24i-3077), Irtaza Abid (24i-3085), and Hamza Ahmad (24i-3104).
The public Streamlit Community Cloud app is
<https://neuromap-ai-ykwthcitvmhafuyomhtqtx.streamlit.app/>. On December 4,
2026, its page loaded and rendered in the browser. A public MSD sample
(`BRATS_457.nii.gz`) was uploaded, its four-channel order confirmed, and
segmentation completed on the hosted app, displaying a predicted volume of
86.143 mL. The NIfTI mask and CSV summary were downloaded; the mask was
verified as binary with shape 240 x 240 x 155 and 1 mm spacing, and the CSV
fields were checked. Cloud does not host the full MRI dataset, so preloaded
validation scans and scan-comparison samples are unavailable. The 43-test
suite passed locally; local CUDA inference and exports were also verified.

The report Markdown, PDF, and DOCX were prepared before the December 4 Cloud
inference check and retain the deployment status known when they were written.
This README and `../reports/task_a_status.md` record the later verification.

## Deliverables

- `final_project_report.md`: editable report source.
- `final_project_report.docx`: formatted report.
- `final_project_report.pdf`: paginated, read-only report.
- `final_presentation.pptx`: 13-slide project presentation with quantitative
  metrics and a qualitative validation example.
- `system_pipeline.png`: end-to-end software architecture diagram.
- `qualitative_validation_overlay.png`: actual validation-sample application
  view; per-case values are labeled separately from aggregate test metrics.
- `artifact_access.md`: dataset and model-weight handoff instructions.

## Evidence and scope

The report uses the corrected patient-level split, validation-only model and
threshold selection, and one held-out evaluation per final model. Results are
summarized in `../reports/error_analysis.md`; patient-level JSON outputs and
the machine-specific split manifest are intentionally not included in Git.

The submission ZIP includes the source, tests, six model checkpoints and
training histories, configurations, split-generation code, and evaluation
reports. The raw MRI dataset and machine-specific split manifest are excluded.
Obtain the dataset from the official Medical Segmentation Decathlon source and
regenerate the manifest locally as described in `artifact_access.md`.

The local Streamlit app was smoke-tested with augmented 2D and 3D inference.
The NIfTI mask and CSV downloaded from the browser were verified in the local
Downloads folder; the NIfTI dimensions, binary values, voxel spacing, and CSV
fields were checked.

The Project Statement requires one ZIP submission on GCR containing source
code, report, presentation, evaluation evidence, and other required files.
The team previously reported submitting the original ZIP; the current GCR
upload status cannot be verified from this repository. The corrected
replacement is `artifacts/NeuroMap_AI_Submission.zip`; upload it to replace
the earlier submission. The package does not include the public dataset.
Cloud upload, segmentation, and both export controls were verified with the
public MSD sample.

These are research-prototype results, not clinical evidence or medical advice.
