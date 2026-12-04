# NeuroMap submission package

Prepared November 25, 2026 and refreshed December 4, 2026 against the supplied
AI2002 Project Statement, Software Category Evaluation Rubric, and
Recommendations. The Recommendations document contains illustrative project
examples; the Project Statement and Rubric define the mandatory deliverables
and evaluation criteria.

The report and presentation explicitly identify Path A (Software-Based) and
Group 8. They were refreshed with the derived precision summary, current
deployment status, and 44-test count.
The report lists Fizza Fatima (24i-3077), Irtaza Abid (24i-3085), and
Hamza Ahmad (24i-3104). On December 2 the hosted app loaded after its wake-up
delay, but its sidebar
reported unavailable validation comparison/threshold reports and showed the
baseline checkpoint. A public validation upload did not expose a path to
continue to inference, so hosted inference is not verified. The app header
identifies Group 8 and all three members; its information alerts use
high-contrast text on the dark theme. The local UI was re-tested on December 4
with validation case BRATS_029; augmented 2D inference completed on CUDA.
The refreshed report and slides record the current status and 44-test result.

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

## Requirement check against the project statement and Path A rubric

| Requirement | Status | Evidence / remaining action |
|---|---|---|
| Specific problem, users, inputs/outputs, and real-world justification | Complete | Defined as a research-support tool for brain MRI segmentation and volumetric review; safety limits are explicit. |
| Dataset source, features/targets, preprocessing, leakage prevention | Complete | MSD Task01_BrainTumour, four modalities, binary whole-tumor labels, duplicate audit, patient-level 334/72/72 split. |
| Algorithm choice, architecture, and model pipeline | Complete | 2D/3D U-Net inputs, architectures, preprocessing, training, inference, and rationale are documented. |
| Model execution and consistent preprocessing | Complete | Real augmented 2D and 3D inference; upload validation and channel-order confirmation are implemented. |
| Evaluation, unseen test results, error analysis, interpretation | Complete | Four models each evaluated once on the held-out split; report includes quantitative results, derived precision, and error-analysis discussion. |
| Streamlit UI: input, actual inference, display, validation, end-to-end flow | Locally verified | December 4 browser test: BRATS_029 upload, explicit channel-order confirmation, CUDA inference, overlay, and 17.55 mL result. |
| Streamlit Community Cloud deployment | **Not verified — submission blocker** | December 4 live check: app woke and loaded, but no validation comparison/threshold reports were present and `baseline_deduplicated.pt` was selected. Uploading public BRATS_029 and confirming channel order showed the correct volume shape/spacing but reported the checkpoint missing and left Run segmentation disabled. Deploy the selected checkpoint/reports and verify hosted inference and exports. |
| Representative/invalid-input tests and evaluation evidence | Complete locally | 44 automated tests pass; current NIfTI export was checked, and a previous CSV export is documented below. |
| Source, report, slides, one ZIP, and live demonstration | Prepared, not submitted | Group 8 is recorded. Submit this single ZIP to GCR and demonstrate the running app live. |
| Team presentation and live modification | Team action required | All three members must understand/explain the work and prepare for the live coding/viva rubric; the course also asks each member to bring a laptop with the project running. |

The audit used the supplied `AI_Project_Statement.pdf` and
`Rubrics_SoftwareCategory.pdf`. The separate `Recommendations.pdf` is
illustrative, not a mandatory checklist. Path B video requirements do not
apply to this Path A project. DICOM/ADC, registered anatomical overlays,
external clinical validation, uncertainty/OOD safeguards, and longitudinal
studies are outside the stated Stage A scope and remain future work.

## Evidence and scope

The report uses the corrected patient-level split, validation-only model and
threshold selection, and one held-out evaluation per final model. Results are
summarized in `../reports/error_analysis.md`; patient-level JSON outputs and
the machine-specific split manifest are intentionally not included in Git.

All four final checkpoints and their 50-epoch histories are present locally.
They are assembled into `../artifacts/submission_models_2026-11-25.zip`,
which is deliberately ignored by Git because model weights are large generated
artifacts. Transfer that archive through instructor-approved storage rather
than committing it. The dataset is also not included; it is available from the
official Medical Segmentation Decathlon source described in
`artifact_access.md`.

The local Streamlit app was smoke-tested with augmented 2D and 3D inference.
The December 4 NIfTI mask download was verified for dimensions, binary values,
and voxel spacing. The CSV download control was exercised, but a fresh file
was not confirmed; the previously downloaded November 26 CSV and its fields
had been checked earlier.

The Project Statement requires one ZIP submission on GCR containing the source
code, report, presentation, evaluation evidence, and other required files.
The model archive is included in the prepared package; the large public
dataset is not. Creating the package does not submit it to GCR.
The portable bundle is `artifacts/NeuroMap_AI_Submission_Group8.zip`. The
hosted UI can load, but hosted inference is not verified. The package is
prepared for the team to upload to GCR; no GCR upload has been made from this
workspace.

These are research-prototype results, not clinical evidence or medical advice.
