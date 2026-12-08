# Unified CT and MR enterography phenotyping for surgical-risk prediction in Crohn's disease

Code for the manuscript

> **Surgical risk prediction in Crohn's disease through unified cross-sectional enterography phenotyping framework: results from the nationwide epi-IIRN cohort.**
> Shaya B, et al. *npj Digital Medicine* (under review, revision R1, December 2026).

Stage 1 turns an MR enterography (MRE) or CT enterography (CTE) examination into ten report-supervised imaging phenotype probabilities with one modality-conditioned model (DINOv3 backbone, LoRA adapters, modality token + FiLM, ten gated-attention multiple-instance-learning heads). Stage 2 combines nine phenotypes shared by both modalities with registry, laboratory and medication variables in elastic-net Cox models for surgery, steroid dependence and biologic switch.

## What this repository contains, and what it does not

- **Code only.** The scripts that produced the results, as they were run on the study's computing cluster, plus the analysis and figure scripts that were run on a workstation.
- **No data of any kind.** No images, DICOM/NIfTI files, reports, labels, registry, laboratory or medication records, cohort tables, splits, predictions, result files or logs. The epi-IIRN registry and hospital imaging data cannot be shared publicly (see the manuscript's Data availability statement).
- **No trained weights.** Checkpoints are available to academic researchers upon reasonable request to the corresponding authors.
- **Identifiers removed.** The few scripts that named a specific examination or patient (figure cases, one examination with an erroneous laboratory value, one docstring example) now contain `ID_REDACTED_nn` placeholders.
- **Site-specific paths and names removed.** Cluster paths, user names and the names of people in comments were replaced by generic placeholders (see "Using the code"). The three imaging centres appear as `Centre A`, `Centre B` and `Centre C`, as in the manuscript.

The hyperparameters and random seeds are collected in [`config/config_r1.yaml`](config/config_r1.yaml) (machine-readable, each value with the file it comes from; Stage-1 values match Supplementary Table S29).

## Layout

`code/` mirrors the folder structure in which the code was run, so the paths inside the scripts stay consistent. `code/MANIFEST.tsv` lists every file with the SHA-256 of the version that was run (the original file, before identifiers, paths and names were replaced by placeholders).

| Component (as named in the Code availability statement) | Files |
|---|---|
| MRE sequence selection, bowel-localized crop, slice sampling, labels | `code/query_primary_t2.py`, `query_primary_t1.py`, `query_sequence_names.py`; `code/Phase6_Binary_Classification/scripts/data/` (`crop_niftis.py`, `convert_maximal_to_png.py`, `process_t1_to_png.py`, `prepare_multilabel_csv_v4.py`) |
| CT bowel localization and slice sampling | `code/Phase9_V21/scripts/preprocess_ct_seg.py` (TotalSegmentator), `preprocess_ct.py` |
| Cohort assembly and patient-level splits | `code/Phase4_VLM_Extraction/scripts/`, `code/Phase9_V21/scripts/` (`make_master_table.py`, `make_splits.py`, `build_v21_dataset.py`, `build_nestedcv_cd.py`, `check_init_overlap.py`) |
| Backbone and adapter construction, modality conditioning, multiple-instance learning, training | `code/Phase9_V21/training/train_mil_v21.py`, `training/modules/conditioning.py` |
| Inference and attention maps | `code/Phase9_V21/inference/run_inference_v21.py`, `revision_extra/export_attention_r1.py` |
| Fully nested end-to-end validation (25 Stage-1 models + Stage 2) | `code/Phase9_V21/nested_full/` |
| Held-out partition (seeds 42-44) and full-system withholding of each centre, 3 T and CT vendors | `code/Phase9_V21/heldout_full/` |
| Stage-2 tables (outcomes, registry, laboratory and medication variables) | `code/Phase9_V21/survival/` (`build_outcomes_v2.py`, `build_outcomes_v3.py`, `build_lab_features.py`, `build_med_features.py`), `revision_extra/build_labfix_tables.py` |
| Stage-2 Cox modelling, cross-validation, bootstrap, calibration, decision curves | `code/Phase9_V21/nested_full/stage2_common.py`, `nested_full_stage2.py`, `cpu_analyses.py`; `code/Phase9_V21/scripts/nestedcv_enriched_cd.py`, `paper_numbers.py` |
| Sensitivity and secondary analyses (RSF, TabFM, label sets, slice counts, T1 off, prior-event cohorts, calibration checks) | `code/Phase9_V21/revision_extra/` |
| Modality-specific comparison and conditioning ablation (earlier MR-initialized configuration) | `code/Phase9_V21/training/submit_v21b_*_cd.sh`, `submit_v21c_a*_cd.sh`, `scripts/run_specialist_cox.sh`, `revision_extra/s8_unified_vs_specialist.py` |
| Reader study (model versus radiologists) | `code/Phase9_V21/revision_extra/reader_thresholds/`, `code/laptop/paper/revision_r2/scripts/reader_agreement.py`, `reader_progress.py` |
| Audits (censoring, event times, scanner and protocol data, localizer overlap) | `code/laptop/paper/revision_r2/server_scripts/r2_audit/`, `code/Phase9_V21/heldout_full/protocol_table.py` |
| Figure generation | `code/laptop/paper/npjdm/make_paper_figures.py`, `code/laptop/paper/revision_r1_writing/scripts/make_r1_figures.py`, `code/laptop/paper/revision_r2/scripts/make_fig*.py`; figure inputs `code/Phase9_V21/revision_extra/fig_r1_inputs.py`, `fig_r1_extra.py` |

`*.sh` files are the SLURM job scripts that ran each step.

## Order of the main analyses

1. **Images.** MRE: select T2/T1 series, crop to the bowel mask, sample 16 evenly spaced slices per sequence. CTE: TotalSegmentator bowel mask, crop, 16 slices. The MRE bowel-localization model (nnU-Net v2) was trained separately and is not part of this repository; see Supplementary Methods.
2. **Stage-1 tables and splits.** `make_master_table.py` → `make_splits.py` → `build_v21_dataset.py`; nested splits `build_nestedcv_cd.py` → `nested_full/build_nested_full_splits.py`; held-out splits `heldout_full/build_heldout_splits.py`. Every split is by patient; `nested_full/check_nested_full.py` and `heldout_full/check_heldout_full.py` audit each split and each trained model for patient overlap, warm start and clinical inputs.
3. **Stage 1.** `nested_full/submit_nested_full_train.sh` (25 models) and `heldout_full/submit_heldout_train.sh` (production seeds and withholding experiments), both calling `training/train_mil_v21.py --conditioning film --warm-start "" --no-clinical --mask-ct-dwi --epochs 40 --patience 5`.
4. **Stage-2 tables.** `survival/build_outcomes_v3.py`, `build_lab_features.py`, `build_med_features.py`, `revision_extra/build_labfix_tables.py`.
5. **Stage 2.** `nested_full/submit_nested_full_stage2.sh`, `heldout_full/submit_heldout_stage2.sh`; the primary (enriched) model is selected with `S2_PRIMARY=enriched` (see `revision_extra/submit_enriched_primary.sh`).
6. **Secondary analyses and figures.** `nested_full/cpu_analyses.py`, `revision_extra/*`, then the figure scripts.

## Using the code

The scripts were written for one computing cluster. **Before running anything, update the paths and the cluster settings to your own environment.** The original locations were replaced by the placeholders below; they appear as constants at the top of the scripts and in the `*.sh` job files.

| Placeholder | Set it to |
|---|---|
| `/path/to/code` | the folder that holds the contents of `code/` (the scripts call each other by this path) |
| `/path/to/data` | working storage for preprocessed images, tables, splits, checkpoints and results |
| `/path/to/registry_db` | the folder with the registry SQLite database |
| `/path/to/mre_nifti` | the MRE NIfTI volumes |
| `/path/to/nnunet_finetune` | the nnU-Net v2 bowel-localization model folder |
| `/path/to/figure_inputs` | the folder with the result tables read by the figure scripts |
| `/path/to/private_repo/paper/npjdm` | the folder that holds `make_paper_figures.py` (in this repository `code/laptop/paper/npjdm`); read by `make_fig1_r2.py` |
| `/path/to/DICOM_files_hash.csv` | the linked clinical table (`--linked-csv`) |
| `<your-email>` | the address for SLURM notifications |

Also adapt to your system: the SLURM node and partition names in the `*.sh` files (`argus01` to `argus04`, `--partition=...`), the conda location and environment name (`~/miniconda3`, `crohn_vlm`, `tabfm`), and the Hugging Face cache (`~/.cache/huggingface`).

The scripts that split or report by centre (`heldout_full/groups.py` and the scripts that use it) compare the centre column of the site table with the labels `Centre A`, `Centre B` and `Centre C`; code your own centre labels accordingly.

Several scripts expect the epi-IIRN SQLite database and the cohort tables, which are not distributed, so the pipeline cannot be re-run end to end without access to the data.

The DINOv3 weights are gated on Hugging Face; set `HF_TOKEN` or log in with `huggingface-cli login` before training.

In the code, the imaging phenotypes are called "findings" or "labels" and Stage 1 is sometimes called the "detector"; the manuscript calls them phenotypes and the Stage-1 phenotyping model.

## Environment

- Main environment: [`requirements.txt`](requirements.txt) / [`environment.yml`](environment.yml) (Python 3.10.19, PyTorch 2.7.1 + CUDA 11.8).
- TabFM analyses: [`requirements_tabfm.txt`](requirements_tabfm.txt) (separate environment, Python 3.11).
- Localization: TotalSegmentator 2.13.0 (CT) and nnU-Net v2 (MRE), both in the main environment.

## Citation

See [`CITATION.cff`](CITATION.cff). The DOI will be added on publication.

## License

MIT, see [`LICENSE`](LICENSE).
