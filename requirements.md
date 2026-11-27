# ECG reproducibility inventory

## Primary environment

The reference run used Linux x86-64, CPython 3.12.14, CPU PyTorch 2.5.1+cpu, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3, threadpoolctl 3.6.0 and Matplotlib 3.10.8. Graphviz 2.42.4 supplied the system executable `dot` for the manuscript architecture diagram. The notebook uses Jupyter-compatible IPython outputs. An optional JupyterLab installation provides an interactive frontend.

```bash
python3.12 -m venv .venv-ecg
source .venv-ecg/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install -r requirements.txt
```

The CPU wheel may be installed first to avoid downloading accelerator libraries. For CLI execution, follow `Steps_to_Execute.txt`. For interactive use, open `ECG_Experiments_Executed.ipynb` from this directory with the primary environment as its kernel. Set `BRAMARA_PTB` or `BRAMARA_EXTERNAL` to reuse existing data roots. On the reference host the full notebook was executed through in-process IPython. Model predictions and metric tables were compared between independent runs with absolute tolerance 1e−9 and relative tolerance 1e−8.

## Published checkpoint environment

Keep Ribeiro inference in a separate Python 3.12 environment. The serialized Keras graph uses TensorFlow CPU 2.16.2, TF-Keras 2.16.0 and NumPy 1.26.4. The checkpoint-specific requirements file pins SciPy, pandas, scikit-learn and h5py. After installing it, install `tf-keras==2.16.0` with `--no-deps` as shown in the comparator README. Allow about 1 GB for the authors’ checkpoint and verification archives. The preparation script acquires native 500 Hz PTB-XL records for that comparison.

## Inputs and attribution

| Source | Role and release |
|---|---|
| Wagner et al., PTB-XL v1.0.3 (2022) | Official metadata, SCP coding, patient folds and 12-lead waveforms. [PhysioNet release](https://doi.org/10.13026/kfzx-aw45) |
| Zheng, Guo and Chu, 12-lead ECG database for arrhythmia study v1.0.0 (2022) | Independent ECG records with SNOMED reference labels and 500 Hz physical-unit input. [PhysioNet release](https://doi.org/10.13026/wgex-er52) |
| Ribeiro et al., *Automatic diagnosis of the 12-lead ECG using a deep neural network* (2020) | Separate published model, originally trained on different data. The associated graph and learned weights are loaded unchanged in a dedicated TensorFlow environment. [Article](https://doi.org/10.1038/s41467-020-15432-4) and [checkpoint archive](https://doi.org/10.5281/zenodo.3765717) |
| Archived Bramara experiments | Hyperparameter search, historical patient and record selections, compact CNN/dilated TCN weights, reference outputs and earlier noise-stress results. The current package documents these separately from the new primary and multiclass fits. |

The first acquisition needs HTTPS access to the PhysioNet public S3 endpoints. The published-model comparison also draws on the authors' archives. Follow the licenses of each linked resource and the license in `published_ribeiro/vendor/` for its imported preprocessing. Raw ECGs are acquired into local data caches. Source-fit fingerprints, dated lock and selected configuration are in `results/source_lock.json`. The exact internal and external manifest SHA-256 digests are recorded there.

## What to compare

| Research component | Primary artifacts and checks |
|---|---|
| Ten AF comparators plus proposed pool | `results/lambda_trials.csv`, `source_fit.joblib`, `calibration.csv`, `internal/` and `external/`. All share the same eligible target IDs. Four additional score ablations are identified separately. |
| Four-rhythm learning experiment | `results/multirhythm/cnn.pt`, `logistic.joblib`, `epochs.csv`, `source_labels.csv`, classwise/paired tables and predictions for the two cohorts. Labels can overlap. |
| Two archived binary waveform controls | `waveform_controls/` contains the original Bramara compact CNN and dilated TCN checkpoints. `results/waveform_controls/checkpoint_replay.csv` records numerical replay errors. |
| Published pretrained comparator | `published_ribeiro/` includes its own protocol, preparation and evaluation scripts, requirements, preprocessing attribution, input-amplitude sensitivity and reference checks. Its scores are reported separately from the original ten matched-training comparators. |
| Diagnostic and rhythm variants | `results/internal/diagnostic_strata.csv`, `results/external/rhythm_contrasts.csv` and `flutter_operating_point.csv`. Source diagnoses overlap. External contrasts reuse the AF records. |

Two clean extractions verified the primary/deep and published-checkpoint paths using the same cached public files. Together the replays matched 19 prediction, metric and paired-comparison tables. The supplied original-model numerical test reproduced 384 reference probabilities with maximum absolute error 3.13 × 10⁻⁷. See `results/reproduction_check.json` for the recorded checks.
