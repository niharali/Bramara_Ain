# Interlead agreement and atrial fibrillation detection

Research code for *Does interlead agreement improve atrial fibrillation detection? A gated rhythm–morphology model in two 12-lead ECG cohorts*. J Bramaramba, Mohammed Ali Shaik and Balajee Maram.

The implementation derives rhythm and morphology features from ten-second 12-lead ECGs, fits the component models on source patients, and evaluates frozen predictions on two reserved cohorts. See [the primary protocol](PROTOCOL.md) for the patient splits, ten baseline comparators, ablations and paired uncertainty estimates. The [secondary protocol](SECONDARY_PROTOCOL.md) describes the four-rhythm experiment.

## Reproduce the study

The repository contains the study source code. Reproducing the published patient splits requires the cohort files supplied separately with the authors’ study package. From the package’s `code/` directory, copy `manifests/` and `historical_evidence/` into the repository root. For the optional two-checkpoint replay, copy the contents of the package’s `waveform_controls/` directory into the directory of the same name. For notebook reference comparisons, copy the package’s `results/` directory to a separate location and set `BRAMARA_REFERENCE` to its absolute path. An author with the complete package can also run the notebook or scripts directly in its `code/` directory, using a fresh output directory for each fit.

Run the commands below from the repository root with Python 3.12. The study used CPU PyTorch 2.5.1. See [requirements.md](requirements.md) for the environment and data attribution. Acquisition verifies the source recordings against official release hashes.

```bash
python -m pip install -r requirements.txt
python acquire.py data/ptb-xl development
python acquire.py data/ptb-xl confirmation
python acquire_external.py data/ecg-arrhythmia
python run.py fit --ptb data/ptb-xl --out results
python run.py internal --ptb data/ptb-xl --out results
python run.py external --ptb data/ptb-xl --external data/ecg-arrhythmia --out results
python variants.py --ptb data/ptb-xl --external data/ecg-arrhythmia --out results
python ablation_contrasts.py --out results
python figures.py --results results --out results/figures
python multirhythm.py fit --ptb data/ptb-xl --primary results --out results/multirhythm
python multirhythm.py internal --ptb data/ptb-xl --primary results --out results/multirhythm
python multirhythm.py external --ptb data/ptb-xl --external data/ecg-arrhythmia --primary results --out results/multirhythm
python score_waveform_controls.py data/ptb-xl data/ecg-arrhythmia --results results
python paper_diagnostics.py --results results --figures results/figures
python verify.py --out results
```

For a second independent run, give the commands a new output path and compare it with the first using `python compare_runs.py SECOND_RUN --reference results`. The primary fit protects a previously fitted and locked result directory.

## Notebook and released deep-model comparison

[ECG_Experiments.ipynb](ECG_Experiments.ipynb) runs the training and evaluation cells and generates result tables and figures in a temporary output directory. Its final cell can compare the four evaluation tables with the separate study reference run. Supply existing data directories using `BRAMARA_PTB` and `BRAMARA_EXTERNAL` if desired.

For the supplementary evaluation of the published Ribeiro residual network, complete the primary study commands first and follow [the separate TensorFlow setup and evaluation instructions](published_ribeiro/README.md). The upstream weights and reference ECGs are acquired from their original sources. The [waveform-controls directory](waveform_controls/README.md) contains the training code and checkpoint replay instructions.

## Data and interpretation

- [PTB-XL 1.0.3, PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/)
- [A large scale 12-lead electrocardiogram database for arrhythmia study 1.0.0, PhysioNet](https://physionet.org/content/ecg-arrhythmia/1.0.0/)

Among 350 reserved PTB-XL participants, the hybrid achieved average precision of 0.8324 versus 0.8486 for the rhythm forest. Among 475 external records, it achieved 0.3199 versus 0.2962. Paired intervals included zero in both comparisons. The external arithmetic-pooling ablation scored 0.3458. These are recording-level diagnostic results.
