# Ribeiro et al. pretrained AF comparator

The study uses the primary checkpoint from Ribeiro et al., *Nature Communications* 11, 1760 (2020), [doi:10.1038/s41467-020-15432-4](https://doi.org/10.1038/s41467-020-15432-4). Weights and the original 827-record CODE test set were released under CC BY 4.0. The upstream preprocessing routine in vendor/preprocess.py is reproduced under its accompanying MIT license, commit 439bc1bafde571feee9e79e86f475ae9ee37d9e4. Expected original scores come from the diagnostic repository at commit 403934867cea25a85b54faca025ac65b1ac18a45.

- [Weights, published by Ribeiro et al.](https://zenodo.org/records/3765717)
- [Original ECGs and reference annotations](https://zenodo.org/records/3765780)
- [Original released predictions](https://github.com/antonior92/automatic-ecg-diagnosis/blob/403934867cea25a85b54faca025ac65b1ac18a45/dnn_predicts/model.npy)
- [Authors' signal preparation](https://github.com/antonior92/ecg-preprocessing/tree/439bc1bafde571feee9e79e86f475ae9ee37d9e4)

## Run

Run from the main code folder, after the main analyses generate results/internal/predictions.csv and results/external/predictions.csv. The external source folder must contain the official release manifest and waveforms used by the main study. The preparation script checks and retrieves the source high-resolution signals, checkpoint, original verification ECGs and author reference scores. Allow about 1 GB for model and verification downloads. Python 3.12 and the CPU TensorFlow distribution were used. Install the tf-keras compatibility module separately with its dependencies already supplied by tensorflow-cpu.

```sh
python -m venv /tmp/ribeiro-venv
. /tmp/ribeiro-venv/bin/activate
python -m pip install -r published_ribeiro/requirements.txt
python -m pip install --no-deps tf-keras==2.16.0
python published_ribeiro/prepare.py /tmp/ribeiro-release /tmp/bramara-ptb-xl
python published_ribeiro/evaluate.py /tmp/ribeiro-release /tmp/bramara-ptb-xl /tmp/bramara-ecg-chinese
```

The TF-Keras loader reads the serialized original model with compile=False. Before scoring either study cohort, the program compares all six predicted outputs for 64 evenly spaced members of the authors’ test set against their released NumPy scores. Results include the checkpoint hash, software versions and numerical tolerance. All 350 and 475 records use 500 Hz WFDB measurements in millivolts. The pinned preprocessing implementation derives the four secondary limb channels, resamples to 400 Hz and adds 48 zeros at each end. Inputs remain in native mV in the primary analysis. The 2× mV run documents the alternative scale in the authors’ later CODE-15% preprocessing example. Both variants were specified before scoring.

All probabilities are released without target recalibration. AP and AUROC compare ranking on the exact same records. Brier scores describe native checkpoint probability errors in the sampled cohorts. This comparison was added after the primary ten-model analyses. The development budgets of the two methods differ substantially.
