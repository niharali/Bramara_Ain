## Secondary waveform models

These checkpoints, training and standardization code, settings and source-development logits come from the preceding PTB-XL study. The archived manifest SHA-256 in both checkpoints equals that of `../manifests/historical_partitions.csv`. The current two-source transfer experiment uses frozen binary AF checkpoints and does not choose architectures or epochs on either target. It runs after `internal/predictions.csv` and `external/predictions.csv` have been created by the primary analysis. Install the Graphviz system program (the executable is named `dot`) for the architecture diagram. The following commands use Python 3.12 and CPU PyTorch 2.5.1 from the parent code directory.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python score_waveform_controls.py /path/to/ptb-xl /path/to/ecg-arrhythmia
python paper_diagnostics.py
```

The first script compares all 150 calibration logits per network to the archived outputs before scoring the exact target IDs and saving predictions and performance. To rerun the historical training search, execute `python waveform_controls/train_waveform.py train /path/to/ptb-xl --manifest manifests/historical_partitions.csv --out /new/output` from the parent code directory. The original training used CPU PyTorch 2.8.0, seed 2582, 16 or 32 starting channels and evaluation at epochs 8, 16 and 24. The current scoring uses the supplied weights and requires each replay error to be below the saved tolerance.

Use `--results replay` on either Python script to read and write the new evaluation run. The plotting script also accepts `--figures replay/figures`.
