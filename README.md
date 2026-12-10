# GravityDiff-EMG

A gravity- and walking-speed-conditioned one-dimensional diffusion model (DDPM) that generates lower-limb EMG activation envelopes at an unseen simulated Mars gravity (0.38 g) for a participant not used in training. The model is trained only on simulated Moon (0.17 g) and Earth (1.00 g) walking and is compared with gravity-weighted linear interpolation in 8 participant-level leave-one-subject-out (LOSO) folds.

## Data

The data come from the public L.O.O.P. dataset on Zenodo (Santuz et al., doi: 10.5281/zenodo.20508188; CC BY-NC 4.0), file `human_RAW_DATA.RData`. The data are not included in this repository.

## Pipeline

| Step | Where | What it does | Output |
|---|---|---|---|
| 1 | Python, `preprocessing/gravdiff_preprocessing.py` | Strict three-gravity matching (8 participants, 10 sets, 1,651 intervals); channel QC (LEAD_LEFT_GM excluded, 11 channels); 50 Hz high-pass, rectification, 20 Hz low-pass (second-order Butterworth, zero-phase); segmentation and resampling to 256 points; 8 LOSO folds with z-scoring from training participants only | `GravDiff_Colab_Export.zip` |
| 2 | Google Colab, `GravityDiff_EMG_Colab.ipynb` | Trains the diffusion model in each fold, generates the 0.38 g intervals, evaluates against the baselines and runs the statistics | `GravDiff_Final_Results/` |

The original preprocessing was run in R 4.5.1. `preprocessing/gravdiff_preprocessing.py` is a Python version of the same steps that reproduces the original `GravDiff_Colab_Export.zip`: identical recordings, intervals, interval IDs and folds, with array values matching to within 10⁻¹¹. It needs only NumPy, pandas and SciPy (the `.RData` file is read by `preprocessing/rparse.py`, so R is not required):

```
python preprocessing/gravdiff_preprocessing.py human_RAW_DATA.RData
```

## Reproducing the main table

1. Open `GravityDiff_EMG_Colab.ipynb` in Google Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Upload `GravDiff_Colab_Export.zip` to `/content`.
3. Choose **Runtime → Run all**.

| Output | File |
|---|---|
| Main participant table | `GravDiff_Final_Results/Tables/Table_Participant_Results.csv` |
| Statistical summary | `GravDiff_Final_Results/Final_Results_Summary.txt` |
| Training outputs per fold | `GravDiff_All8_GravitySpeed/` |
| Evaluation tables | `GravDiff_Mars_Evaluation/` |

## Settings

| Setting | Value |
|---|---|
| Input | 11 channels × 256 points |
| Conditioning | Diffusion step, gravity, walking speed (added embeddings) |
| Diffusion steps / β schedule | 200 / linear, 1 × 10⁻⁴ to 0.02 |
| U-Net | 64 base channels, 64 → 128 → 256, 1,630,539 parameters |
| Optimizer | AdamW, learning rate 2 × 10⁻⁴ (constant), weight decay 1 × 10⁻⁴ |
| Batch size / gradient clipping | 32 / 1.0 |
| Epochs | At most 400, early-stopping patience 40 (fixed-noise validation MSE) |
| Seeds | Training 2026 in every fold; generation 2026 + 10,000 + fold number |
| Hardware | Google Colab, T4 GPU |

## Main result

| Measure | Diffusion | Linear interpolation |
|---|---|---|
| MAE | 0.550 | 0.427 |
| RMSE | 0.845 | 0.676 |
| Profile correlation | 0.369 | 0.662 |
| Generated-to-real SD ratio | 1.46 | – |

## Versions

| Software | Version |
|---|---|
| R | 4.5.1 (original preprocessing) |
| Python, PyTorch | Default Google Colab GPU runtime (November 2026); exact versions not logged |
