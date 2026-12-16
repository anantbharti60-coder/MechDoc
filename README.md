# MechDoc

Calibrate-and-diagnose tool for bearing faults from raw vibration signals.
BYOP project for DSG, IIT Roorkee (winter 2026) by Anant Bharti.

## Idea
A fault model trained on one machine often fails on another. MechDoc trains a
1D CNN (WDCNN) on the CWRU bearing dataset, then calibrates it to a new machine
(Paderborn) using a few unlabelled recordings with AdaBN, which updates only the
BatchNorm statistics with no retraining. It is compared with Deep CORAL and DANN,
and with CNN-LSTM and ViT models.

## Data
Not included in this repo. Download from the CWRU Bearing Data Center:
https://engineering.case.edu/bearingdatacenter
Put the 40 `.mat` files (Normal, B, IR and OR@6 at loads 0–3, drive end, 12 kHz)
in a `data/` folder.

Note: CWRU's Normal files are recorded at 48 kHz; the loader resamples them to 12 kHz.

## Setup
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Status
- [x] Data loading, resampling, 2048-sample windows, time-based train/test split
- [ ] WDCNN baseline on CWRU
- [ ] AdaBN calibration
- [ ] Cross-machine test on Paderborn
- [ ] CORAL, DANN, CNN-LSTM, ViT comparisons

