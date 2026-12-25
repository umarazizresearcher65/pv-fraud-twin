# Label-free detection of PV generation fraud

Code for the paper *Label-Free, Collusion-Robust and Explainable Detection of Photovoltaic Generation Fraud Using a Neighbour-Referenced Quantile Twin and Conformal Sequential Testing* (U. A. Ahmed).

The detector never sees a theft during training. A small quantile TCN (the "honest twin") predicts each home's expected PV output from its neighbours, the weather and its own trusted history. Per-customer conformal p-values control daily false alarms, a block-calibrated CUSUM exposes slow theft, and every alarm is explained (hours, energy, revenue, input attributions).

## What is here

| Path | Contents |
|---|---|
| `notebooks/01_data_scenarios_twin.ipynb` | Part 1, Blocks 1–8c: loading and cleaning, split, neighbours, weather, attack injection, features, twin training and prediction |
| `notebooks/02_detection_and_baselines.ipynb` | Part 2, Blocks 9–12b: conformal p-values (C2), block-calibrated CUSUM (C3), supervised baselines, fair comparison, ROC/PR figures |
| `notebooks/03_explanations_ablation_robustness.ipynb` | Part 3, Blocks 13a–15b: explanations (C4) and their validation, ablations, collusion, theft size and theft rate |
| `notebooks/04_danish_and_final_figures.ipynb` | Part 4, Blocks D1–D3 and 16: Danish synthetic data and the final figures and summary tables |
| `notebooks/review_experiments_1.ipynb` | Five training seeds, detector-aware attacker, sensitivity to *k*, scale floor and block cut-off |
| `notebooks/review_experiments_2.ipynb` | Grey-box attacker against SEG, sensitivity to the number of neighbours |
| `src/attacks.py` | The seven attack types (A1–A7) and the test scenarios |
| `src/features.py` | Inputs of the honest twin (neighbour median and IQR, weather, own history, calendar) |
| `src/tcn.py` | The quantile TCN (25,443 parameters) and its training loop |
| `src/pipeline.py` | Daily scores, per-customer conformal p-values, block calibration, CUSUM, evaluation |
| `src/baselines.py` | Supervised baselines (SEG, co-attention, LSTM, Transformer) |
| `src/xai_ig.py` | Integrated Gradients for the twin |

The notebooks were written for Google Colab and write the `src/` modules to Drive themselves (`%%writefile` cells); the copies in `src/` are identical and can be read on their own.

## Data

- **Ausgrid Solar Home Electricity Data**, 1 July 2010 – 30 June 2013 (public, from Ausgrid). Place the three CSV files (`Solar_home_2010-2011.csv`, `Solar_home_2011-2012.csv`, `Solar_home_2012-2013.csv`) in `ETD_ADV/Datasets/` on your Google Drive.
- **Weather**: downloaded automatically from the Open-Meteo historical archive (ERA5) in Block 5; no key needed.
- **Danish synthetic prosumer data** (Yuan et al., *Scientific Data* 10, 371, 2023): place `Residential_data_synthetic.xlsx` in the same folder for Blocks D1–D3.

## How to run

1. Copy the `notebooks/` folder to Google Drive and open the notebooks in Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run Parts 1 to 4 in order. Each part saves its results to `ETD_ADV/outputs/` on Drive, and the next part reads them from there.
4. Then run `review_experiments_1.ipynb` and `review_experiments_2.ipynb`.

All runs use seed 42 unless stated. On a Tesla T4 the twin trains in about one minute.

## Requirements

Python 3.10+, see `requirements.txt`.

## Licence

MIT, see `LICENSE`. If you use this code, please cite the paper (see `CITATION.cff`).
