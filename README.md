# Fem-Health: PCOS Detector

A student machine-learning project that estimates the likelihood of Polycystic Ovary Syndrome (PCOS) from clinical, hormonal and ultrasound measurements. **It is not a medical tool and does not give a diagnosis.**

## What is in the repo
| File | Purpose |
|------|---------|
| `pcos diagonisis code(1).ipynb` | Original exploration: data cleaning, correlations, plots, first Random Forest (about 89% accuracy on one split) |
| `train.py` | Clean training pipeline: loads and merges the data, imputes missing values, compares Logistic Regression and a tuned Random Forest with 5-fold cross-validation, saves the best model |
| `predict.py` | Command-line prediction for one patient |
| `requirements.txt` | Python dependencies |

## Data
Use the public Kaggle dataset "Polycystic Ovary Syndrome (PCOS)" by Prasoon Kottarathil. Put the files in `data/`:
- `PCOS_data_without_infertility.xlsx` (sheet `Full_new`)
- `PCOS_infertility.csv` (optional, adds hormone columns)

The data is not stored in this repository.

## Run
```bash
pip install -r requirements.txt
python train.py --data data/PCOS_data_without_infertility.xlsx --infertility data/PCOS_infertility.csv
python predict.py --set "Age (yrs)=28" --set "BMI=27.5" --set "Follicle No. (R)=12" --set "Follicle No. (L)=10"
```
Features you leave out are filled with the training median. `train.py` writes `model.joblib` and `metrics.json`.

## Method
- Cleaning: text numbers converted to numeric, medians for missing values, ID columns dropped
- Split: 80/20, stratified by diagnosis
- Models: Logistic Regression and Random Forest (grid search), chosen by cross-validated AUC
- Metrics: precision, recall, F1 and AUC on the held-out test set

## Limits
The dataset has about 540 patients from one source, so results may not carry over to other groups. Follicle counts are the strongest signals, so a high score mostly reflects the ultrasound findings.

## Not implemented
Earlier versions of this README listed XGBoost, deep learning, image processing and web deployment. Those are not part of the code yet.
