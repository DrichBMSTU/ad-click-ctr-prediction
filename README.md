# Predicting and calibrating ad click probabilities

[English notebook](Sprint_12_proj.ipynb) · [Original Russian notebook](Sprint_12_proj.ru.ipynb) · [Russian README](README.ru.md) · [Impression data](https://code.s3.yandex.net/datasets/ds_s16_ad_click_dataset.csv)

Advandex uses predicted click-through rates to bid for banner impressions. Overestimating the probability of a click can make a bid too expensive. Underestimating it can cost the platform an auction. If a model assigns a probability of 0.20 to a set of impressions, how often do users actually click?

## Test results

**Logistic regression ranked clicks best.** It reached 0.399 average precision. The calibrated linear SVM matched its Brier score of 0.125, but its average precision fell from 0.398 to 0.382.

| Model | Average precision ↑ | Brier score ↓ | Expected calibration error ↓ | Maximum calibration error ↓ |
| --- | ---: | ---: | ---: | ---: |
| Stratified random baseline | 0.171 | 0.282 | — | — |
| Logistic regression | **0.399** | **0.125** | **0.009** | **0.067** |
| LinearSVC with a sigmoid applied to the scores | 0.398 | 0.215 | 0.296 | 0.332 |
| LinearSVC with isotonic calibration | 0.382 | **0.125** | 0.011 | 0.267 |

The notebook calls average precision “PR-AUC” and computes it with `average_precision_score`. Calibration errors compare predicted probabilities with observed click rates in ten equal-width bins. The calibrated SVM still has a large error in its worst bin. The saved model demonstrates the calibration procedure, while logistic regression provides a useful benchmark for both ranking and probability estimates.

## How the experiment works

1. Each row represents a banner impression. About 17% have `click = 1`. The notebook reserves a stratified 20% test set.
2. The pipeline scales numerical features, one-hot encodes small categories and uses cross-fitted target encoding for high-cardinality fields. Feature selection combines Phi K correlation, variance checks and recursive feature elimination.
3. Five stratified folds guide the search for logistic regression and LinearSVC parameters. A separate nonlinear SVC experiment uses a quarter of the training set.
4. For calibration, the notebook refits the selected SVM pipeline on 75% of the training rows, freezes it with `FrozenEstimator` and fits an isotonic calibrator on the remaining 25%. The two SVM rows therefore differ in training sample size as well as calibration.

## Run the notebook

The notebook downloads the CSV from the link above and writes three Joblib files in the working directory. Run it in a copy if you want to keep the supplied files unchanged.

The [original environment](requirements.txt) used Python 3.10. For a fresh Python 3.12 environment, use these versions to keep the same scikit-learn release. Run these commands from the repository root.

```bash
python -m pip install numpy==1.26.4 pandas==2.3.2 scipy==1.14.1 scikit-learn==1.6.1 joblib==1.5.3
python -m pip install matplotlib==3.9.4 seaborn==0.13.2 phik==0.12.5 jupyterlab
python -m jupyter lab Sprint_12_proj.ipynb
```

Sections 8–10 compare the classifiers and their calibration curves. Section 12 reloads the saved model and checks average precision. The committed notebook has no cached cell outputs.

## Use the saved model

`calibrated_model.joblib` contains the fitted pipeline and calibrator. Pass a DataFrame of raw features to the model once. `preprocessor.joblib` and `feature_info.joblib` are separate references for the transformations and input columns.

```python
import joblib
import pandas as pd

url = "https://code.s3.yandex.net/datasets/ds_s16_ad_click_dataset.csv"
rows = pd.read_csv(url, nrows=5).drop(columns=["id", "click"])
model = joblib.load("calibrated_model.joblib")
print(model.predict_proba(rows)[:, 1])
```

Load only trusted Joblib files. The saved estimator uses scikit-learn 1.6.1.

## License

MIT License. The anonymized data were provided for educational use.
