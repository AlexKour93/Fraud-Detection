# Credit card fraud detection

I compare 5 models on the public credit card fraud dataset (284,807 transactions, only 492 are fraud). Everything is in one file, `fraud_detection.py`.

## Idea

Fraud is very rare, so accuracy tells nothing: saying "not fraud" every time is already 99.83% accurate. I use PR-AUC, and a simple cost:
a missed fraud costs its amount, and every alert costs 5 (someone has to check it).

The data is split by time: first 60% for training, next 20% for validation, last 20% for testing. The model learns from the past and is tested on the future. Settings and the alert threshold are chosen on validation. The test set is used once, at the end.

## Models

- Logistic regression
- Lasso (logistic regression that keeps only the useful features)
- Random forest
- Gradient boosting
- Neural network

## How to run

    pip install numpy pandas scikit-learn matplotlib
    python fraud_detection.py

The data is downloaded automatically. It also works in Spyder, Jupyter or Colab (in a notebook: `%run fraud_detection.py`, then `main([])`).

Options:

- `--data creditcard.csv` use your own file (Kaggle version), for example if the download fails
- `--fee 10` change the cost of one alert
- `--synthetic` fake data, only to check that the code runs

## Output

The comparison table is printed and saved in `results/model_comparison.csv`. The columns are PR-AUC (with a 95% interval), ROC-AUC, number of alerts, total cost and the saving compared to flagging nothing.

For the best model there is also a comparison of three alert rules (none, one global threshold, "probability x amount > fee"), the most important features, and how stable the result is over time.

Figures are saved in `figures/`: data overview, model comparison, and calibration and feature importance of the best model.

## Notes

- The test period has only about 75 frauds, so results are noisy. If the intervals of two models overlap, I cannot say one is better.
- The OpenML copy of the data has no `Time` column, so row order is used instead (a warning is printed). The Kaggle file has the real time.
- Do not upload `data/` or `creditcard.csv` to GitHub (150 MB).
