# Credit-card fraud detection – 13 models, one comparison

One Python file (`fraud_detection.py`) that trains 13 fraud models on the same data and compares them in one table and one figure.

**Data:** the public "Credit Card Fraud Detection" dataset (284,807 transactions, 492 frauds = 0.17%). It is downloaded automatically, nothing to upload.

**How the models are judged:** transactions are split by time (first 60% train, next 20% validation, last 20% test). A missed fraud costs its amount, every alert costs a review fee (default 5). The alert threshold is chosen on validation, the final numbers are on the untouched test period.

## 1. Install (once)

You need Python 3.9 or newer. In a terminal / Anaconda Prompt:

    pip install numpy pandas scikit-learn matplotlib imbalanced-learn

(`imbalanced-learn` is only for the two SMOTE models. Without it they are skipped.)

## 2. Run

Put `fraud_detection.py` in an empty folder and run it. Pick the way you like:

**Terminal / Anaconda Prompt**

    cd folder_with_the_file
    python fraud_detection.py

**Spyder / PyCharm / VS Code / IDLE** – open the file and press Run.

**Jupyter or Colab** – upload the file, then in a cell:

    %run fraud_detection.py
    main([])

**Quick test (about 1 minute, simulated data, results are NOT real):**

    python fraud_detection.py --synthetic --quick

## 3. Options

| Option | Meaning |
|---|---|
| `--data creditcard.csv` | use your own CSV (Kaggle version with `Time`, `V1`..`V28`, `Amount`, `Class`) instead of downloading |
| `--fee 10` | review cost per alert (default 5) |
| `--quick` | smaller searches, much faster |
| `--seed 7` | change the random seed |

In Jupyter write them as a list: `main(["--quick", "--fee", "10"])`.

If the automatic download does not work (no internet access), download `creditcard.csv` from Kaggle and use `--data`.
The OpenML copy has no `Time` column; the script then uses row order as time (a warning is printed). With the Kaggle file the time features are exact.

## 4. What you get

Printed in the console, and saved next to the script:

- `results/model_comparison.csv` – all models: validation and test PR-AUC (with bootstrap 95% interval), ROC-AUC, recall at precision 0.8, precision@100, number of alerts, cost, cost saving vs. no model
- `results/decision_rules.csv` – no model vs. one global threshold vs. "p × amount > fee"
- `results/feature_importance.csv`, `results/stability_over_time.csv`
- `figures/01_eda.png` – data overview
- `figures/02_model_comparison.png` – precision-recall curves, PR-AUC with intervals, cost saving per model
- `figures/03_best_model_details.png` – calibration and feature importance of the best model

## 5. The models

| Group | Models |
|---|---|
| Baseline | Dummy (always predicts the base rate) |
| Linear | Logistic regression (class weights), logistic regression + SMOTE, Lasso (L1) logistic regression, linear SVM |
| Non-linear | RBF SVM, decision tree, random forest, gradient boosting (class weights), gradient boosting + SMOTE |
| Neural | Neural network (random search over size / regularisation / learning rate), autoencoder (trained on legit transactions only, large reconstruction error = suspicious) |
| Unsupervised | Isolation Forest |

## 6. How to read the table

- **PR-AUC** is the main metric. Accuracy is useless here (always saying "legit" is 99.83% accurate). A random model scores about 0.0017.
- **Cost saving** = how much cheaper than flagging nothing. It depends on the fee and the amounts, so it can rank models differently from PR-AUC.
- The test period contains only ~75 frauds, so the bootstrap intervals are wide. Models whose intervals overlap cannot be told apart.
- Settings of every model are chosen on validation only; the test set is used once.
- SMOTE is applied only inside training, never on validation or test.
- The autoencoder and Isolation Forest never see fraud labels while training, so they are expected to be weaker than the supervised models.

## 7. If something goes wrong

- *Download error:* use `--data creditcard.csv`.
- *Too slow:* add `--quick`.
- *Message about `wmic` / physical cores on Windows:* harmless, it is already silenced.
- *No figures shown in a plain terminal:* they are saved in the `figures/` folder.

Do not upload `data/` or `creditcard.csv` to GitHub (the file is 150 MB). Add them to `.gitignore`.
