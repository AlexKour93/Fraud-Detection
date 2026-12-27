# Credit-Card Fraud Detection (extreme class imbalance)

Detect fraudulent card transactions when only ~0.17% of them are fraud, and choose alerts so that the **business cost**, not accuracy, is minimised.

**Pipeline:** EDA → chronological train/validation/test split → baselines, logistic regression, gradient boosting, SMOTE and Isolation Forest →
PR-AUC / recall@precision / precision@k → cost-based threshold → calibration and an amount-aware decision rule → permutation importance → temporal stability.

## Data
ULB / Worldline *Credit Card Fraud Detection*: 284,807 transactions over two days, 492 frauds, 28 anonymised PCA components (`V1..V28`), `Time`, `Amount`, `Class`.
The script downloads it from OpenML, or reads `--data path_or_url` (the Kaggle CSV works). It is cached in `data/` and **not committed** (respect the dataset licence).

> **Note on `Time`.** The OpenML copy used in my run had no `Time` column. The script then uses the row order as time (the original file is already chronological) and prints a warning.
> Split order is still chronological, but `hour_sin/hour_cos` and the fraud-by-hour plot are only approximate in that case.
> For exact values use the Kaggle `creditcard.csv`: `python fraud_detection.py --data creditcard.csv`.

## Run
```bash
pip install -r requirements.txt
python fraud_detection.py                       # OpenML download
python fraud_detection.py --data creditcard.csv --fee 5
python fraud_detection.py --synthetic           # offline smoke test on simulated data (not real results)
```
Runtime: a few minutes. Outputs: `figures/*.png`, `results/*.csv`.

### In a notebook (Jupyter / Colab)
```python
!pip install imbalanced-learn
%run fraud_detection.py          # defines everything (does not start the analysis)
main([])                         # or main(["--data", "creditcard.csv"]) / main(["--synthetic"])
```
Figures are displayed automatically at the end. Restart the kernel if you changed the file after running it once.


## Notebook with more models
`Fraud_Detection_Models.ipynb` (keep it next to `fraud_detection.py`) uses the same data, split, cost function and gradient-boosting reference, and compares them with: PCA (to look at the data), Lasso, SVM (linear and RBF), decision tree and random forest (with decision-boundary plots), a neural network in Keras with a random hyper-parameter search, and an autoencoder trained on legitimate transactions only.
It ends with one comparison table, bootstrap 95% intervals for the test PR-AUC, precision-recall curves and cost savings.
CNN and RNN are not used: every row is an independent transaction, so there is no sequence for them to exploit.
Set `USE_SYNTHETIC = True` in the notebook for a quick offline test (simulated data, not real results).

## Method and the reasons for each choice
1. **EDA** (`01_eda.png`): class imbalance, amount distribution by class, fraud rate by hour.
2. **Chronological split, never random.** 60% train / 20% validation / 20% test by time. A random split lets the model learn from the future and from near-duplicates of test transactions.
   The validation set is used for model selection, hyper-parameters and the alert threshold, so the test set is used once.
3. **Features:** `V1..V28`, `log(1+Amount)`, hour of day as sin/cos.
4. **Models**

   | model | purpose |
   |---|---|
   | Dummy (prior) | floor: PR-AUC equals prevalence |
   | Logistic regression (balanced weights) | interpretable baseline |
   | Logistic regression + SMOTE | oversampling baseline |
   | Gradient boosting (HistGradientBoosting), softened class weights | main model; depth and learning rate tuned on validation PR-AUC |
   | Gradient boosting + SMOTE | does synthetic oversampling help trees? |
   | Isolation Forest | unsupervised anomaly detector (ignores labels) |

   SMOTE is applied **only to training data** (inside an `imblearn` pipeline); applying it before splitting is a classic leak.
5. **Metrics.** Accuracy and ROC-AUC look excellent at this imbalance and hide weak models. The key metrics are PR-AUC (a random model scores the prevalence),
   recall at precision ≥ 0.8 / 0.5, precision@100 and cost. ROC-AUC is reported for completeness.
6. **Cost-based threshold.** A missed fraud costs its amount; every alert costs a review fee (`--fee`, default 5). The threshold minimising cost on **validation** is applied unchanged to test.
   The *oracle* cost (best threshold on test, not achievable in practice) is printed to show how much is lost in threshold transfer.
7. **Calibration and an amount-aware rule.** Platt scaling (fitted on validation) turns scores into probabilities. Then the economically correct rule is *flag if p × amount > fee*, compared with one global threshold.
8. **Interpretation.** Permutation importance on validation (drop in PR-AUC when a feature is shuffled). `V*` are anonymised, so this shows which signals matter, not what they mean.
9. **Stability.** PR-AUC in four consecutive slices of the test period.

## Results (real run on the OpenML data, review fee = 5)
Split: train 170,884 rows (360 frauds), validation 56,961 (57), test 56,962 (75). A random model has PR-AUC 0.0013; flagging nothing costs 7,729 on the test period.

| model | val PR-AUC | test PR-AUC | test ROC-AUC | recall @ prec ≥ 0.8 | precision@100 | alerts | test cost | saving vs no model |
|---|---|---|---|---|---|---|---|---|
| **GBM (weighted)** (selected on validation) | 0.774 | 0.778 | 0.980 | 0.76 | 0.58 | 59 | 3,021 | 60.9% |
| GBM + SMOTE | 0.772 | 0.791 | 0.977 | 0.75 | 0.58 | 125 | 3,015 | 61.0% |
| Logistic regression (balanced) | 0.756 | 0.748 | 0.981 | 0.69 | 0.60 | 51 | 3,276 | 57.6% |
| Logistic regression + SMOTE | 0.701 | 0.737 | 0.978 | 0.59 | 0.56 | 64 | 3,380 | 56.3% |
| Isolation Forest | 0.025 | 0.049 | 0.953 | 0.00 | 0.02 | 547 | 6,793 | 12.1% |
| Dummy | 0.001 | 0.001 | 0.500 | 0.00 | 0.00 | 0 | 7,729 | 0% |

**Findings**
- Supervised gradient boosting reaches PR-AUC ≈ 0.78, roughly 600× a random model, and cuts the cost by about 61%. The unsupervised Isolation Forest saves only 12%, so labelled history is worth a lot.
- ROC-AUC is 0.95-0.98 for *every* model, including the weak ones; it cannot separate them. PR-AUC and cost can.
- The three best models are **not distinguishable**: with 75 test frauds, the gaps in PR-AUC (0.74-0.79) are within sampling noise. SMOTE gave no clear benefit; weighted GBM costs the same as GBM + SMOTE with half the alerts.
- The validation-chosen threshold transferred well: test cost 3,021 versus an oracle 2,752.
- Calibration: Brier score 0.00090 (raw) → 0.00043 (Platt) versus 0.00132 for a constant-prior baseline.
- Amount-aware rule (`p × amount > fee`): cost 2,843 (63.2% saving, 78 alerts) versus 3,021 for the global threshold. Suggestive, but based on only 75 frauds.
- Most important features: V14 (by far), V4, V12, V10, V11; `log_amount` matters little.
- PR-AUC by test slice: 0.88, 0.77, 0.89, 0.52. The last slice has only 11 frauds, so it is a hint of drift at most, not evidence.

Figures: `01_eda.png`, `02_evaluation.png` (PR curves, cost curve, confusion matrix), `03_calibration_importance.png`, `04_model_comparison.png`.

## Limitations
- Only two days of data, so long-term concept drift cannot be studied; metrics are noisy because the test period has ~75 frauds.
- Anonymised PCA features; no card history (velocity, merchant, geography), where real systems gain most.
- The cost model is simplified (no chargebacks, customer friction or fraud rings).
- If `Time` is missing (see note above), hour features are approximate.
- Extensions: SHAP, LightGBM/XGBoost, isotonic calibration, repeated time-series CV, cost-sensitive loss, an analyst-capacity constraint (fixed alerts per day).

## Repository layout
```
fraud_detection.py   # whole pipeline (single script, notebook-safe)
Fraud_Detection_Models.ipynb   # extra models and comparison (needs the script next to it)
requirements.txt
README.md
figures/  results/   # created when you run it
data/                # created when you run it, git-ignored
```
