# Credit-card fraud detection (extreme class imbalance)

**Question.** How well can we rank transactions by fraud risk when only ~0.17% are fraudulent, and how should alerts be triggered so that the *business cost*, not an abstract accuracy, is minimised?

## Data
ULB / Worldline "Credit Card Fraud Detection" dataset: 284,807 transactions over two days, 492 frauds, 28 anonymised PCA components (`V1..V28`), `Time`, `Amount`, `Class`.
The script downloads it from OpenML (`fetch_openml("creditcard")`), or reads `--data path_or_url` (the Kaggle CSV works). It is cached in `data/` (git-ignored; respect the dataset licence and do not commit it).

## Run
```bash
pip install -r requirements.txt
python fraud_detection.py                    # OpenML download
python fraud_detection.py --data creditcard.csv --fee 5
python fraud_detection.py --synthetic        # offline smoke test on simulated data
```
Runtime: a few minutes. Outputs: `figures/*.png`, `results/*.csv`.


### Running in a notebook (Jupyter / Colab)
```python
!pip install imbalanced-learn
%run fraud_detection.py                 # defines everything (does not start the analysis)
main([])                                # real data from OpenML;  main(["--synthetic"]) for a quick offline test
```
To show a figure: `from IPython.display import Image; Image("figures/02_evaluation.png")`

## Method and the reasons for each choice

1. **EDA** (`figures/01_eda.png`): class imbalance, amount distribution by class, fraud rate by hour.
2. **Chronological split, never random.** 60% train / 20% validation / 20% test by `Time`. A random split lets the model see future patterns and neighbours of test
   transactions; fraud tactics also drift. The validation set is used for model selection, hyper-parameters and the alert threshold, so the **test set is touched once**.
3. **Features:** `V1..V28`, `log(1+Amount)`, hour of day as sin/cos (so 23h and 0h are neighbours).
4. **Models**

   | model | purpose |
   |---|---|
   | Dummy (prior) | floor: PR-AUC equals prevalence |
   | Logistic regression, balanced weights | interpretable, strong baseline on PCA features |
   | Logistic regression + SMOTE | oversampling baseline |
   | Gradient boosting (HistGradientBoosting), softened class weights | main model; depth/learning rate tuned on validation PR-AUC |
   | Gradient boosting + SMOTE | tests whether synthetic oversampling helps trees |
   | Isolation Forest | unsupervised anomaly detector (ignores labels); shows what supervision adds |

   SMOTE is applied **only to the training data** (inside an `imblearn` pipeline); applying it before splitting is a classic leak.
5. **Metrics.** Accuracy and ROC-AUC look excellent at this imbalance and hide poor models, so the key metrics are:
   - **PR-AUC (average precision)**: a random model scores the prevalence (~0.002), so values far above that matter.
   - **recall @ precision ≥ 0.8 / 0.5**: how many frauds are caught while keeping alerts mostly correct.
   - **precision @ 100**: quality of the 100 highest-risk alerts (what an analyst team can review).
   - **Cost** (below). ROC-AUC is reported for completeness.
6. **Cost-based threshold.** A missed fraud costs its transaction amount; every alert (true or false) costs a review fee (`--fee`, default 5).
   For each model the threshold is the one that minimises cost **on the validation set**, then it is applied unchanged to the test set. The script also prints the *oracle*
   cost (best threshold chosen on test, not achievable in practice) so you can see how much is lost to threshold transfer. `cost_saving_vs_no_model` compares to flagging nothing.
7. **Calibration and an amount-aware rule.** Platt scaling is fitted on validation to turn scores into probabilities (reliability plot + Brier score). With calibrated probabilities, the
   economically correct rule is *flag if p × amount > fee*: small transactions need a higher fraud probability to justify a review than large ones. It is compared with a single global threshold.
8. **Interpretation.** Permutation importance on the validation set (drop in PR-AUC when a feature is shuffled). `V*` features are anonymised, so this shows *which* signals matter, not what they mean.
9. **Stability** (`results/temporal_stability.csv`): PR-AUC in four consecutive slices of the test period, to expose drift or luck.

## Reading the results
- Expect gradient boosting and logistic regression to be strong on this dataset; boosting is usually ahead on PR-AUC, and Isolation Forest far behind the supervised models.
- SMOTE rarely beats simply weighting the classes for trees; judge it on validation/test PR-AUC and cost, not on a hunch.
- The test period contains only about 100 frauds, so metrics are **noisy**: differences of a few points in PR-AUC are within sampling error. Prefer consistent patterns across metrics and slices.
- The cost saving depends heavily on `--fee`; run it at several values to show sensitivity.

## Limitations
- The data covers only two days, so long-term concept drift cannot be studied; the chronological split still prevents the worst leakage.
- Features are anonymised PCA components; there is no card-level history (velocity, merchant, geography), which is where real systems get most of their gains.
- The cost model is simplified (no chargeback fees, customer friction or fraud-ring effects).
- Possible extensions: SHAP or LightGBM/XGBoost, probability calibration with isotonic regression, repeated time-series CV, a cost-sensitive loss, an analyst-capacity constraint (fixed alerts per day).
- The code was smoke-tested on simulated data (planted signal features were correctly recovered); results on the real data need to be generated by running the script.

## Results (fill in after running)
Paste the model comparison table, the PR curves, the decision-rule table and 3-4 sentences of interpretation here.
