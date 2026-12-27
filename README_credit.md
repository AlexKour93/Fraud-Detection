# Credit default prediction

Which customers will not pay their credit card bill next month? I compare 5 models on a public dataset of 24,000 credit card customers (22% defaulted). Everything is in one file, `credit_default.py`.

## Idea

A bank has to decide whom to approve. Two mistakes are possible and they do not cost the same:
approving a customer who defaults costs 5, rejecting a good customer costs 1 (lost profit). These two numbers are my assumption, not part of the data. The cut-off for rejecting is chosen on validation data to minimise this cost.

The data is split randomly into 60% train, 20% validation and 20% test (there is no date in the data). The winner is the model with the best validation AUC. The test set is used once, at the end.

To check whether the winner is really better, the test customers are resampled 1,000 times (bootstrap) and the AUC difference is computed on the same customers for every model.

## Models

Logistic regression, decision tree, random forest, gradient boosting, neural network.

## How to run

    pip install numpy pandas scikit-learn matplotlib
    python credit_default.py

The data is downloaded automatically from GitHub. If you are offline, download the CSV and run `python credit_default.py --data credit.csv` (the target column must be called `default`).
Use `--loss 3` to change the cost of approving a defaulter.

## Output

The table is printed and saved in `results/credit_models.csv`; the figure (ROC curves, AUC with 95% interval, cost saving) is in `figures/credit_models.png`.

## My results

| Model | Test AUC | Cost saving* |
|---|---|---|
| Gradient boosting | 0.780 | 30% |
| Random forest | 0.777 | 29% |
| Neural network | 0.765 | 25% |
| Decision tree | 0.749 | 23% |
| Logistic regression | 0.722 | 19% |

*compared with the best rule without a model (approve everybody or reject everybody).

Winner by validation AUC: random forest. It is clearly better than logistic regression (AUC +0.055, 95% interval +0.040 to +0.070), but not clearly different from gradient boosting (-0.003, interval -0.010 to +0.003). So the real finding is that tree-based models beat logistic regression here, and random forest and gradient boosting are tied.

## Notes

- Costs 5 and 1 are assumptions. A different ratio changes the cut-off and the cost saving.
- The data comes from one bank in Taiwan and has no dates, so I could not test on a later period.
- A bank would also need to explain each decision to the customer. Logistic regression and the decision tree are easier to explain than the other three.
