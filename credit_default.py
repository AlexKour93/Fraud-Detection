"""
Credit default prediction: which customers will not pay next month?
5 models are compared on the same data, with accuracy (ROC-AUC) and a simple business cost.

    python credit_default.py
    python credit_default.py --data credit.csv
"""
import argparse
import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, roc_curve

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
warnings.filterwarnings("ignore")
URL = "https://raw.githubusercontent.com/pycaret/pycaret/master/datasets/credit.csv"
try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)


def best_cost(y, p, loss):
    """Cost per customer of the best cut-off. Approving a defaulter costs `loss`, rejecting a good customer costs 1."""
    cuts = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    costs = [(loss * ((p < c) & (y == 1)).sum() + ((p >= c) & (y == 0)).sum()) / len(y) for c in cuts]
    return cuts[int(np.argmin(costs))], min(costs)


def cost_at(y, p, cut, loss):
    return (loss * ((p < cut) & (y == 1)).sum() + ((p >= cut) & (y == 0)).sum()) / len(y)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=URL, help="CSV file or link (default: public credit default data)")
    ap.add_argument("--loss", type=float, default=5.0, help="cost of approving a customer who defaults (default 5)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    np.random.seed(args.seed)

    df = pd.read_csv(args.data)
    df = df.rename(columns={"default.payment.next.month": "default", "default payment next month": "default"})
    df = df.drop(columns=[c for c in df.columns if c.upper() == "ID"])
    y = df.pop("default").values
    print(f"{len(df):,} customers, {y.mean():.1%} defaulted, {df.shape[1]} features")

    Xtr, Xrest, ytr, yrest = train_test_split(df, y, test_size=0.4, stratify=y, random_state=args.seed)
    Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=0.5, stratify=yrest, random_state=args.seed)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)

    models = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Decision tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=args.seed),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=args.seed),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=args.seed),
        "Neural network": MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=200, early_stopping=True, random_state=args.seed),
    }
    p_va, p_te = {}, {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p_va[name], p_te[name] = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]

    # baseline without a model: approve everybody or reject everybody, whichever is cheaper
    no_model = min(args.loss * yte.mean(), 1 - yte.mean())
    rows = []
    for name in models:
        cut, _ = best_cost(yva, p_va[name], args.loss)
        rows.append({"model": name, "val_AUC": roc_auc_score(yva, p_va[name]), "test_AUC": roc_auc_score(yte, p_te[name]),
                     "test_cost": cost_at(yte, p_te[name], cut, args.loss), "rejected_%": 100 * (p_te[name] >= cut).mean()})
    R = pd.DataFrame(rows).set_index("model").sort_values("val_AUC", ascending=False)
    R["cost_saving_%"] = 100 * (1 - R.test_cost / no_model)

    # bootstrap: the same random customers are used for every model
    rng = np.random.default_rng(args.seed)
    B = 1000
    boot = {k: np.empty(B) for k in R.index}
    for b in range(B):
        i = rng.integers(0, len(yte), len(yte))
        for k in R.index:
            boot[k][b] = roc_auc_score(yte[i], p_te[k][i])
    R["AUC_low"] = [np.percentile(boot[k], 2.5) for k in R.index]
    R["AUC_high"] = [np.percentile(boot[k], 97.5) for k in R.index]
    R.round(4).to_csv(RES / "credit_models.csv")

    pd.set_option("display.width", 200)
    print(f"\nTest results (cost per customer if no model is used: {no_model:.3f}; approving a defaulter costs {args.loss:g}, rejecting a good customer 1)")
    print(R.round(3).to_string())

    winner, runner = R.index[0], R.index[1]
    print(f"\nWinner (best validation AUC): {winner}")
    for other, label in [("Logistic regression", "the simple logistic regression"), (runner, "the runner-up")]:
        if other == winner:
            continue
        d = boot[winner] - boot[other]
        lo, hi = np.percentile(d, [2.5, 97.5])
        verdict = "clearly better" if lo > 0 else ("clearly worse" if hi < 0 else "not clearly different")
        print(f"  AUC difference vs {label} ({other}): {d.mean():+.4f}  (95% interval {lo:+.4f} to {hi:+.4f})  -> {verdict}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for k in R.index:
        f, t, _ = roc_curve(yte, p_te[k])
        ax[0].plot(f, t, label=f"{k} ({R.loc[k, 'test_AUC']:.3f})")
    ax[0].plot([0, 1], [0, 1], "k:")
    ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC curves (test)")
    ax[0].legend(fontsize=8)
    o = R.sort_values("test_AUC")
    ax[1].barh(o.index, o.test_AUC, xerr=[o.test_AUC - o.AUC_low, o.AUC_high - o.test_AUC], color="#4c78a8", capsize=3)
    ax[1].set_xlim(o.AUC_low.min() - 0.02, o.AUC_high.max() + 0.01)
    ax[1].set_title("Test AUC with 95% interval")
    o = R.sort_values("cost_saving_%")
    ax[2].barh(o.index, o["cost_saving_%"], color="#59a14f")
    ax[2].set_title("Cost saving vs best rule without a model (%)")
    plt.tight_layout()
    plt.savefig(FIG / "credit_models.png", dpi=150)
    plt.close()
    print("\nSaved: results/credit_models.csv, figures/credit_models.png")


if __name__ == "__main__":
    import sys
    main([] if "ipykernel" in sys.modules else None)
