#!/usr/bin/env python
"""
Credit-card fraud detection on highly imbalanced, time-ordered data.

EDA -> strict chronological train/validation/test split -> baselines, logistic regression, gradient boosting,
SMOTE variants and an unsupervised Isolation Forest -> PR-AUC / recall@precision / precision@k ->
cost-based threshold (missed fraud costs the amount, every alert costs a review fee) -> calibration ->
permutation importance -> temporal stability.

Usage
-----
    python fraud_detection.py                       # downloads 'creditcard' (ULB dataset) from OpenML
    python fraud_detection.py --data creditcard.csv # local path or URL (columns Time, V1..V28, Amount, Class)
    python fraud_detection.py --synthetic           # offline smoke test on simulated data
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))   # silences the joblib "physical cores / wmic" message on Windows
import argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve, brier_score_loss,
                             confusion_matrix)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", message=".*physical cores.*")
try:
    ROOT = Path(__file__).resolve().parent
except NameError:          # running inside a notebook (Jupyter / Colab)
    ROOT = Path.cwd()
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
for p in (DATA, FIG, RES):
    p.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------- data
def synthetic_data(seed=42, n=120_000, fraud_rate=0.003):
    """Simulated look-alike of the ULB data (code test only). Fraud is a mixture of two patterns and drifts over time."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 172_800, n))
    y = (rng.random(n) < fraud_rate * (0.5 + 1.0 * (t / 3600 % 24 < 6))).astype(int)   # more fraud at night
    X = rng.normal(size=(n, 28))
    f = y == 1
    drift = 1 - 0.3 * t[f] / t.max()                                                   # pattern weakens over time
    X[f, 2] += 2.0 * drift; X[f, 3] += 1.5 * drift; X[f, 9] -= 2.0 * drift; X[f, 13] -= 2.5 * drift
    half = rng.random(f.sum()) < 0.4
    idx = np.where(f)[0]
    X[idx[half], 0] *= -2.5; X[idx[half], 11] -= 2.0                                    # second fraud pattern
    amt = np.exp(rng.normal(3.3, 1.3, n)); amt[f] = np.exp(rng.normal(4.0, 1.6, f.sum()))
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", t); df["Amount"] = amt.round(2); df["Class"] = y
    return df


def standardise(df):
    """Make column names uniform whatever the source (Kaggle CSV, OpenML, local file)."""
    df = df.copy()
    df.columns = [str(c).strip().strip("'\"") for c in df.columns]
    low = {c.lower(): c for c in df.columns}
    ren = {}
    for want in ["Time", "Amount", "Class"] + [f"V{i}" for i in range(1, 29)]:
        if want not in df.columns and want.lower() in low:
            ren[low[want.lower()]] = want
    if "Class" not in df.columns and "Class" not in ren.values():
        for alt in ("class", "target", "fraud", "is_fraud", "label"):
            if alt in low:
                ren[low[alt]] = "Class"; break
    df = df.rename(columns=ren)
    if "Time" not in df.columns:
        print("WARNING: no 'Time' column found -> using row order as time (the original dataset is already chronological).")
        df.insert(0, "Time", np.arange(len(df), dtype=float) * (172_792 / max(len(df) - 1, 1)))
    missing = [c for c in ["Amount", "Class"] + [f"V{i}" for i in range(1, 29)] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}. Columns present: {list(df.columns)[:40]}")
    df["Class"] = pd.to_numeric(df["Class"].astype(str).str.replace("'", "", regex=False), errors="raise").astype(int)
    return df


def load_data(args):
    if args.synthetic:
        print("Using SYNTHETIC data (code test only, results are not real fraud-detection results).")
        return synthetic_data(args.seed)
    if args.data:
        df = pd.read_csv(args.data)
    else:
        cache = DATA / "creditcard.csv"
        if cache.exists():
            df = pd.read_csv(cache)
        else:
            from sklearn.datasets import fetch_openml
            try:
                df = fetch_openml(data_id=1597, as_frame=True, parser="auto").frame     # ULB credit-card fraud on OpenML
            except Exception:
                df = fetch_openml("creditcard", version=1, as_frame=True, parser="auto").frame
            print("OpenML columns:", list(df.columns)[:8], "...", list(df.columns)[-3:])
            df.to_csv(cache, index=False)       # cached locally; data/ is git-ignored
    df = standardise(df)
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def build_features(df):
    X = df[[f"V{i}" for i in range(1, 29)]].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    hour = (df["Time"] / 3600) % 24
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    return X


# ----------------------------------------------------------------------------- EDA
def eda(df):
    n, k = len(df), int(df.Class.sum())
    print(f"\n== Data: {n:,} transactions, {k} frauds ({k / n:.4%}); duplicated rows: {int(df.duplicated().sum())}; missing: {int(df.isna().sum().sum())}")
    print("Amount (median / mean / max): legit {:.2f}/{:.2f}/{:.0f}   fraud {:.2f}/{:.2f}/{:.0f}".format(
        df[df.Class == 0].Amount.median(), df[df.Class == 0].Amount.mean(), df[df.Class == 0].Amount.max(),
        df[df.Class == 1].Amount.median(), df[df.Class == 1].Amount.mean(), df[df.Class == 1].Amount.max()))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ax[0].bar(["legit", "fraud"], [n - k, k], color=["#4c78a8", "#d1495b"]); ax[0].set_yscale("log"); ax[0].set_title(f"Class counts (log scale) - fraud {k / n:.3%}")
    bins = np.logspace(-1, np.log10(df.Amount.max() + 1), 50)
    ax[1].hist(df[df.Class == 0].Amount.clip(lower=.1), bins=bins, alpha=.6, density=True, label="legit")
    ax[1].hist(df[df.Class == 1].Amount.clip(lower=.1), bins=bins, alpha=.6, density=True, label="fraud")
    ax[1].set_xscale("log"); ax[1].set_title("Transaction amount"); ax[1].legend()
    hr = ((df.Time / 3600) % 24).astype(int)
    rate = df.groupby(hr).Class.mean()
    ax[2].bar(rate.index, rate.values * 100, color="#d1495b"); ax[2].set_title("Fraud rate by hour of day (%)"); ax[2].set_xlabel("hour")
    plt.tight_layout(); plt.savefig(FIG / "01_eda.png", dpi=150); plt.close()


# ----------------------------------------------------------------------------- metrics & cost
def recall_at_precision(y, s, p_min):
    p, r, _ = precision_recall_curve(y, s)
    ok = p >= p_min
    return r[ok].max() if ok.any() else 0.0


def precision_at_k(y, s, k):
    return y[np.argsort(-s)[:k]].mean()


def cost_curve(y, s, amount, fee):
    """Cost of flagging the top-k scores for every k. Missed fraud costs its amount; every alert costs `fee`."""
    order = np.argsort(-s)
    caught = np.concatenate([[0], np.cumsum((amount * y)[order])])
    k = np.arange(len(s) + 1)
    return fee * k + (amount * y).sum() - caught, s[order]


def best_threshold(y, s, amount, fee):
    cost, sorted_s = cost_curve(y, s, amount, fee)
    k = int(np.argmin(cost))
    return (np.inf if k == 0 else sorted_s[k - 1]), cost[k]


def cost_at(y, s, amount, fee, thr):
    flag = s >= thr
    return amount[(y == 1) & ~flag].sum() + fee * flag.sum(), flag


# ----------------------------------------------------------------------------- models
def hgb(depth, lr, seed):
    return HistGradientBoostingClassifier(max_depth=depth, learning_rate=lr, max_iter=250, min_samples_leaf=30,
                                          l2_regularization=1.0, random_state=seed)


def fit_models(Xtr, ytr, Xva, yva, seed):
    """Fit every candidate on TRAIN only; small hyper-parameter grids for the boosters are tuned on VALIDATION PR-AUC."""
    w_pos = np.sqrt((ytr == 0).sum() / (ytr == 1).sum())          # softened class weight
    sw = np.where(ytr == 1, w_pos, 1.0)
    smote = lambda: SMOTE(sampling_strategy=0.1, k_neighbors=5, random_state=seed)
    fitted, info = {}, {}

    fitted["Dummy (prior)"] = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    fitted["LogReg (balanced)"] = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(class_weight="balanced", C=0.1, max_iter=3000))]).fit(Xtr, ytr)
    fitted["LogReg + SMOTE"] = ImbPipeline([("sc", StandardScaler()), ("smote", smote()), ("m", LogisticRegression(C=0.1, max_iter=3000))]).fit(Xtr, ytr)

    for name, use_smote in [("GBM (weighted)", False), ("GBM + SMOTE", True)]:
        best = (-1, None, None)
        for depth in (3, 6):
            for lr in (0.05, 0.1):
                if use_smote:
                    m = ImbPipeline([("smote", smote()), ("m", hgb(depth, lr, seed))]).fit(Xtr, ytr)
                else:
                    m = hgb(depth, lr, seed).fit(Xtr, ytr, sample_weight=sw)
                ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
                if ap > best[0]:
                    best = (ap, m, dict(max_depth=depth, learning_rate=lr))
        fitted[name], info[name] = best[1], best[2]
    iso = IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1).fit(Xtr)    # unsupervised: ignores labels
    fitted["Isolation Forest"] = iso
    return fitted, info


def score(model, X):
    if isinstance(model, IsolationForest):
        return -model.score_samples(X)
    return model.predict_proba(X)[:, 1]


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV path or URL (Time, V1..V28, Amount, Class)"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--fee", type=float, default=5.0, help="cost of manually reviewing one alert (currency units)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    df = load_data(args)
    eda(df)
    X, y, amount = build_features(df), df["Class"].values, df["Amount"].values

    # ---- chronological split (never random): 60% train / 20% validation / 20% test
    n = len(df); i1, i2 = int(.6 * n), int(.8 * n)
    sl = {"train": slice(0, i1), "val": slice(i1, i2), "test": slice(i2, n)}
    Xs = {k: X.iloc[s] for k, s in sl.items()}; ys = {k: y[s] for k, s in sl.items()}; am = {k: amount[s] for k, s in sl.items()}
    print("\n== Chronological split ==")
    for k in sl:
        print(f"  {k:5s}: {len(ys[k]):>8,} rows, {int(ys[k].sum()):>4} frauds ({ys[k].mean():.4%}), time {df.Time.iloc[sl[k]].min()/3600:.0f}h-{df.Time.iloc[sl[k]].max()/3600:.0f}h")
    assert ys["test"].sum() >= 10, "too few frauds in the test period"

    fitted, info = fit_models(Xs["train"], ys["train"], Xs["val"], ys["val"], args.seed)
    print("\nselected boosting hyper-parameters (validation PR-AUC):", info)

    # ---- evaluation
    fee = args.fee
    no_model_cost = am["test"][ys["test"] == 1].sum()
    rows, S = [], {}
    for name, m in fitted.items():
        sv, st = score(m, Xs["val"]), score(m, Xs["test"])
        S[name] = (sv, st)
        thr, _ = best_threshold(ys["val"], sv, am["val"], fee)            # threshold chosen on VALIDATION only
        c, flag = cost_at(ys["test"], st, am["test"], fee, thr)
        orc = best_threshold(ys["test"], st, am["test"], fee)[1]           # oracle (not achievable) for reference
        rows.append({"model": name, "val_PR_AUC": average_precision_score(ys["val"], sv),
                     "test_PR_AUC": average_precision_score(ys["test"], st), "test_ROC_AUC": roc_auc_score(ys["test"], st),
                     "recall@precision>=0.8": recall_at_precision(ys["test"], st, .8), "recall@precision>=0.5": recall_at_precision(ys["test"], st, .5),
                     "precision@100": precision_at_k(ys["test"], st, 100), "alerts_at_val_thr": int(flag.sum()),
                     "test_cost": c, "cost_saving_vs_no_model": 1 - c / no_model_cost, "oracle_cost": orc})
    R = pd.DataFrame(rows).set_index("model").sort_values("val_PR_AUC", ascending=False)
    R.to_csv(RES / "model_comparison_test.csv")
    pd.set_option("display.width", 250)
    print(f"\n== Test results (prevalence = PR-AUC of a random model = {ys['test'].mean():.4f}; no-model cost = {no_model_cost:,.0f}) ==")
    print(R.round(4).to_string())

    # ---- summary diagram: model comparison on the test period
    order = R.sort_values("test_PR_AUC").index
    colors = ["#d1495b" if m == R.drop(index=["Isolation Forest", "Dummy (prior)"]).index[0] else "#4c78a8" for m in order]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].barh(order, R.loc[order, "test_PR_AUC"], color=colors)
    ax[0].axvline(ys["test"].mean(), c="k", ls=":", lw=1); ax[0].set_title("PR-AUC on test (dotted = random model)")
    ax[1].barh(order, R.loc[order, "recall@precision>=0.8"], color=colors); ax[1].set_xlim(0, 1)
    ax[1].set_title("Share of frauds caught at precision >= 0.8"); ax[1].set_yticklabels([])
    ax[2].barh(order, 100 * R.loc[order, "cost_saving_vs_no_model"], color=colors); ax[2].axvline(0, c="k", lw=.8)
    ax[2].set_title(f"Cost saving vs no model (%), review fee = {fee:g}"); ax[2].set_yticklabels([])
    ax[0].set_xlim(0, R["test_PR_AUC"].max() * 1.15); ax[2].set_xlim(min(0, 100 * R["cost_saving_vs_no_model"].min()) - 5, 100)
    for a in ax:
        for p in a.patches:
            a.text(p.get_width(), p.get_y() + p.get_height() / 2, f" {p.get_width():.2f}", va="center", fontsize=8)
    plt.suptitle("Model comparison (red = model selected on validation PR-AUC)"); plt.tight_layout()
    plt.savefig(FIG / "04_model_comparison.png", dpi=150); plt.close()

    best_name = R.drop(index=["Isolation Forest", "Dummy (prior)"]).index[0]      # chosen on VALIDATION PR-AUC, not on test
    print(f"\nbest supervised model by validation PR-AUC: {best_name}")
    sv, st = S[best_name]

    # ---- PR curves
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for name in R.index:
        p, r_, _ = precision_recall_curve(ys["test"], S[name][1]); ax[0].plot(r_, p, label=f"{name} (AP={R.loc[name, 'test_PR_AUC']:.3f})")
    ax[0].axhline(ys["test"].mean(), c="k", ls=":", lw=.8); ax[0].set_xlabel("recall"); ax[0].set_ylabel("precision"); ax[0].legend(fontsize=7); ax[0].set_title("Precision-recall curves (test)")

    # ---- cost curve for the best model
    for lab, yy, ss, aa, c in [("validation", ys["val"], sv, am["val"], "C0"), ("test", ys["test"], st, am["test"], "C3")]:
        cost, _ = cost_curve(yy, ss, aa, fee); kmax = min(len(cost), 3000)
        ax[1].plot(np.arange(kmax), cost[:kmax] / cost[0], c=c, label=lab)
    thr, _ = best_threshold(ys["val"], sv, am["val"], fee)
    k_val = int((st >= thr).sum()); ax[1].axvline(k_val, c="k", ls="--", lw=.8, label=f"val-optimal threshold ({k_val} alerts on test)")
    ax[1].set_xlabel("number of alerts (top-scored transactions flagged)"); ax[1].set_ylabel("cost / cost of flagging nothing"); ax[1].legend(fontsize=8)
    ax[1].set_title(f"Cost curve - {best_name}, review fee = {fee:g}")

    # ---- confusion matrix at the validation-optimal threshold
    cm = confusion_matrix(ys["test"], st >= thr)
    ax[2].imshow(np.log1p(cm), cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13)
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["not flagged", "flagged"]); ax[2].set_yticks([0, 1]); ax[2].set_yticklabels(["legit", "fraud"])
    ax[2].set_title("Test confusion matrix at validation-optimal threshold")
    plt.tight_layout(); plt.savefig(FIG / "02_evaluation.png", dpi=150); plt.close()

    # ---- calibration (Platt scaling fitted on VALIDATION) and an amount-aware decision rule
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    platt = LogisticRegression(C=1e6).fit(logit(sv).reshape(-1, 1), ys["val"])
    p_te = platt.predict_proba(logit(st).reshape(-1, 1))[:, 1]
    print(f"\nBrier score (test): raw {brier_score_loss(ys['test'], st):.5f} | Platt-calibrated {brier_score_loss(ys['test'], p_te):.5f} "
          f"| constant-prior baseline {brier_score_loss(ys['test'], np.full(len(st), ys['val'].mean())):.5f}")
    flag_amt = p_te * am["test"] > fee            # flag when expected avoided loss exceeds the review cost
    cost_amt = am["test"][(ys["test"] == 1) & ~flag_amt].sum() + fee * flag_amt.sum()
    cost_thr = cost_at(ys["test"], st, am["test"], fee, thr)[0]
    rule = pd.DataFrame({"rule": ["no model", "global threshold (cost-optimal on validation)", "amount-aware: calibrated p * amount > fee"],
                         "test_cost": [no_model_cost, cost_thr, cost_amt],
                         "alerts": [0, k_val, int(flag_amt.sum())]})
    rule["saving_vs_no_model"] = 1 - rule.test_cost / no_model_cost
    rule.to_csv(RES / "decision_rules.csv", index=False)
    print("\n== Decision rules on the test period ==\n", rule.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    fr, mp = calibration_curve(ys["test"], p_te, n_bins=8, strategy="quantile")
    ax[0].plot(mp, fr, "o-", label="Platt-calibrated"); ax[0].plot([0, max(mp.max(), fr.max())], [0, max(mp.max(), fr.max())], "k:", label="perfect")
    ax[0].set_xlabel("mean predicted probability"); ax[0].set_ylabel("observed fraud rate"); ax[0].set_title("Reliability (test, quantile bins)"); ax[0].legend()

    # ---- permutation importance on VALIDATION (no test snooping)
    pi = permutation_importance(fitted[best_name], Xs["val"], ys["val"], scoring="average_precision", n_repeats=5, random_state=args.seed, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
    imp.to_csv(RES / "permutation_importance_val.csv", header=["PR_AUC_drop"])
    ax[1].barh(imp.index[:12][::-1], imp.values[:12][::-1], color="#d1495b"); ax[1].set_title(f"Permutation importance (validation PR-AUC drop) - {best_name}")
    plt.tight_layout(); plt.savefig(FIG / "03_calibration_importance.png", dpi=150); plt.close()
    print("\ntop features:", ", ".join(f"{k} ({v:.3f})" for k, v in imp.head(8).items()))

    # ---- temporal stability of the best model: PR-AUC in 4 consecutive slices of the test period
    chunks = np.array_split(np.arange(len(st)), 4)
    stab = pd.DataFrame([{"slice": i + 1, "frauds": int(ys["test"][c].sum()), "prevalence": ys["test"][c].mean(),
                          "PR_AUC": average_precision_score(ys["test"][c], st[c]) if ys["test"][c].sum() > 0 else np.nan} for i, c in enumerate(chunks)])
    stab.to_csv(RES / "temporal_stability.csv", index=False)
    print("\n== Stability across the test period ==\n", stab.round(4).to_string(index=False))
    print("\nDone. Tables in results/, figures in figures/.")
    try:                                              # display all figures when running in Jupyter / Colab
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import Image, display
            for f in sorted(FIG.glob("*.png")):
                print(f.name); display(Image(filename=str(f)))
    except ImportError:
        pass


if __name__ == "__main__":
    import sys
    main([] if "ipykernel" in sys.modules else None)
