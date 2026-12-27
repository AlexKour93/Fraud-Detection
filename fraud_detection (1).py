#!/usr/bin/env python
"""
Credit-card fraud detection: 13 models, one comparison.

Trains every model on the same data, with the same chronological split (60/20/20 by time) and the same cost-based
evaluation (a missed fraud costs its amount, every alert costs a review fee), then compares them in one table.

Models: Dummy, logistic regression (class weights, SMOTE), Lasso, linear SVM, RBF SVM, decision tree, random forest,
gradient boosting (class weights, SMOTE), neural network, autoencoder, Isolation Forest.

Run it anywhere Python runs:
    python fraud_detection.py                          # downloads the dataset from OpenML
    python fraud_detection.py --data creditcard.csv    # your own file (Kaggle version)
    python fraud_detection.py --synthetic --quick      # 1-minute test on simulated data (not real results)
In Jupyter / Colab / Spyder:    %run fraud_detection.py     then     main([])      (or main(["--quick"]))

Needs: numpy, pandas, scikit-learn, matplotlib (+ imbalanced-learn for the two SMOTE models; skipped if missing).
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))     # silences a harmless joblib message on Windows
import argparse, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                                                       # figures are saved to files
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve, brier_score_loss)
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
except ImportError:
    SMOTE = None

warnings.filterwarnings("ignore")
try:
    ROOT = Path(__file__).resolve().parent
except NameError:                                                           # running inside a notebook
    ROOT = Path.cwd()
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
for p in (DATA, FIG, RES):
    p.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------- data, features, cost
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


def build_features(df):
    X = df[[f"V{i}" for i in range(1, 29)]].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    hour = (df["Time"] / 3600) % 24
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    return X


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


def load_data(args):
    if args.synthetic:
        print("Using SYNTHETIC data (code test only, results are not real).")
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
                df = fetch_openml(data_id=1597, as_frame=True, parser="auto").frame
            except Exception:
                df = fetch_openml("creditcard", version=1, as_frame=True, parser="auto").frame
            df.to_csv(cache, index=False)                                   # cached locally; data/ is git-ignored
    return standardise(df).sort_values("Time", kind="stable").reset_index(drop=True)


def oversample(X, y, ratio, seed):
    """Repeat training frauds until they are `ratio` of the legit count (used for the neural network, which has no class weights)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k = int(ratio * len(neg)) - len(pos)
    if k <= 0:
        return X, y
    idx = np.r_[np.arange(len(y)), rng.choice(pos, k, replace=True)]
    rng.shuffle(idx)
    return X[idx], y[idx]


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Fraud detection: 13 models, one comparison")
    ap.add_argument("--data", help="CSV path or URL (Time, V1..V28, Amount, Class); default = download from OpenML")
    ap.add_argument("--synthetic", action="store_true", help="use simulated data (code test, not real results)")
    ap.add_argument("--fee", type=float, default=5.0, help="cost of reviewing one alert (default 5)")
    ap.add_argument("--quick", action="store_true", help="smaller searches, much faster (for testing)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    SEED, FEE, QUICK = args.seed, args.fee, args.quick
    np.random.seed(SEED)

    # ---------- 1. data and chronological split
    df = load_data(args)
    eda(df)
    X, y, amount = build_features(df), df["Class"].values, df["Amount"].values
    n = len(df); i1, i2 = int(.6 * n), int(.8 * n)
    tr, va, te = slice(0, i1), slice(i1, i2), slice(i2, n)
    ytr, yva, yte = y[tr], y[va], y[te]
    am_va, am_te = amount[va], amount[te]
    scaler = StandardScaler().fit(X.iloc[tr])                               # fitted on TRAIN only
    Xtr, Xva, Xte = (scaler.transform(X.iloc[s]).astype("float32") for s in (tr, va, te))
    feat = list(X.columns)
    print("\n== Chronological split ==")
    for name, yy in [("train", ytr), ("validation", yva), ("test", yte)]:
        print(f"  {name:10s}: {len(yy):>8,} rows, {int(yy.sum()):>4} frauds ({yy.mean():.3%})")
    assert yte.sum() >= 10, "too few frauds in the test period"
    no_model_cost = am_te[yte == 1].sum()
    print(f"  cost of flagging nothing on the test period: {no_model_cost:,.0f}")

    results, scores, proba_models = [], {}, {}

    def register(name, s_val, s_test):
        """Evaluate one model. Higher score = more suspicious (only the ranking matters)."""
        scores[name] = (np.asarray(s_val), np.asarray(s_test))
        thr, _ = best_threshold(yva, s_val, am_va, FEE)                     # alert threshold chosen on VALIDATION
        cost, flag = cost_at(yte, s_test, am_te, FEE, thr)
        results.append({"model": name, "val_PR_AUC": average_precision_score(yva, s_val),
                        "test_PR_AUC": average_precision_score(yte, s_test), "test_ROC_AUC": roc_auc_score(yte, s_test),
                        "recall@prec>=0.8": recall_at_precision(yte, s_test, .8), "precision@100": precision_at_k(yte, s_test, 100),
                        "alerts": int(flag.sum()), "test_cost": cost, "cost_saving": 1 - cost / no_model_cost})
        r = results[-1]
        print(f"  {name:26s} val PR-AUC {r['val_PR_AUC']:.3f} | test PR-AUC {r['test_PR_AUC']:.3f} | alerts {r['alerts']:>4} | cost saving {r['cost_saving']:.1%}")

    w_pos = float(np.sqrt((ytr == 0).sum() / (ytr == 1).sum()))             # softened class weight for the frauds
    print("\n== Training the models (settings are chosen on the validation set) ==")

    # ---------- 2. baselines and linear models
    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    register("Dummy (prior)", dummy.predict_proba(Xva)[:, 1], dummy.predict_proba(Xte)[:, 1])

    m = LogisticRegression(class_weight="balanced", C=0.1, max_iter=3000).fit(Xtr, ytr); proba_models["LogReg (balanced)"] = m
    register("LogReg (balanced)", m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1])

    if SMOTE is not None:
        m = ImbPipeline([("smote", SMOTE(sampling_strategy=0.1, random_state=SEED)), ("m", LogisticRegression(C=0.1, max_iter=3000))]).fit(Xtr, ytr)
        proba_models["LogReg + SMOTE"] = m
        register("LogReg + SMOTE", m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1])
    else:
        print("  (imbalanced-learn not installed: the SMOTE models are skipped; pip install imbalanced-learn)")

    best = (-1, None)                                                       # Lasso = L1 logistic regression
    for C in ([0.002, 0.05] if QUICK else [0.0005, 0.002, 0.01, 0.05, 0.2, 1.0]):
        m = LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced", max_iter=300).fit(Xtr, ytr)
        ap_ = average_precision_score(yva, m.decision_function(Xva))
        if ap_ > best[0]: best = (ap_, m)
    lasso = best[1]
    print(f"  Lasso keeps {int((lasso.coef_ != 0).sum())} of {len(feat)} features")
    register("Lasso logistic (L1)", lasso.decision_function(Xva), lasso.decision_function(Xte))

    best = (-1, None)                                                       # linear SVM
    for C in ([0.01] if QUICK else [0.001, 0.01, 0.1]):
        m = LinearSVC(C=C, class_weight="balanced", dual=False, max_iter=5000).fit(Xtr, ytr)
        ap_ = average_precision_score(yva, m.decision_function(Xva))
        if ap_ > best[0]: best = (ap_, m)
    register("SVM linear", best[1].decision_function(Xva), best[1].decision_function(Xte))

    # ---------- 3. non-linear models
    rng = np.random.default_rng(SEED)                                       # RBF SVM is slow on big data: all frauds + some legit
    sub = np.r_[np.where(ytr == 1)[0], rng.choice(np.where(ytr == 0)[0], 5000 if QUICK else 15000, replace=False)]
    best = (-1, None)
    for C in ([1] if QUICK else [1, 10]):
        for g in (["scale"] if QUICK else ["scale", 0.01]):
            m = SVC(kernel="rbf", C=C, gamma=g, class_weight="balanced").fit(Xtr[sub], ytr[sub])
            ap_ = average_precision_score(yva, m.decision_function(Xva))
            if ap_ > best[0]: best = (ap_, m)
    register("SVM RBF", best[1].decision_function(Xva), best[1].decision_function(Xte))

    best = (-1, None)
    for depth in ([5] if QUICK else [3, 5, 8]):
        for leaf in ([50] if QUICK else [20, 100]):
            m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight="balanced", random_state=SEED).fit(Xtr, ytr)
            ap_ = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
            if ap_ > best[0]: best = (ap_, m)
    proba_models["Decision tree"] = best[1]
    register("Decision tree", best[1].predict_proba(Xva)[:, 1], best[1].predict_proba(Xte)[:, 1])

    m = RandomForestClassifier(n_estimators=100 if QUICK else 200, min_samples_leaf=5, max_features="sqrt",
                               class_weight="balanced_subsample", n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    proba_models["Random forest"] = m
    register("Random forest", m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1])

    def gbm(depth, lr):
        return HistGradientBoostingClassifier(max_depth=depth, learning_rate=lr, max_iter=150 if QUICK else 250,
                                              min_samples_leaf=30, l2_regularization=1.0, random_state=SEED)
    for name, use_smote in [("GBM (weighted)", False), ("GBM + SMOTE", True)]:
        if use_smote and SMOTE is None:
            continue
        best = (-1, None)
        for depth in ([3] if QUICK else [3, 6]):
            for lr in ([0.1] if QUICK else [0.05, 0.1]):
                if use_smote: m = ImbPipeline([("smote", SMOTE(sampling_strategy=0.1, random_state=SEED)), ("m", gbm(depth, lr))]).fit(Xtr, ytr)
                else: m = gbm(depth, lr).fit(Xtr, ytr, sample_weight=np.where(ytr == 1, w_pos, 1.0))
                ap_ = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
                if ap_ > best[0]: best = (ap_, m)
        proba_models[name] = best[1]
        register(name, best[1].predict_proba(Xva)[:, 1], best[1].predict_proba(Xte)[:, 1])

    # ---------- 4. neural network (random search) and autoencoder
    Xos, yos = oversample(Xtr, ytr, 0.05, SEED)                             # frauds repeated in the training data only
    space = {"hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)], "alpha": [1e-5, 1e-4, 1e-3], "learning_rate_init": [1e-3, 3e-4]}
    rng = np.random.default_rng(SEED); best = (-1, None)
    for t in range(2 if QUICK else 6):
        cfg = {k: v[rng.integers(len(v))] for k, v in space.items()}
        m = MLPClassifier(max_iter=20 if QUICK else 40, early_stopping=True, n_iter_no_change=5, random_state=SEED, **cfg).fit(Xos, yos)
        ap_ = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        print(f"    neural network trial {t + 1}: {cfg} -> val PR-AUC {ap_:.3f}")
        if ap_ > best[0]: best = (ap_, m)
    register("Neural network", best[1].predict_proba(Xva)[:, 1], best[1].predict_proba(Xte)[:, 1])

    # autoencoder: learns to rebuild LEGIT transactions; frauds rebuild badly -> large error = suspicious
    ae = MLPRegressor(hidden_layer_sizes=(24, 12, 6, 12, 24), max_iter=15 if QUICK else 30, early_stopping=True,
                      n_iter_no_change=5, random_state=SEED).fit(Xtr[ytr == 0], Xtr[ytr == 0])
    recon = lambda A: ((A - ae.predict(A)) ** 2).mean(axis=1)
    register("Autoencoder (legit-only)", recon(Xva), recon(Xte))

    iso = IsolationForest(n_estimators=100 if QUICK else 300, random_state=SEED, n_jobs=-1).fit(Xtr)
    register("Isolation Forest", -iso.score_samples(Xva), -iso.score_samples(Xte))

    # ---------- 5. comparison of all models
    R = pd.DataFrame(results).set_index("model").sort_values("val_PR_AUC", ascending=False)
    rng = np.random.default_rng(SEED); boot = {k: [] for k in R.index}
    for _ in range(50 if QUICK else 100):                                   # bootstrap: how noisy is the test PR-AUC?
        ii = rng.integers(0, len(yte), len(yte))
        if yte[ii].sum() == 0: continue
        for k in R.index: boot[k].append(average_precision_score(yte[ii], scores[k][1][ii]))
    R["PR_AUC_95%_low"] = [np.percentile(boot[k], 2.5) for k in R.index]
    R["PR_AUC_95%_high"] = [np.percentile(boot[k], 97.5) for k in R.index]
    R.round(4).to_csv(RES / "model_comparison.csv")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print(f"\n== Comparison on the test period (random model PR-AUC = {yte.mean():.4f}; no-model cost = {no_model_cost:,.0f}) ==")
    print(R.round(3).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    for k in R.index:
        p, r_, _ = precision_recall_curve(yte, scores[k][1]); ax[0].plot(r_, p, label=f"{k} ({R.loc[k, 'test_PR_AUC']:.2f})", lw=1.2)
    ax[0].axhline(yte.mean(), c="k", ls=":"); ax[0].set_xlabel("recall"); ax[0].set_ylabel("precision"); ax[0].legend(fontsize=6); ax[0].set_title("Precision-recall curves (test)")
    o = R.sort_values("test_PR_AUC")
    ax[1].barh(o.index, o.test_PR_AUC, xerr=[o.test_PR_AUC - o["PR_AUC_95%_low"], o["PR_AUC_95%_high"] - o.test_PR_AUC], color="#4c78a8", capsize=3)
    ax[1].set_title("Test PR-AUC with bootstrap 95% interval")
    o = R.sort_values("cost_saving"); ax[2].barh(o.index, 100 * o.cost_saving, color="#59a14f"); ax[2].axvline(0, c="k", lw=.8)
    ax[2].set_title(f"Cost saving vs no model (%), review fee = {FEE:g}")
    plt.tight_layout(); plt.savefig(FIG / "02_model_comparison.png", dpi=150); plt.close()

    # ---------- 6. the best probability model in more detail
    best_name = max(proba_models, key=lambda k: R.loc[k, "val_PR_AUC"]); best_model = proba_models[best_name]
    sv, st = scores[best_name]
    print(f"\n== Best model by validation PR-AUC (among models with probabilities): {best_name} ==")
    thr, _ = best_threshold(yva, sv, am_va, FEE); cost_thr, flag_thr = cost_at(yte, st, am_te, FEE, thr)
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    platt = LogisticRegression(C=1e6).fit(logit(sv).reshape(-1, 1), yva)      # calibration fitted on validation
    p_te = platt.predict_proba(logit(st).reshape(-1, 1))[:, 1]
    flag_amt = p_te * am_te > FEE                                            # flag when the expected avoided loss exceeds the fee
    cost_amt = am_te[(yte == 1) & ~flag_amt].sum() + FEE * flag_amt.sum()
    rules = pd.DataFrame({"rule": ["no model", "global threshold (chosen on validation)", "amount-aware: p x amount > fee"],
                          "test_cost": [no_model_cost, cost_thr, cost_amt], "alerts": [0, int(flag_thr.sum()), int(flag_amt.sum())]})
    rules["saving_vs_no_model"] = 1 - rules.test_cost / no_model_cost
    rules.to_csv(RES / "decision_rules.csv", index=False); print(rules.round(3).to_string(index=False))
    print(f"Brier score (test): raw {brier_score_loss(yte, st):.5f} | calibrated {brier_score_loss(yte, p_te):.5f} | constant baseline {brier_score_loss(yte, np.full(len(st), yva.mean())):.5f}")

    pi = permutation_importance(best_model, Xva, yva, scoring="average_precision", n_repeats=3, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=feat).sort_values(ascending=False)
    imp.to_csv(RES / "feature_importance.csv", header=["PR_AUC_drop"])
    print("most important features:", ", ".join(f"{k} ({v:.3f})" for k, v in imp.head(6).items()))
    chunks = np.array_split(np.arange(len(st)), 4)
    stab = pd.DataFrame([{"slice": i + 1, "frauds": int(yte[c].sum()), "PR_AUC": average_precision_score(yte[c], st[c]) if yte[c].sum() > 0 else np.nan} for i, c in enumerate(chunks)])
    stab.to_csv(RES / "stability_over_time.csv", index=False)
    print("PR-AUC in 4 consecutive slices of the test period:", ", ".join(f"{v:.2f}" for v in stab.PR_AUC), "(frauds per slice:", ", ".join(map(str, stab.frauds)) + ")")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    fr, mp = calibration_curve(yte, p_te, n_bins=8, strategy="quantile")
    ax[0].plot(mp, fr, "o-"); lim = max(mp.max(), fr.max()); ax[0].plot([0, lim], [0, lim], "k:")
    ax[0].set_xlabel("predicted probability"); ax[0].set_ylabel("observed fraud rate"); ax[0].set_title(f"Calibration (test) - {best_name}")
    ax[1].barh(imp.index[:12][::-1], imp.values[:12][::-1], color="#d1495b"); ax[1].set_title("Permutation importance (validation PR-AUC drop)")
    plt.tight_layout(); plt.savefig(FIG / "03_best_model_details.png", dpi=150); plt.close()

    print("\nDone. Tables are in results/, figures in figures/.")
    try:                                                                    # show the figures when running in Jupyter / Colab / Spyder console
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import Image, display
            for f in sorted(FIG.glob("0*.png")):
                display(Image(filename=str(f)))
    except ImportError:
        pass


if __name__ == "__main__":
    import sys
    main([] if "ipykernel" in sys.modules else None)
