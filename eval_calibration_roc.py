"""Measured ROC curves and temperature-scaled calibration for TIFS3 (fig2, fig3, Table: ECE).

Uses eval_sabre2's models and scoring so the numbers match its E1 AUROCs. Every
temperature is fitted by NLL on the random_stratified validation sessions and
applied to the test sessions; nothing is fitted on test data.

Outputs:
  results/calibration_roc.json
  TIFS3_Submission/Figures/fig2_roc.{pdf,png}
  TIFS3_Submission/Figures/fig3_calibration.{pdf,png}
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

import eval_sabre2 as E

ROOT = Path(__file__).parent
FIG_DIR = ROOT / "TIFS3_Submission" / "Figures"
SPLITS = ["random_stratified", "family_holdout", "hardware_holdout", "temporal_holdout"]
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log(1 - p)


def fit_temperature(p_val, y_val):
    z = logit(p_val)

    def nll(t):
        q = np.clip(1 / (1 + np.exp(-z / t)), EPS, 1 - EPS)
        return -np.mean(y_val * np.log(q) + (1 - y_val) * np.log(1 - q))

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def scale(p, t):
    return 1 / (1 + np.exp(-logit(p) / t))


def score_matrix(split, subset, beh, know_m, know_lookup, sem_fill):
    beh_m, beh_sc = beh
    X, y, fam = E.load_beh_split(split, subset)
    p_b, sig_b = E.mc_infer_batched(beh_m, beh_sc.transform(X).astype(np.float32))
    Xk = np.stack([know_lookup(f) for f in fam]).astype(np.float32)
    p_k, sig_k = E.mc_infer_batched(know_m, Xk)
    n = len(y)
    p_s = np.full(n, sem_fill[0], np.float32)
    sig_s = np.full(n, sem_fill[1], np.float32)
    p_s2, p_b2, p_k2 = E.peer_consult(p_s, p_b, p_k, sig_s, sig_b, sig_k)
    X6 = np.stack([p_s2, p_b2, p_k2, sig_s, sig_b, sig_k], axis=1).astype(np.float32)
    return {"y": y, "p_b": p_b, "p_mean": E.fuse_mean_bk(p_b2, p_k2), "X6": X6}


def ci95(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": round(float(v.mean()), 4), "ci95_half": round(float(h), 4),
            "values": [round(float(x), 4) for x in v]}


def main():
    os.chdir(ROOT)
    sem_m = E.load_semantic()
    know_m, know_sc = E.load_knowledge()
    _, mlp_sc_ref, _, _ = E.load_decision_mlp()
    know_lookup = E.build_knowledge_lookup(know_m, know_sc)
    sem_fill = E.build_semantic_fill(sem_m)
    sem_fill = (sem_fill[0], float(mlp_sc_ref.mean_[3]))

    # Decision MLP training pool: out-of-fold Behavioural scores, as in eval_sabre2.
    p_b_tr, sig_b_tr, y_tr, fam_tr = E.build_oof_behavioural_scores()
    Xk_tr = np.stack([know_lookup(f) for f in fam_tr]).astype(np.float32)
    p_k_tr, sig_k_tr = E.mc_infer_batched(know_m, Xk_tr)
    n = len(p_b_tr)
    p_s_tr = np.full(n, sem_fill[0], np.float32)
    sig_s_tr = np.full(n, sem_fill[1], np.float32)
    a, b, c = E.peer_consult(p_s_tr, p_b_tr, p_k_tr, sig_s_tr, sig_b_tr, sig_k_tr)
    X_tr = np.stack([a, b, c, sig_s_tr, sig_b_tr, sig_k_tr], axis=1).astype(np.float32)
    y_tr = y_tr.astype(np.float32)

    beh = {s: E.load_behavioral(s) for s in SPLITS}
    val = score_matrix("random_stratified", "val", beh["random_stratified"], know_m, know_lookup, sem_fill)
    test = {s: score_matrix(s, "test", beh[s], know_m, know_lookup, sem_fill) for s in SPLITS}
    rs = test["random_stratified"]

    t_b = fit_temperature(val["p_b"], val["y"])
    t_mean = fit_temperature(val["p_mean"], val["y"])
    res = {
        "behavioural": {"T": round(t_b, 4),
                        "ece_pre": round(E.ece(rs["y"], rs["p_b"]), 4),
                        "ece_post": round(E.ece(rs["y"], scale(rs["p_b"], t_b)), 4)},
        "mean_fusion": {"T": round(t_mean, 4),
                        "ece_pre": round(E.ece(rs["y"], rs["p_mean"]), 4),
                        "ece_post": round(E.ece(rs["y"], scale(rs["p_mean"], t_mean)), 4)},
    }

    mlp_pre, mlp_post, mlp_T, mlp_auroc = [], [], [], {s: [] for s in SPLITS}
    curves_mlp = None
    for seed in range(E.K_SEEDS):
        _, _, _, net, sc = E.train_mlp_variant(X_tr, y_tr, rs["X6"], rs["y"], "ctgan", seed)
        p_val = E.fuse_mlp(net, sc, 1.0, val["X6"])
        t = fit_temperature(p_val, val["y"])
        p_te = E.fuse_mlp(net, sc, 1.0, rs["X6"])
        mlp_T.append(t)
        mlp_pre.append(E.ece(rs["y"], p_te))
        mlp_post.append(E.ece(rs["y"], scale(p_te, t)))
        for s in SPLITS:
            mlp_auroc[s].append(roc_auc_score(test[s]["y"], E.fuse_mlp(net, sc, 1.0, test[s]["X6"])))
        if seed == 0:
            curves_mlp = {s: E.fuse_mlp(net, sc, 1.0, test[s]["X6"]) for s in SPLITS}
            mlp_seed0 = (p_te, t)
        print(f"seed {seed}: T={t:.3f} ECE pre={mlp_pre[-1]:.4f} post={mlp_post[-1]:.4f}")
    res["decision_mlp"] = {"T": ci95(mlp_T), "ece_pre": ci95(mlp_pre), "ece_post": ci95(mlp_post),
                           "auroc": {s: ci95(v) for s, v in mlp_auroc.items()}}
    res["auroc_seed0"] = {s: {"B": round(roc_auc_score(test[s]["y"], test[s]["p_b"]), 4),
                              "mean": round(roc_auc_score(test[s]["y"], test[s]["p_mean"]), 4),
                              "mlp": round(roc_auc_score(test[s]["y"], curves_mlp[s]), 4)}
                         for s in SPLITS}
    (ROOT / "results" / "calibration_roc.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    colours = {"[B]": "#2c7bb6", "[B+K] Mean": "#fdae61", "[S+B+K] MLP": "#d7191c"}

    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.55))
    titles = ["Random-Stratified", "Family Holdout", "Hardware Holdout", "Temporal Holdout"]
    for ax, s, title in zip(axes.flatten(), SPLITS, titles):
        for name, p in [("[B]", test[s]["p_b"]), ("[B+K] Mean", test[s]["p_mean"]),
                        ("[S+B+K] MLP", curves_mlp[s])]:
            fpr, tpr, _ = roc_curve(test[s]["y"], p)
            ax.plot(fpr, tpr, color=colours[name], linewidth=1.0, label=name)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.6)
        ax.set_title(title, fontsize=7, fontweight="bold")
        ax.set_xlabel("FPR", fontsize=6.5); ax.set_ylabel("TPR", fontsize=6.5)
        ax.tick_params(labelsize=5.5); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6, rect=(0, 0.045, 1, 1))
    for ext in ("pdf", "png"):
        plt.savefig(FIG_DIR / f"fig2_roc.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.9, label="Perfect calibration")
    p_mlp, t_mlp = mlp_seed0
    for label, p, style, col in [
        (f"[B] pre-TS, ECE={res['behavioural']['ece_pre']:.3f}", rs["p_b"], "s-", "#2c7bb6"),
        (f"[B+K] Mean pre-TS, ECE={res['mean_fusion']['ece_pre']:.3f}", rs["p_mean"], "^--", "#fdae61"),
        (f"[B+K] Mean post-TS, ECE={res['mean_fusion']['ece_post']:.3f}",
         scale(rs["p_mean"], t_mean), "v--", "#e08c2a"),
        (f"[S+B+K] MLP post-TS, ECE={E.ece(rs['y'], scale(p_mlp, t_mlp)):.3f}",
         scale(p_mlp, t_mlp), "o-", "#d7191c"),
    ]:
        frac, mean_p = calibration_curve(rs["y"], p, n_bins=15, strategy="uniform")
        ax.plot(mean_p, frac, style, color=col, linewidth=1.2, markersize=3.5, label=label)
    ax.set_xlabel("Mean predicted probability", fontsize=8)
    ax.set_ylabel("Fraction of positives", fontsize=8)
    ax.legend(fontsize=5.5, loc="upper left"); ax.tick_params(labelsize=7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    plt.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        plt.savefig(FIG_DIR / f"fig3_calibration.{ext}", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
