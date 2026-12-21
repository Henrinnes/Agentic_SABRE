"""Triage policies tuned on validation sessions and scored on test sessions (TIFS3 policy table).

Bayesian TPE and a 4-D grid search get the same search space as
tune_policy_optuna.py, the same objective (balanced accuracy of the alarm
decision, lambda = 0) and the same budget of 300 evaluations. Both are tuned on
the Decision MLP's scores for the random_stratified validation sessions, built
exactly as eval_sabre2 builds test scores (corpus-mean Semantic and Knowledge,
peer consultation, T = 1), and evaluated once on the test sessions. Repeated
for six Decision MLP seeds.

Output: results/triage_val.json
"""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import optuna

import eval_sabre2 as E
from eval_calibration_roc import ci95, score_matrix
from tune_policy_optuna import apply_policy, score_policy

ROOT = Path(__file__).parent
FIXED = {"tau": 0.10, "kappa": 0.10, "tau_high": 0.95, "kappa_low": 0.08}
optuna.logging.set_verbosity(optuna.logging.WARNING)


def bounds(p, s):
    return (float(np.quantile(p, 0.10)), float(np.quantile(p, 0.95)),
            float(np.quantile(s, 0.05)), float(np.quantile(s, 0.90)))


def tune_tpe(p, s, y, n_trials=300):
    p_lo, p_hi, s_lo, s_hi = bounds(p, s)

    def objective(t):
        tau = t.suggest_float("tau", p_lo, p_hi)
        kappa = t.suggest_float("kappa", s_lo, s_hi)
        tau_high = t.suggest_float("tau_high", tau, min(0.999, p_hi + 0.05))
        kappa_low = t.suggest_float("kappa_low", max(1e-4, s_lo * 0.5), kappa)
        return score_policy(p, s, y, tau, kappa, tau_high, kappa_low, 0.0)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value


def tune_grid(p, s, y):
    """5 x 5 x 4 x 3 = 300 points over the TPE search space."""
    p_lo, p_hi, s_lo, s_hi = bounds(p, s)
    best, best_val = None, -np.inf
    for tau, kappa in itertools.product(np.linspace(p_lo, p_hi, 5), np.linspace(s_lo, s_hi, 5)):
        for tau_high in np.linspace(tau, min(0.999, p_hi + 0.05), 4):
            for kappa_low in np.linspace(max(1e-4, s_lo * 0.5), kappa, 3):
                v = score_policy(p, s, y, tau, kappa, tau_high, kappa_low, 0.0)
                if v > best_val:
                    best_val = v
                    best = {"tau": tau, "kappa": kappa, "tau_high": tau_high, "kappa_low": kappa_low}
    return best, best_val


def rates(pol, p, s, y):
    d = apply_policy(p, s, pol["tau"], pol["kappa"], pol["tau_high"], pol["kappa_low"])
    return {"balanced_accuracy": score_policy(p, s, y, pol["tau"], pol["kappa"],
                                              pol["tau_high"], pol["kappa_low"], 0.0),
            "escalation_rate": float((d == "ESCALATE").mean()),
            "ac_rate": float((d == "AUTO_CONTAIN").mean()),
            "allow_rate": float((d == "ALLOW").mean())}


def main():
    os.chdir(ROOT)
    sem_m = E.load_semantic()
    know_m, know_sc = E.load_knowledge()
    _, mlp_sc_ref, _, _ = E.load_decision_mlp()
    know_lookup = E.build_knowledge_lookup(know_m, know_sc)
    sem_fill = E.build_semantic_fill(sem_m)
    sem_fill = (sem_fill[0], float(mlp_sc_ref.mean_[3]))

    p_b_tr, sig_b_tr, y_tr, fam_tr = E.build_oof_behavioural_scores()
    Xk_tr = np.stack([know_lookup(f) for f in fam_tr]).astype(np.float32)
    p_k_tr, sig_k_tr = E.mc_infer_batched(know_m, Xk_tr)
    n = len(p_b_tr)
    p_s_tr = np.full(n, sem_fill[0], np.float32)
    sig_s_tr = np.full(n, sem_fill[1], np.float32)
    a, b, c = E.peer_consult(p_s_tr, p_b_tr, p_k_tr, sig_s_tr, sig_b_tr, sig_k_tr)
    X_tr = np.stack([a, b, c, sig_s_tr, sig_b_tr, sig_k_tr], axis=1).astype(np.float32)

    beh = E.load_behavioral("random_stratified")
    val = score_matrix("random_stratified", "val", beh, know_m, know_lookup, sem_fill)
    test = score_matrix("random_stratified", "test", beh, know_m, know_lookup, sem_fill)
    # sigma_max over the per-sample Behavioural and Knowledge uncertainties, as in eval_sabre2.
    s_val = np.maximum(val["X6"][:, 4], val["X6"][:, 5])
    s_te = np.maximum(test["X6"][:, 4], test["X6"][:, 5])

    per_seed = []
    for seed in range(E.K_SEEDS):
        _, _, _, net, sc = E.train_mlp_variant(X_tr, y_tr.astype(np.float32), test["X6"], test["y"], "ctgan", seed)
        p_val = E.fuse_mlp(net, sc, 1.0, val["X6"])
        p_te = E.fuse_mlp(net, sc, 1.0, test["X6"])
        tpe, tpe_val = tune_tpe(p_val, s_val, val["y"])
        grid, grid_val = tune_grid(p_val, s_val, val["y"])
        row = {"seed": seed,
               "tpe": {"params": tpe, "val_bal_acc": tpe_val, "test": rates(tpe, p_te, s_te, test["y"])},
               "grid": {"params": grid, "val_bal_acc": grid_val, "test": rates(grid, p_te, s_te, test["y"])},
               "fixed": {"params": FIXED, "test": rates(FIXED, p_te, s_te, test["y"])}}
        per_seed.append(row)
        print(seed, {k: {m: round(v, 4) for m, v in row[k]["test"].items()} for k in ("fixed", "grid", "tpe")})

    summary = {k: {m: ci95([r[k]["test"][m] for r in per_seed])
                   for m in ("balanced_accuracy", "escalation_rate", "ac_rate", "allow_rate")}
               for k in ("fixed", "grid", "tpe")}
    for k in ("grid", "tpe"):
        summary[k]["val_bal_acc"] = ci95([r[k]["val_bal_acc"] for r in per_seed])
    out = {"n_val": int(len(val["y"])), "n_test": int(len(test["y"])),
           "summary": summary, "per_seed": per_seed}
    (ROOT / "results" / "triage_val.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
