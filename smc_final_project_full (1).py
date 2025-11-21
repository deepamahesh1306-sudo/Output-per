#!/usr/bin/env python3
"""
smc_final_project_full.py
Full SMC + BO project:
 - Saves dataset CSV, convergence plots, report and best-params JSON.
 - Implements SMC optimizer with stratified/systematic resampling.
 - Compares with GP-based BO (skopt) if installed.
Usage:
    python smc_final_project_full.py
Dependencies:
    pip install xgboost scikit-optimize matplotlib pandas scikit-learn
"""
import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# Try to import XGBoost; fallback to sklearn's RandomForest if missing (keeps script runnable).
USE_XGBOOST = True
try:
    from xgboost import XGBRegressor
except Exception:
    USE_XGBOOST = False
    from sklearn.ensemble import RandomForestRegressor
    print("WARNING: xgboost not available. Falling back to RandomForestRegressor for evaluation.")

# Optional: skopt (Gaussian Process based BO)
try:
    from skopt import gp_minimize
    from skopt.space import Real, Integer
    from skopt.utils import use_named_args
    SKOPT_AVAILABLE = True
except Exception:
    SKOPT_AVAILABLE = False

# ----------------------------
# Output folder
# ----------------------------
OUTPUT_DIR = "smc_project_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# Configurable parameters (change for more accuracy or speed)
# ----------------------------
N_PARTICLES = 16        # reduce to 10 for even faster runs
N_ITERATIONS = 8        # reduce to 5 for quick debug
RESAMPLE_THRESHOLD = 0.5
SIGMA = 0.08            # proposal scale (relative)

BO_CALLS = 18           # set to 0 to skip BO baseline

# XGBoost config (fast on CPU)
XGB_CONFIG = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "n_jobs": -1,
    "verbosity": 0
}

# ----------------------------
# Search space
# ----------------------------
SEARCH_SPACE = {
    "n_estimators": (50, 400),
    "max_depth": (2, 12),
    "learning_rate": (0.01, 0.3),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.5, 1.0)
}
PARAM_NAMES = list(SEARCH_SPACE.keys())

# ----------------------------
# Utility functions
# ----------------------------
def save_dataset_csv(X, y, feature_names, path):
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    df.to_csv(path, index=False)

def vector_to_param_dict(vec):
    return {k: float(v) for k, v in zip(PARAM_NAMES, vec)}

# ----------------------------
# Model evaluation
# ----------------------------
def build_model_from_params(params_dict):
    if USE_XGBOOST:
        return XGBRegressor(
            n_estimators=int(round(params_dict["n_estimators"])),
            max_depth=int(round(params_dict["max_depth"])),
            learning_rate=float(params_dict["learning_rate"]),
            subsample=float(params_dict["subsample"]),
            colsample_bytree=float(params_dict["colsample_bytree"]),
            **XGB_CONFIG
        )
    else:
        # Fallback: RandomForestRegressor tuned roughly
        return RandomForestRegressor(
            n_estimators=max(10, int(round(params_dict["n_estimators"]//4))),  # RF is heavier, reduce trees
            max_depth=int(round(params_dict["max_depth"])),
            n_jobs=-1
        )

def evaluate(params_vector, X_train, X_val, y_train, y_val):
    p = dict(zip(PARAM_NAMES, params_vector))
    model = build_model_from_params(p)
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    mse = mean_squared_error(y_val, pred)
    return mse

# ----------------------------
# Resampling (stratified & systematic)
# ----------------------------
def stratified_resampling(weights):
    N = len(weights)
    positions = (np.random.rand(N) + np.arange(N)) / N
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    indexes = np.zeros(N, dtype=int)
    i, j = 0, 0
    while i < N:
        if positions[i] < cumsum[j]:
            indexes[i] = j
            i += 1
        else:
            j += 1
    return indexes

def systematic_resampling(weights):
    N = len(weights)
    u0 = np.random.rand() / N
    positions = u0 + np.arange(N) / N
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    indexes = np.zeros(N, dtype=int)
    i, j = 0, 0
    while i < N:
        if positions[i] < cumsum[j]:
            indexes[i] = j
            i += 1
        else:
            j += 1
    return indexes

# ----------------------------
# SMC optimizer
# ----------------------------
class SMCOptimizer:
    def __init__(self, n_particles=16, sigma=0.08, resample_threshold=0.5, resample_method="stratified"):
        self.n_particles = int(n_particles)
        self.sigma = sigma
        self.resample_threshold = resample_threshold
        if resample_method not in ("stratified", "systematic"):
            raise ValueError("resample_method must be 'stratified' or 'systematic'")
        self.resample_method = resample_method

    def sample_prior(self):
        return np.array([np.random.uniform(*SEARCH_SPACE[name]) for name in PARAM_NAMES], dtype=float)

    def propose(self, particle):
        new = particle.copy()
        for i, name in enumerate(PARAM_NAMES):
            low, high = SEARCH_SPACE[name]
            step = self.sigma * (high - low)
            new[i] += np.random.normal(0, step)
            new[i] = np.clip(new[i], low, high)
        return new

    def weights_from_scores(self, scores):
        s = np.array(scores)
        beta = 1.0 / (np.std(s) + 1e-9)
        logits = -(s - s.min()) * beta
        logits = logits - logits.max()
        W = np.exp(logits)
        W = W / (np.sum(W) + 1e-12)
        return W

    def resample(self, particles, weights):
        if self.resample_method == "stratified":
            idx = stratified_resampling(weights)
        else:
            idx = systematic_resampling(weights)
        return particles[idx], np.ones(self.n_particles) / self.n_particles

    def optimize(self, X_train, X_val, y_train, y_val, n_iterations=8, verbose=True):
        particles = np.array([self.sample_prior() for _ in range(self.n_particles)])
        weights = np.ones(self.n_particles) / self.n_particles
        history_best = []
        history_mean = []
        history_ess = []

        for t in range(n_iterations):
            t0 = time.time()
            scores = np.array([evaluate(p, X_train, X_val, y_train, y_val) for p in particles])
            weights = self.weights_from_scores(scores)
            ESS = 1.0 / np.sum(weights ** 2)
            best_idx = np.argmin(scores)
            history_best.append(scores[best_idx])
            history_mean.append(np.dot(weights, scores))
            history_ess.append(ESS)

            if verbose:
                print(f"[SMC] Iter {t+1}/{n_iterations} | best MSE={scores[best_idx]:.4f} mean={history_mean[-1]:.4f} ESS={ESS:.2f} time={time.time()-t0:.1f}s")

            if ESS < self.resample_threshold * self.n_particles:
                particles, weights = self.resample(particles, weights)
                if verbose:
                    print(f"  -> Resampled (method={self.resample_method}), ESS={ESS:.2f}")

            particles = np.array([self.propose(p) for p in particles])

        final_scores = np.array([evaluate(p, X_train, X_val, y_train, y_val) for p in particles])
        best_idx = np.argmin(final_scores)
        best_particle = particles[best_idx]
        return {
            "best_particle": best_particle,
            "best_mse": final_scores[best_idx],
            "history_best": history_best,
            "history_mean": history_mean,
            "history_ess": history_ess
        }

# ----------------------------
# Bayesian Optimization (skopt) wrapper
# ----------------------------
def run_bo(X_train, X_val, y_train, y_val, n_calls=18):
    if not SKOPT_AVAILABLE or n_calls <= 0:
        return None
    space = [
        Integer(SEARCH_SPACE["n_estimators"][0], SEARCH_SPACE["n_estimators"][1]),
        Integer(SEARCH_SPACE["max_depth"][0], SEARCH_SPACE["max_depth"][1]),
        Real(SEARCH_SPACE["learning_rate"][0], SEARCH_SPACE["learning_rate"][1]),
        Real(SEARCH_SPACE["subsample"][0], SEARCH_SPACE["subsample"][1]),
        Real(SEARCH_SPACE["colsample_bytree"][0], SEARCH_SPACE["colsample_bytree"][1]),
    ]

    @use_named_args(space)
    def skopt_objective(n_estimators, max_depth, learning_rate, subsample, colsample_bytree):
        vec = [n_estimators, max_depth, learning_rate, subsample, colsample_bytree]
        return evaluate(vec, X_train, X_val, y_train, y_val)

    res = gp_minimize(skopt_objective, dimensions=space, n_calls=n_calls, random_state=42, verbose=False)
    bo_history = list(res.func_vals)
    return {"result": res, "bo_history": bo_history}

# ----------------------------
# Report and saving
# ----------------------------
def generate_report(smc_res, bo_res, out_path):
    lines = []
    lines.append("SMC Hyperparameter Optimization Report")
    lines.append("="*60)
    lines.append(f"Timestamp: {time.ctime()}")
    lines.append("")
    lines.append("Configuration:")
    lines.append(f" - N_PARTICLES: {N_PARTICLES}")
    lines.append(f" - N_ITERATIONS: {N_ITERATIONS}")
    lines.append(f" - RESAMPLE_THRESHOLD: {RESAMPLE_THRESHOLD}")
    lines.append(f" - SIGMA: {SIGMA}")
    lines.append(f" - XGBoost available: {USE_XGBOOST}")
    lines.append("")
    if smc_res is not None:
        lines.append("SMC Results:")
        bp = smc_res["best_particle"]
        for n, v in zip(PARAM_NAMES, bp):
            lines.append(f" - {n}: {v}")
        lines.append(f" - Best MSE (SMC): {smc_res['best_mse']:.6f}")
    if bo_res is not None:
        lines.append("")
        lines.append("Bayesian Optimization (skopt) Results:")
        res = bo_res["result"]
        lines.append(f" - Best BO params: {res.x}")
        lines.append(f" - Best MSE (BO): {res.fun:.6f}")
    lines.append("")
    lines.append("Files generated in folder: " + os.path.abspath(OUTPUT_DIR))
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print("[REPORT] saved to", out_path)

# ----------------------------
# Main
# ----------------------------
def main():
    print("Loading dataset (California Housing)...")
    data = fetch_california_housing()
    X, y = data.data, data.target
    feature_names = data.feature_names

    csv_path = os.path.join(OUTPUT_DIR, "california_housing.csv")
    save_dataset_csv(X, y, feature_names, csv_path)
    print("Saved dataset CSV to", csv_path)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    X_train, X_val, y_train, y_val = train_test_split(Xs, y, test_size=0.25, random_state=42)

    print("\nRunning SMC optimizer...")
    smc = SMCOptimizer(n_particles=N_PARTICLES, sigma=SIGMA, resample_threshold=RESAMPLE_THRESHOLD, resample_method="stratified")
    t0 = time.time()
    smc_res = smc.optimize(X_train, X_val, y_train, y_val, n_iterations=N_ITERATIONS, verbose=True)
    t1 = time.time()
    print(f"SMC done in {t1-t0:.1f}s, best MSE: {smc_res['best_mse']:.4f}")

    # Save SMC convergence
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(smc_res["history_best"])+1), smc_res["history_best"], marker='o', label='SMC Best')
    plt.xlabel("Iteration"); plt.ylabel("MSE"); plt.title("SMC Convergence"); plt.grid(True); plt.legend()
    smc_png = os.path.join(OUTPUT_DIR, "smc_convergence.png")
    plt.savefig(smc_png, bbox_inches="tight"); plt.close()
    print("Saved:", smc_png)

    # Run BO baseline if available
    bo_res = None
    if SKOPT_AVAILABLE and BO_CALLS > 0:
        print("\nRunning Bayesian Optimization (skopt gp_minimize)...")
        t0 = time.time()
        bo_res = run_bo(X_train, X_val, y_train, y_val, n_calls=BO_CALLS)
        t1 = time.time()
        if bo_res is not None:
            print(f"BO done in {t1-t0:.1f}s, best MSE: {bo_res['result'].fun:.4f}")
            # Save BO convergence
            plt.figure(figsize=(8,5))
            plt.plot(range(1, len(bo_res["bo_history"])+1), bo_res["bo_history"], marker='x', label='BO')
            plt.xlabel("BO iteration"); plt.ylabel("MSE"); plt.title("BO Convergence"); plt.grid(True); plt.legend()
            bo_png = os.path.join(OUTPUT_DIR, "bo_convergence.png")
            plt.savefig(bo_png, bbox_inches="tight"); plt.close()
            print("Saved:", bo_png)
    else:
        print("\nSkipping BO baseline (skopt not installed or BO_CALLS=0).")

    # Combined plot
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(smc_res["history_best"])+1), smc_res["history_best"], marker='o', label='SMC Best')
    if bo_res is not None:
        plt.plot(range(1, len(bo_res["bo_history"])+1), bo_res["bo_history"], marker='x', label='BO')
    plt.xlabel("Iteration"); plt.ylabel("MSE"); plt.title("Convergence Comparison"); plt.grid(True); plt.legend()
    combined_png = os.path.join(OUTPUT_DIR, "combined_convergence.png")
    plt.savefig(combined_png, bbox_inches="tight"); plt.close()
    print("Saved:", combined_png)

    # Save best params JSON
    best_json = {
        "smc_best": vector_to_param_dict(smc_res["best_particle"]),
        "smc_best_mse": float(smc_res["best_mse"])
    }
    if bo_res is not None:
        best_json["bo_best"] = {k: float(v) for k, v in zip(PARAM_NAMES, bo_res["result"].x)}
        best_json["bo_best_mse"] = float(bo_res["result"].fun)
    with open(os.path.join(OUTPUT_DIR, "best_parameters.json"), "w") as fh:
        json.dump(best_json, fh, indent=2)
    print("Saved best_parameters.json")

    # Report
    report_path = os.path.join(OUTPUT_DIR, "SMC_Report.txt")
    generate_report(smc_res, bo_res, report_path)

    print("\nAll outputs are in folder:", os.path.abspath(OUTPUT_DIR))
    print("Open SMC_Report.txt for a text summary, and the PNG files for convergence plots.")

if __name__ == "__main__":
    main()
