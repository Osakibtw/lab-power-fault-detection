"""Reproducible lab-bench supply fault detection on simulated telemetry."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             precision_recall_curve)
from sklearn.model_selection import train_test_split


FEATURES = ["voltage_error_v", "voltage_std_v", "current_mean_a",
            "current_std_a", "temp_mean_c", "ripple_mean_mv"]
KINDS = ["normal", "voltage_sag", "excess_ripple", "thermal_drift"]


def simulate(seed=42, runs=240, windows=16, samples=30):
    """Create non-overlapping telemetry windows; each run has its own settings.

    Values are illustrative, not a calibrated electronics model.
    Fault onset, severity, load, ambient temperature and device variation
    are randomized. Fault labels describe injected conditions only.
    """
    if runs < 16 or windows < 6 or samples < 2:
        raise ValueError("Need >=16 runs, >=6 windows, >=2 samples")
    rng = np.random.default_rng(seed)
    rows = []
    for run in range(runs):
        kind = KINDS[run % len(KINDS)]
        setpoint = rng.choice([5.0, 9.0, 12.0])
        load = rng.uniform(0.3, 1.8)
        ambient = rng.normal(24, 3)
        offset = rng.normal(0, 0.055)
        device_ripple = rng.uniform(5, 28)
        severity = rng.uniform(0.25, 1.0)
        onset = rng.integers(windows // 3, 2 * windows // 3)
        for window in range(windows):
            active = kind != "normal" and window >= onset
            progress = min(1, (window - onset + 1) / 5) if active else 0
            current = np.clip(load + rng.normal(0, 0.11, samples), 0, None)
            # Normal load transients and sensor noise create overlapping values.
            step = rng.normal(0, 0.065)
            voltage_sd = rng.uniform(0.015, 0.06)
            sag = 0.0
            ripple = device_ripple + load * 6 + rng.normal(0, 4)
            temperature = ambient + 9 * load * (1 - np.exp(-(window + 1) / 6))
            if active and kind == "voltage_sag":
                sag = severity * 0.55 * progress
            if active and kind == "excess_ripple":
                ripple += severity * 95 * progress
                voltage_sd += severity * 0.15 * progress
            if active and kind == "thermal_drift":
                temperature += severity * 24 * progress
            voltage = setpoint + offset + step - sag + rng.normal(0, voltage_sd, samples)
            temp = temperature + rng.normal(0, 0.7, samples)
            ripple_values = np.clip(ripple + rng.normal(0, 5, samples), 0, None)
            rows.append({"run_id": run, "window": window,
                         "scenario": kind, "fault_type": kind if active else "normal",
                         "is_fault": int(active), "setpoint_v": setpoint,
                         "voltage_error_v": float(np.mean(voltage) - setpoint),
                         "voltage_std_v": float(np.std(voltage)),
                         "current_mean_a": float(np.mean(current)),
                         "current_std_a": float(np.std(current)),
                         "temp_mean_c": float(np.mean(temp)),
                         "ripple_mean_mv": float(np.mean(ripple_values))})
    return pd.DataFrame(rows)


def split_runs(data, seed=42):
    """Split by entire run and stratify on scenario to prevent run leakage."""
    runs = data[["run_id", "scenario"]].drop_duplicates()
    train_ids, test_ids = train_test_split(
        runs.run_id, test_size=0.3, random_state=seed,
        stratify=runs.scenario)
    return (data[data.run_id.isin(train_ids)].copy(),
            data[data.run_id.isin(test_ids)].copy())


def fit_baseline(train):
    """Learn normal range from training data only; robust scale with MAD."""
    normal = train.loc[train.is_fault == 0, FEATURES]
    center = normal.median()
    scale = (normal - center).abs().median().clip(lower=1e-6) * 1.4826
    # Max robust absolute deviation is a transparent anomaly score.
    scores = ((normal - center) / scale).abs().max(axis=1)
    return center, scale, float(scores.quantile(0.99))


def baseline_scores(data, center, scale):
    return ((data[FEATURES] - center) / scale).abs().max(axis=1).to_numpy()


def evaluate(y, pred, scores):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "average_precision": float(average_precision_score(y, scores)),
            "true_negative": int(tn), "false_positive": int(fp),
            "false_negative": int(fn), "true_positive": int(tp)}


def plot_results(y, model_scores, base_scores, results, importances, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    for name, scores, color in [("Random forest", model_scores, "#2463ab"),
                                 ("Normal-range baseline", base_scores, "#bf611a")]:
        p, r, _ = precision_recall_curve(y, scores)
        axes[0].plot(r, p, label=name, color=color)
    axes[0].axhline(np.mean(y), color="grey", linestyle=":", label="Prevalence")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Held-out precision/recall",
                xlim=(0, 1.02), ylim=(0, 1.02))
    axes[0].legend(fontsize=7)
    m = results["random_forest"]
    matrix = [[m["true_negative"], m["false_positive"]],
              [m["false_negative"], m["true_positive"]]]
    axes[1].imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, matrix[i][j], ha="center", va="center",
                         color="white" if matrix[i][j] > max(map(max, matrix)) / 2 else "black")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Fault"],
                yticklabels=["Normal", "Fault"], xlabel="Predicted", ylabel="Actual",
                title="Forest confusion matrix")
    ordered = pd.Series(importances, index=FEATURES).sort_values()
    axes[2].barh(ordered.index.str.replace("_", " "), ordered.values, color="#2463ab")
    axes[2].tick_params(axis="y", labelsize=8)
    axes[2].set(xlabel="Impurity importance", title="Forest feature importance")
    fig.suptitle("Simulated supply telemetry • held-out experimental runs", fontsize=12)
    fig.savefig(output / "evaluation.png", dpi=180)
    plt.close(fig)


def experiment(output, seed=42, runs=240):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = simulate(seed=seed, runs=runs)
    train, test = split_runs(data, seed=seed)
    center, scale, threshold = fit_baseline(train)
    base_scores = baseline_scores(test, center, scale)
    model = RandomForestClassifier(n_estimators=160, min_samples_leaf=5,
                                   random_state=seed, class_weight="balanced",
                                   n_jobs=1)
    model.fit(train[FEATURES], train.is_fault)
    scores = model.predict_proba(test[FEATURES])[:, 1]
    predicted = (scores >= 0.5).astype(int)
    y = test.is_fault.to_numpy()
    results = {
        "seed": seed, "train_runs": int(train.run_id.nunique()),
        "test_runs": int(test.run_id.nunique()), "train_windows": len(train),
        "test_windows": len(test), "test_fault_prevalence": float(y.mean()),
        "baseline_threshold": threshold,
        "normal_range_baseline": evaluate(y, base_scores >= threshold, base_scores),
        "random_forest": evaluate(y, predicted, scores),
    }
    test["fault_probability"] = scores
    test["predicted_fault"] = predicted
    results["recall_by_fault_type"] = {
        k: float(test.loc[test.fault_type == k, "predicted_fault"].mean())
        for k in KINDS[1:]
    }
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    test.to_csv(output / "heldout_predictions.csv", index=False)
    plot_results(y, scores, base_scores, results, model.feature_importances_, output)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="out", help="Directory for results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=240)
    args = parser.parse_args()
    print(json.dumps(experiment(args.output, args.seed, args.runs), indent=2))


if __name__ == "__main__":
    main()
