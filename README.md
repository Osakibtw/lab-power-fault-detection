# Lab Power Supply Fault Detection

A machine-learning experiment for detecting abnormal operating conditions in a **simulated civilian bench power supply**. The project compares a simple normal-range detector against a supervised random forest.

This is a portfolio starter built with AI assistance. Its data and results are synthetic, not measurements from an instrument or from the National MagLab. Reproduce the results, inspect the code, and add your own experiment before presenting it as your work.

![Evaluation on held-out synthetic runs](reports/evaluation.png)

## Quick start

Python 3.11 or 3.12 is recommended (tested under 3.12).

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python lab_fault.py --output out
python -m unittest discover -s tests -v
```

No external data, equipment or account is required. For a sensitivity experiment, change the seed or number of runs:

```bash
python lab_fault.py --seed 17 --runs 400 --output out/seed17
```

## Research question

Given a short telemetry window, can we identify potential faults more effectively than a transparent normal-range baseline? A fault could appear as a sag in measured output voltage, increased ripple or excess temperature. This is a classification exercise, not hardware diagnosis or protection.

## Data and method

- Simulate 240 independent runs, each with 16 non-overlapping windows of 30 synthetic readings. Setpoint, load, ambient conditions, noise and device variation differ between runs. Fault runs begin normally, then develop one randomly timed and scaled injected condition.
- Summarize each window into six features (see below). There are 3,840 labeled windows total.
- Split **whole runs**, stratified by simulated scenario (normal, voltage sag, excess ripple, thermal drift). No windows from a held-out run appear in training. Neither scenario nor run identifiers enter the feature matrix.
- Fit the baseline on normal training windows only. It scores the maximum absolute deviation from the training median, scaled by median absolute deviation; flag above the 99th percentile of normal training scores.
- Fit a random forest with balanced class weights on labeled training windows. Flag windows with predicted fault probability at or above 0.5. No test-set tuning.
- Compare precision, recall, F1, average precision and error counts on identical held-out runs.

| Input feature | Units | Description |
|---|---|---|
| voltage_error_v | V | Average measured minus setpoint voltage |
| voltage_std_v | V | Variation of voltage within the window |
| current_mean_a | A | Average output current |
| current_std_a | A | Variation in output current |
| temp_mean_c | °C | Average synthetic supply temperature |
| ripple_mean_mv | mV | Average synthetic ripple measurement |

The prediction is binary (normal or fault), not an exact diagnosis. Injected fault types are retained for analysis only.

## Results

Seed 42, 168 training runs and 72 held-out runs. Test set: 1,152 windows, 495 labeled faults.

| Model | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| Normal-range baseline | 99.4% | 61.8% | 76.2% | 92.4% |
| Random forest | 89.6% | 85.7% | 87.6% | 95.6% |

The forest detected 424 of 495 injected fault windows (71 missed), at the cost of 49 false positives. The baseline detected 306 faults with only two false positives. This illustrates a real evaluation trade-off: higher recall can generate more false alarms. On synthetic voltage sag, the forest's recall was 76.3%, lower than for the other two fault types. The model has not been validated outside the simulator.

## Repository layout

- `lab_fault.py` — simulation, group-based split, baseline, model, metrics and figure generation.
- `tests/test_lab_fault.py` — deterministic simulation, split integrity and end-to-end artifact tests.
- `reports/metrics.json` — reference run numeric results.
- `reports/heldout_predictions.csv` — reference run windows, features, labels and predictions.
- `reports/evaluation.png` — precision-recall curves, confusion matrix and feature importance.
- `.github/workflows/test.yml` — GitHub Actions workflow (runs tests on push/PR).

## Limitations and next steps

This simulator is a simplified statistical model, not a circuit or thermal model. It overrepresents faults relative to ordinary operation. The model's training labels are known by construction, whereas real labels are uncertain. The reported feature importance indicates statistical association, not causality, and may be biased toward certain variables. Scores and thresholds are not safety limits. Do not use this project to control or protect hardware.

An extension that fits a research portfolio: repeat the experiment across multiple seeds, report variation in test-run F1, then compare normal-range and forest predictions across simulated shifts in ambient temperature or load. If working with a real instrument, only collect normal telemetry from equipment using its documented safe operating conditions; don't intentionally cause hardware faults.

## Explain this project in an interview

1. Why split by run rather than random window? Windows in the same run have shared conditions and would leak information across the split.
2. Why evaluate precision and recall? False alarms and missed events have different costs, and overall accuracy can hide them.
3. Why use a baseline? It tells us whether the added complexity of machine learning offers a useful trade-off.
4. What changes with real sensor data? Calibration, drift, labels and validation on independent hardware are all challenges.

## Reproducibility

Reference environment: Python 3.12; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0; Matplotlib 3.10.8. Results can differ slightly across dependency versions. The supplied workflow can run on GitHub after upload; remote CI was not executed here.
