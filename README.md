# PrivFedXAI

A research framework for evaluating federated ECG classification, DP-SGD training targets, and model explanations.
COSC 880 Capstone, Towson University, Fall 2026. Advisor: Dr. Wassila Lalouani.

PTB-XL (12-lead ECG) is the validation dataset. Recording sites are used as simulated hospital clients.
The aim is to train one shared diagnostic model without pooling patient records (federated learning),
limit what the model can reveal about individuals (differential privacy), and show where in the ECG the
model looked (attention heatmaps and SHAP), then measure what each step costs in accuracy. The framework
is written generically; ECG classification is the validation case.

## Quick start

- **Browse results:** open the [fold-10 test table](results/fold10/master_table_test.csv)
  or the [artifact index](ARTIFACTS.md). These require no installation.
- **Run public tests:** follow [Setup](#setup), then run `python -m pytest tests` from the repository root.
  The public suite uses synthetic fixtures and committed results.
- **Train independently:** follow [Dataset](#dataset) and [Reproducing](#reproducing) to build
  the feature and waveform caches and select a new experiment name.

Epsilon labels are per-run DP-SGD training targets at delta = 1e-5. The accountant covers
record-level gradient updates. See [Limitations](#limitations) for statistics and messages
outside its scope.

## What has been built

- **Data pipeline:** records are read at 100 Hz, band-pass filtered (0.5-40 Hz, zero-phase), then scaled by one
  fixed constant (0.209 mV). No per-record or per-client statistics are used, so the same preprocessing works
  in federated and DP training.
- **Labels:** multi-label, five diagnostic superclasses (NORM, MI, STTC, CD, HYP). 21,388 of 21,799 records
  have at least one superclass. The model input is the waveform only; age, sex and other metadata are not
  model inputs.
- **Five clients:** recording sites 0, 1, 2, 3 and one pooled "Rest" client (sites 4-50 plus records with no
  site). PTB-XL folds 1-8 are train, fold 9 is validation, fold 10 is test.
- **Classical baselines:** logistic regression, SVM and random forest on 84 hand-crafted features, plus
  per-site SMOTE variants.
- **CNN:** four Conv1d + GroupNorm + ReLU blocks (165,157 parameters). GroupNorm is used instead of BatchNorm
  so the model is compatible with Opacus.
- **Attention model:** the same backbone with per-class additive attention over time in place of mean pooling
  (173,733 parameters). The attention map is over time only and is shared across leads.
- **Federated learning:** five-client FedAvg with Flower, 30 rounds, one local epoch per round.
- **Differential privacy:** Opacus DP-SGD inside the federated clients, delta = 1e-5, epsilon 10, 5 and 1,
  three repetitions each.
- **Explainability:** attention heatmaps, IoU alignment against ECG fiducial points (PTB-XL+), and a SHAP
  lead-importance chart, for the central attention model, the federated model and the DP models.
- **Evaluation:** per-class and macro AUC, F1 and MCC at strict thresholds (0 for SVM margins, 0.5 for other scores), with record-level bootstrap
  confidence intervals, pooled and per client.

## Results

### Fold 10 (test), pooled over the five clients

Macro AUC with a 95% record-level bootstrap interval (1,000 resamples); F1 and MCC use signed margin > 0 for SVM and SVM-SMOTE, and score > 0.5 otherwise.
Every model was scored on fold 10 once, with frozen weights.

| Model | Macro AUC [95% CI] | F1 | MCC |
| --- | --- | --- | --- |
| Logistic regression | 0.831 [0.821, 0.842] | 0.615 | 0.470 |
| Random forest | 0.850 [0.840, 0.860] | 0.610 | 0.491 |
| SVM | 0.852 [0.843, 0.862] | 0.633 | 0.496 |
| CNN | 0.925 [0.918, 0.933] | 0.723 | 0.634 |
| CNN + attention | 0.907 [0.899, 0.915] | 0.713 | 0.615 |
| Federated (FedAvg) | 0.919 [0.912, 0.927] | 0.711 | 0.621 |
| Federated + DP, epsilon = 10 | 0.858 [0.848, 0.868] | 0.639 | 0.524 |
| Federated + DP, epsilon = 5 | 0.848 [0.838, 0.858] | 0.623 | 0.503 |
| Federated + DP, epsilon = 1 | 0.812 [0.801, 0.823] | 0.573 | 0.426 |

Here and below, DP labels identify DP-SGD training configurations by target epsilon. The accounting scope is described in Limitations. DP rows are the mean of three repetitions per epsilon. Full tables, per client and per class, are in
`results/fold10/master_table_test.csv`; the SMOTE variants are in the same file.

### Per-class AUC under differential privacy (fold 10, pooled)

| Class | Federated | DP, eps = 10 | DP, eps = 5 | DP, eps = 1 |
| --- | --- | --- | --- | --- |
| NORM | 0.942 | 0.914 | 0.911 | 0.898 |
| MI | 0.907 | 0.820 | 0.807 | 0.773 |
| STTC | 0.933 | 0.904 | 0.900 | 0.855 |
| CD | 0.921 | 0.835 | 0.824 | 0.767 |
| HYP | 0.895 | 0.817 | 0.797 | 0.767 |
| Macro | 0.919 | 0.858 | 0.848 | 0.812 |

At epsilon = 1 the drop from the non-DP federated model is smallest for NORM (-0.045) and STTC (-0.077) and
larger for MI (-0.134), HYP (-0.128) and CD (-0.154). These are point estimates from one fold; we have not
tested whether the differences between classes are significant, and we do not claim a cause.

### Attention alignment (fold 9, central attention model, true classes only)

IoU is scored against the reference region of the beat nearest the attention peak. The hit rate is the share of
records whose attention peak lies on a reference region (chance level in brackets).

| Class | Records | IoU [95% CI] | Peak hit (chance) |
| --- | --- | --- | --- |
| MI | 540 | 0.146 [0.141, 0.152] | 0.894 (0.499) |
| STTC | 528 | 0.147 [0.137, 0.157] | 0.678 (0.359) |
| CD | 495 | 0.441 [0.416, 0.466] | 0.913 (0.174) |
| HYP | 268 | 0.012 [0.004, 0.022] | 0.030 (0.166) |

The peak lands on the reference region more often than chance for MI, STTC and CD, but not for HYP. The
reference regions (QRS, ST-T) are our own design choice and have not been reviewed by a clinician. The
attention peak is one or two cells wide while the STTC and MI regions are several cells wide, which caps IoU
well below 1 even for a well-placed peak.

### SHAP lead importance (fold 9, attention model)

![Mean absolute SHAP value per lead and class](results/shap/attn_lead_importance_fold9.png)

The chart shows where the model's output is most sensitive, per lead and class. It mostly follows signal
amplitude (Spearman correlation between the SHAP profile and mean amplitude per lead: 0.82 NORM, 0.84 MI,
0.82 STTC, 0.80 CD, 0.78 HYP). Per unit amplitude, V1 and aVF stand out in all five classes. It is not evidence
of class-specific lead importance. Limits: fold 9 only, 20 records per class, one seed, one background sample.

### Explainability under differential privacy (fold 9)

The IoU protocol and the SHAP settings above were also applied to the federated model and to the DP
models (all nine runs for IoU; run 1 of each epsilon for SHAP). The federated model is the reference, because
it has the same training procedure without DP. DP columns are the mean of three runs.

Peak hit exactly on the reference region (chance level in the second column):

| Class | Chance | Central | Federated | DP, eps = 10 | DP, eps = 5 | DP, eps = 1 |
| --- | --- | --- | --- | --- | --- | --- |
| MI | 0.499 | 0.894 | 0.926 | 0.805 | 0.807 | 0.712 |
| STTC | 0.359 | 0.678 | 0.928 | 0.861 | 0.876 | 0.810 |
| CD | 0.174 | 0.913 | 0.048 | 0.091 | 0.100 | 0.126 |
| HYP | 0.166 | 0.030 | 0.015 | 0.062 | 0.052 | 0.030 |

Peak hit within one cell (80 ms) of the reference region:

| Class | Chance | Central | Federated | DP, eps = 10 | DP, eps = 5 | DP, eps = 1 |
| --- | --- | --- | --- | --- | --- | --- |
| MI | 0.681 | 0.900 | 0.931 | 0.834 | 0.838 | 0.749 |
| STTC | 0.548 | 0.919 | 0.934 | 0.876 | 0.891 | 0.872 |
| CD | 0.376 | 0.966 | 0.596 | 0.657 | 0.500 | 0.368 |
| HYP | 0.365 | 0.198 | 0.086 | 0.155 | 0.092 | 0.136 |

- The federated model's attention is not the central model's. For CD its peaks fall next to the QRS but rarely
  on it (0.048 on the region against 0.913 for the central model, below the 0.174 chance level), so the CD
  result above does not carry over to the federated model. We have not tested why.
- MI: alignment falls under DP at every epsilon, most at epsilon 1 (within one cell, 0.931 to 0.749; the paired
  95% interval of the difference from the federated model is -0.217 to -0.149; chance is 0.681). STTC drops by
  4 to 6 points at every epsilon, with no trend across epsilon.
- CD and HYP: no conclusion. The non-private federated model is already off the QRS reference, so values that
  move toward chance are not an improvement, and the three runs of one epsilon can differ widely (CD at
  epsilon = 5, within one cell: 0.343 to 0.600).
- SHAP: the Spearman correlation across the 12 leads between each DP model's lead profile and the federated
  model's is 0.55 to 0.94 and does not fall as epsilon falls. With one run per epsilon and no estimate of
  SHAP's own sampling noise, we claim no effect of DP on lead importance.

Limits: fold 9 only, true classes only, one seed. Intervals cover record sampling only, not run-to-run
variation. The IoU values themselves are at most 0.18 for these models (see the width cap above). 31 of the 36
paired intervals exclude 0, unadjusted for multiple comparisons. As before, the reference regions are our own
design choice. The DP drop includes gradient clipping and sampling, not only noise. Per-run values and paired
differences are in `results/iou_dp/`; SHAP tables and chart are in `results/shap_dp/`.

### How to read these results

- The intervals are unpaired and cover record sampling only (records, not patients). No paired differences
  were computed on fold 10, so do not read small gaps as significant.
- The IoU and SHAP results are on fold 9 (the validation fold), not on the test fold.
- The CNN reads waveforms while the classical baselines read 84 hand-crafted features and are untuned, so that
  comparison mixes representation and model class.
- The attention model scores below the plain CNN (0.907 against 0.925). Its fold-9 AUC peaked early in
  training and then declined; no early stopping was applied. The cause is untested.
- The federated model scores above the centralized attention model. The cause is untested.
- The drop under DP includes gradient clipping and sampling, not only added noise ("DP-SGD as configured").
  There is no clipping-only control.

## Setup

1. Install Anaconda or Miniconda.
2. Create and activate a conda environment:
```bash
conda create -n privfedxai python=3.11
conda activate privfedxai
```
   Install all packages below with pip, not conda.
3. Install PyTorch for your hardware (pip option) from https://pytorch.org/get-started/locally/
4. Install the remaining dependencies:
```bash
python -m pip install -r requirements.txt
```
5. Verify:
```bash
python check_env.py
```

## Dataset

PTB-XL v1.0.3 (PhysioNet): https://physionet.org/content/ptb-xl/1.0.3/
Released under the Creative Commons Attribution 4.0 International license
(https://physionet.org/content/ptb-xl/view-license/1.0.3/).

Please cite the dataset and the original publication: Wagner et al., "PTB-XL, a large publicly available
electrocardiography dataset," Scientific Data 7, 154 (2020), doi:10.1038/s41597-020-0495-6. See the PhysioNet page for the dataset citation and the standard PhysioNet citation.

Download it and place the files in `data/raw/ptbxl/` (the folder that contains `ptbxl_database.csv`).
Raw data and derived files in `data/processed/` are not committed to this repository. The explainability
reference regions use PTB-XL+ 1.0.1 fiducial points. Save its archive as
`data/raw/ptb-xl-plus-1.0.1.zip` and run `python -m src.data.extract_ptbxl_plus`
from the project root to populate `data/raw/ptbxl_plus/`.

## What is and is not in this repository

- Included: training and evaluation code, tests, published tables and figures, redacted run logs, and SHA-256 manifests. See [ARTIFACTS.md](ARTIFACTS.md).
- Not included: raw data, the waveform cache, model weights (`*.pt`), and probability and SHAP arrays
  (`results/**/*.npz`). They are git-ignored. The app's demo-record bundle (`app/demo_records.npz`, 99 PTB-XL
  fold-9 records) is not included either; `python -m app.make_demo_bundle` rebuilds it.
- Because of this, the fold-10 scoring and SHAP scripts and the Streamlit app cannot run from a fresh clone.
  They load the frozen weights and refuse to run if a file's SHA-256 does not match. Weight hashes are in
  `src/eval/frozen_models.py`; the DP weights' hashes are in `results/fl/DP_MANIFEST.sha256.txt` and the fold-10
  probability hashes in `results/fold10/FOLD10_PROBS.sha256.txt`. Use a named experiment (below) for independent retraining. Its manifests and validation predictions provide the replay references for that run.

## Reproducing

Run each command from the repository root, as modules (no `.py`). All development was done on Windows.

### Independent training

Build features first. The waveform builder checks record order against the saved feature IDs.
Run all six baseline modules to generate predictions:
```bash
python -m src.data.build_features          # 84 baseline features
python -m src.data.build_waveform_cache    # cached waveforms for the CNN
python -m src.models.lr_baseline
python -m src.models.svm_baseline
python -m src.models.rf_baseline
python -m src.models.lr_smote
python -m src.models.svm_smote
python -m src.models.rf_smote
```

The historical baseline table ships with the repository. To rebuild it in a separate working copy,
move its existing `results/baselines/baseline_table_test.csv` aside and run `python -m src.eval.make_table`.

For new neural and federated training, choose a new experiment name in PowerShell:

```powershell
$env:PRIVFEDXAI_RUN = "replication01"
```

Each trainer reserves its model directory under `results/runs/<experiment>/` before training.
A completed model publishes `manifest.json` with the weight and validation-array hashes and
reference AUC. An existing model directory prevents reuse, including after an interrupted run.
Use a new experiment name for a retry. In Flower, pass `--run-config "experiment='replication01'"`
to select the same destination in the worker environment. With the variable set, the fold-9
gate, fold-10 scorer/table and demo read the selected run. The demo shows its completed
models' scores. The full historical dashboard and other historical explanation commands
require the historical artifacts listed in [ARTIFACTS.md](ARTIFACTS.md).

Centralized models:
```bash
python -m src.models.train                 # CNN (30 epochs, fold 9 monitored)
python -m src.models.train_attn            # CNN + attention
python -m src.eval.compare_val             # models compared on fold 9
```

For the Flower simulation, start in the repository root in the activated environment.
Use the same experiment name as the centralized trainers.

```powershell
$env:PRIVFEDXAI_RUN = "replication01"
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
Push-Location fl_app
try {
    flwr run . local --stream --federation-config="num-supernodes=5 client-resources-num-cpus=2" --run-config="experiment='$env:PRIVFEDXAI_RUN'"
} finally {
    Pop-Location
}
```
The DP sweep (epsilon 10, 5, 1; three repetitions each) is `fl_app/run_dp_sweep.bat`. The Windows wrapper invokes
`python -m src.federated.run_sweep`, which also works directly from the project root. Choose
a fresh experiment name and keep its per-job logs with the manifests.

### Evaluate a completed experiment

Keep the experiment selected. The scorer requires the twelve trained models and refuses to overwrite predictions:
```bash
python -m src.eval.frozen_models           # fold-9 check that the loader reproduces saved results
python -m src.eval.score_fold10            # one pass over fold 10, writes probabilities only
python -m src.eval.table_fold10 --build    # metrics and intervals from the saved probabilities
```

### Historical replay and explainability

With the historical artifacts available, clear the experiment selection first. Run the
strict artifact tests and verify all twelve historical models on fold 9:

```powershell
Remove-Item Env:PRIVFEDXAI_RUN -ErrorAction SilentlyContinue
python -m pytest tests -m replay
python -m src.eval.frozen_models
```

Historical explanation commands (use a separate working copy to rebuild outputs):
```bash
python -m src.explain.heatmaps             # attention heatmaps (fold 9)
python -m src.explain.iou_run              # IoU alignment, run once
python -m src.eval.shap_select             # fold-9 record selection (labels only)
python -m src.eval.shap_run                # SHAP pass (about 5 minutes on CPU)
python -m src.eval.shap_table --build      # lead-importance CSV and chart
python -m src.eval.shap_amplitude          # exploratory amplitude check
python -m src.explain.iou_dp --gate        # new IoU code path reproduces the central result
python -m src.explain.iou_dp               # IoU for the federated and DP models, run once
python -m src.eval.shap_run_dp             # SHAP: federated model and run 1 per epsilon (about 20 minutes)
python -m src.eval.shap_dp_table --build   # lead importance and correlation with the federated profile
```

Additional reproduction commands (use a separate working copy for rebuilding historical outputs):

1. `python -m src.data.fit_scale` reproduces the preprocessing-scale estimate;
   `python -m src.data.eda_plots` produces the EDA figures.
2. After the baseline predictions and both central validation files exist, run
   `python -m src.eval.compare_val`, `python -m src.eval.boot_val`,
   `python -m src.eval.paired_val`, then `python -m src.eval.paired_attn`.
   The current bootstrap already includes attention. `boot_val_attn` was for older tables.
3. After FL replay validation, `python -m src.federated.fl_per_client` builds its comparison.
   After all nine sweep receipts, `python -m src.federated.dp_fairness` writes the versioned
   fold-9 summary. Named experiments reuse the fixed historical classical baselines.
4. `python -m src.explain.iou_run --summary-v2` derives the corrected chance columns from the
   frozen long table. It refuses to replace an existing versioned summary.
5. With the processed data and historical models, run `python -m app.check_pitfalls`
   for fold-9 score and label checks. Run `python -m src.eval.resample_check` to compare
   resampling methods and `python -m src.eval.adapter_gate` to check equivalence to distributed
   100 Hz records. The historical adapter fails the predefined thresholds and exits nonzero.

## Repository structure

```
src/data/        preprocessing, client partitions, features, waveform cache, fiducial extraction
src/models/      classical baselines, SMOTE variants, 1D CNN, attention model, training scripts
src/federated/   local training, per-client and DP fairness tables
src/eval/        metrics, bootstrap intervals, frozen-model loader, fold-10 scoring, SHAP
src/explain/     attention heatmaps and IoU alignment (central, federated and DP models)
fl_app/          Flower app (client, server) and the DP sweep runner
app/             Streamlit demo (backend, interface, demo-record bundle script)
tests/           unit tests
sanity/          PTB-XL download checks and Flower, Opacus and SHAP preflight scripts
results/         tables and figures (large arrays and model weights are git-ignored)
```

## Limitations

- Clients are recording sites, which are partly confounded with recording device, so non-IID effects mix label
  and device differences.
- Each epsilon is a per-run target for the Opacus DP-SGD updates at delta = 1e-5. Calibration uses
  the client's loader sampling rate and the planned local steps. The schedule is checked offline in `tests/test_training_schedule.py`. The historical runs did not keep a cumulative runtime ledger.
- The simulation fits the fixed 0.209 mV scale on pooled training waveforms, computes class
  weights from each client's private labels, and sends mean training loss and exact record counts.
  The server reads pooled validation data. Probe-based tuning and those statistics are outside
  the reported accountant calculation. Secure RNG was off. The target does not certify the
  full client message, a collection of released models, or an end-to-end private deployment.
- Accounting uses records. Across labeled training data, 34 patients occur at multiple known
  sites and 36 span multiple simulated clients when missing sites are assigned to Rest.
- Validation is on one modality (12-lead ECG) and one dataset. We use PTB-XL's fixed patient-disjoint folds, not
  leave-one-out cross-validation.
- Fold-10 intervals are unpaired and record-level.
- The IoU reference regions are our own design choice and have not been reviewed by a clinician; the SHAP chart
  mostly reflects signal amplitude.
- The attention map is over time only; the model supports no per-lead attention claim.
- Explainability under DP rests on one seed, fold 9 and one SHAP run per epsilon. The federated model's
  attention already differs from the central model's, so the CD and HYP results under DP support no
  conclusion.
- The app offers only 99 PTB-XL fold-9 records; uploading other files is not offered. When 500 Hz PTB-XL
  records were resampled to 100 Hz, their correlation with the distributed 100 Hz files (the ones the models
  were trained on) was 0.94 at worst (mean 0.987), but the attention model's scores differed by up to 0.285 on
  20 records, against a pre-set limit of 0.05. Three resampling methods gave similar signal discrepancies. The underlying cause remains unresolved.
- Model scores are not calibrated probabilities (no calibration was fitted). On fold 9 the CNN's mean NORM score was 0.438 against a prevalence of 0.445.
  For federated HYP the mean score was 0.287 against a prevalence of 0.125.
- This is research code for a capstone project. It is not a medical device and must not be used for clinical
  decisions.

## Streamlit app

A five-panel demonstration of the frozen models. It runs locally and needs the frozen weights and
`data/processed/`, so it cannot run from a fresh clone (see "What is and is not in this repository").

```bash
python -m app.make_demo_bundle             # once: 99 fold-9 demo records -> app/demo_records.npz
python -m streamlit run app/streamlit_app.py
```

Run both commands from the repository root.

1. **Data input:** pick one of 99 fold-9 demo records (20 reference-label-positive records per class, the same records as the
   SHAP chart, drawn from labels only). The 12 leads are shown as the models see them.
2. **Prediction:** model scores and flagged classes (threshold 0.5) from the CNN, the attention model and the
   federated model.
3. **Attention heatmap:** the attention model's per-class attention over time, one time axis for all leads.
   It is a description of the model, not validated as clinical localization (see the IoU section).
4. **DP-SGD training target:** a slider over target epsilon 1, 5, 10 and no DP. It shows the frozen fold-10 metrics and the
   selected record's scores from all three runs at that epsilon. Inference only; nothing is trained live.
5. **SHAP:** the precomputed lead-importance chart; it does not depend on the selected record.

No fold-10 record or label appears in the app; fold 10 enters only as the aggregate metrics in panel 4. The
logic is in `app/backend.py` (no Streamlit imports) and is tested in `tests/test_app_backend.py`.


## License

MIT, see [LICENSE](LICENSE). The files in `fl_app/` that come from the Flower app template remain under their own
Apache-2.0 license (`fl_app/LICENSE`). The PTB-XL dataset is not part of this repository and has its own license
(CC BY 4.0, see the Dataset section).