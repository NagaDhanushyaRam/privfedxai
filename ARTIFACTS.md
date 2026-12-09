# Research artifacts

## Published results

| Question | Evidence |
| --- | --- |
| How do the models perform on the held-out test fold? | [Fold-10 master table](results/fold10/master_table_test.csv) and [per-run DP estimates](results/fold10/fold10_dp_runs_point.csv) |
| How do results vary by client and training configuration? | [Fold-9 FL comparison](results/fl/FROZEN_fl_val_probs_vs_central.csv) and [DP fairness table](results/fl/dp_fairness_long.csv) |
| Where does central attention peak? | [Frozen record-level scores](results/attn/iou_fold9_long_FROZEN.csv) and [corrected chance summary](results/attn/iou_fold9_summary_v2.csv). The original summary is retained for historical comparison. |
| How does alignment change under DP? | [Paired and per-model summaries](results/iou_dp/iou_dp_summary.csv) and [record-level scores](results/iou_dp/iou_dp_long.csv) |
| Which leads contribute to the SHAP profile? | [Central model](results/shap/attn_lead_importance_fold9.csv), [selected record IDs](results/shap/shap_records_fold9.csv) and [federated and DP comparison](results/shap_dp/lead_rho_vs_fl_fold9.csv) |

Record-level tables use public PTB-XL ECG identifiers. Fold 10 was scored with frozen models.
Selected individual test records and the 500 Hz adapter comparison were inspected after scoring.
Attention-alignment and SHAP results use fold 9.

## Historical replay

The [model registry](src/eval/frozen_models.py) identifies the two central checkpoints,
the non-private FL checkpoint and the nine DP runs (repetitions 1 through 3).
The non-private FL checkpoint is `results/fl/FROZEN_fl_last.pt`.
The [DP manifest](results/fl/DP_MANIFEST.sha256.txt) identifies the nine checkpoint and
validation-prediction pairs. The [fold-10 manifest](results/fold10/FOLD10_PROBS.sha256.txt)
identifies the saved prediction arrays. Git checks out the DP manifest and frozen attention
CSV with CRLF endings because the historical gates hash their exact bytes.

Weights, validation and test prediction arrays, SHAP arrays, raw ECGs, waveform caches and the
demo bundle are excluded from this source tree.
Independent training writes its own manifests under `results/runs/<experiment>/`.
To replay the historical scores, supply the exact historical files at the registry paths,
build the processed data and demo bundle, and clear `PRIVFEDXAI_RUN`. From the project root:

```console
python -m pytest tests -m replay
python -m src.eval.frozen_models
python -m src.explain.iou_dp --gate
```

## Redacted Flower logs

The nine logs in `results/fl/` are completion evidence for the reported sweep.
Local user-profile and project directory prefixes are replaced with `<USERPROFILE>`
and `<PROJECT>`. Earlier Git commits retain the originals. These SHA-256 digests identify
the redacted files with LF line endings (convert CRLF to LF before hashing a Windows copy).

| Log | SHA-256 |
| --- | --- |
| [log_eps10_r1.txt](results/fl/log_eps10_r1.txt) | `f2f2f596a5e9ebaa85f0d0eaf32895a2bae7eed1478c81751ab44dab187684d5` |
| [log_eps10_r2.txt](results/fl/log_eps10_r2.txt) | `71f28412a1b4056ed14064dff7ca7a8d3b331a591c3773885c49912a3869b2fd` |
| [log_eps10_r3.txt](results/fl/log_eps10_r3.txt) | `b3692cb45df5582ac5e0ede04c50a5966944c3eb5bf9e8caf319522c06d72e20` |
| [log_eps1_r1.txt](results/fl/log_eps1_r1.txt) | `a6d85746a251b675535e7193f5cbe513c1cfac9cf80873b43cf3823bfdb5d971` |
| [log_eps1_r2.txt](results/fl/log_eps1_r2.txt) | `c88c87e1dd73491f354ee040a8fd94fbde36bc7e3866813d21297016281dec5a` |
| [log_eps1_r3.txt](results/fl/log_eps1_r3.txt) | `38820a8aa748535f48f0fcc576bc2e082ff7a0fb53aa58d000b71f9a7a56ddf6` |
| [log_eps5_r1.txt](results/fl/log_eps5_r1.txt) | `4682496ead3ec39a930180ce96fb756b706b2302324e8a05f122d1aaa3fc0fab` |
| [log_eps5_r2.txt](results/fl/log_eps5_r2.txt) | `dff81d4ce3474cfdb061cd028e29fa2275370f05b18f91c3becd93f0f4915d3a` |
| [log_eps5_r3.txt](results/fl/log_eps5_r3.txt) | `aa7de24c23f3001384b087403e0b9b15439f1b985622d276426855f116a3cce1` |
