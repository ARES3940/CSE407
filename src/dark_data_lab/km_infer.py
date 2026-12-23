"""Lightweight CT213 inference engine loading frozen Kaggle artifact (zero retraining).

Validates SHA-256 against ``models/artifact_meta.json``, calls the exact same
``features.py`` extractor as Kaggle training, runs batched inference under
``EnergyMeter`` (Intel RAPL or ``cpu_tdp_fallback``), and saves:
  - ``results/classification_results.parquet``
  - ``results/inference_metrics.json``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

from dark_data_lab.config import ExperimentConfig, build_repro_metadata, load_config
from dark_data_lab.dataset_split import CLASSES, LABEL_MAP
from dark_data_lab.energy_meter import EnergyMeter
from dark_data_lab.features import (
    METADATA_FEATURE_NAMES,
    apply_platt_calibration,
    apply_svd_from_json,
    build_metadata_matrix,
    combine_features,
    extract_text_from_file,
    resolve_source_ref_ts,
    transform_tfidf_from_json,
    validate_feature_columns,
)
from dark_data_lab.power_model import joules_to_co2_kg


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _runtime_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "onnxruntime", "pypdf", "pyarrow"):
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "unknown"))
        except Exception:
            versions[mod] = "not_installed"
    return versions


def _verify_and_load_artifact(
    models_dir: Path,
) -> tuple[
    dict[str, Any],
    Any,
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    meta_path = models_dir / "artifact_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing artifact metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    model_path = models_dir / str(meta["artifact_filename"])
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing frozen model artifact: {model_path}")
    actual_sha = _sha256_file(model_path)
    if actual_sha != meta["model_artifact_sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {model_path.name}: expected {meta['model_artifact_sha256']}, got {actual_sha}"
        )

    def _load_verified_json(fn_key: str, sha_key: str) -> dict[str, Any] | None:
        fname = meta.get(fn_key)
        if not fname:
            return None
        fpath = models_dir / str(fname)
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing artifact companion file: {fpath}")
        expected_sha = meta.get(sha_key)
        if expected_sha and _sha256_file(fpath) != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {fpath.name}")
        return json.loads(fpath.read_text(encoding="utf-8"))

    tfidf_spec = _load_verified_json("vectorizer_filename", "vectorizer_sha256")
    svd_spec = _load_verified_json("svd_filename", "svd_sha256")
    scaler_spec = _load_verified_json("scaler_filename", "scaler_sha256")
    cal_spec = _load_verified_json("calibration_filename", "calibration_sha256")

    fmt = meta["artifact_format"]
    if fmt == "onnx":
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        model_obj = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    else:
        model_obj = joblib.load(model_path)
    return meta, model_obj, tfidf_spec, svd_spec, scaler_spec, cal_spec


def _predict_proba_batch(model_obj: Any, artifact_format: str, X_batch: Any) -> np.ndarray:
    if artifact_format == "onnx":
        in_name = model_obj.get_inputs()[0].name
        arr = X_batch.toarray().astype(np.float32) if hasattr(X_batch, "toarray") else np.asarray(X_batch, dtype=np.float32)
        outputs = model_obj.run(None, {in_name: arr})
        return np.asarray(outputs[1], dtype=np.float32)
    return np.asarray(model_obj.predict_proba(X_batch), dtype=np.float32)


def run_inference(
    *,
    cfg: ExperimentConfig,
    datastore_dir: Path | None = None,
    models_dir: Path | None = None,
    results_dir: Path | None = None,
    manifest_path: Path | None = None,
    external_energy_joules: float | None = None,
    external_mode: str | None = None,
) -> dict[str, Any]:
    ds_root = datastore_dir or cfg.paths.datastore_dir
    mod_root = models_dir or cfg.paths.models_dir
    res_root = results_dir or cfg.paths.results_dir
    man_path = manifest_path or (ds_root / "manifest.parquet")

    validate_feature_columns(list(METADATA_FEATURE_NAMES))
    meta, model_obj, tfidf_spec, svd_spec, scaler_spec, cal_spec = _verify_and_load_artifact(mod_root)
    df = pd.read_parquet(man_path).reset_index(drop=True)

    ablation = str(meta["best_ablation"])
    artifact_format = str(meta["artifact_format"])
    ref_ts_map = meta["ref_ts_per_source"]
    theta_high = float(meta.get("chosen_theta_high", cfg.experiment.chosen_theta_high))
    theta_mid = float(meta.get("chosen_theta_mid", cfg.experiment.chosen_theta_mid))
    batch_size = int(cfg.experiment.batch_size)
    read_win = int(cfg.experiment.read_window_bytes)

    all_probs: list[np.ndarray] = []
    with EnergyMeter(
        cfg.energy,
        phase_name="ct213_inference",
        external_energy_joules=external_energy_joules,
        external_mode=external_mode,
    ) as meter:
        for start in range(0, len(df), batch_size):
            batch_df = df.iloc[start : start + batch_size]
            refs = resolve_source_ref_ts(batch_df, ref_ts_map)
            meta_mat = build_metadata_matrix(batch_df, refs, cfg.corpus)

            text_feats: Any = None
            if ablation != "metadata_only":
                if tfidf_spec is None:
                    raise ValueError(f"Ablation '{ablation}' requires vectorizer_vocab.json")
                texts = [
                    extract_text_from_file(ds_root / str(rel), read_win, extension=str(ext))
                    for rel, ext in zip(batch_df["rel_path"].tolist(), batch_df["extension"].tolist())
                ]
                tfidf_mat = transform_tfidf_from_json(texts, tfidf_spec)
                text_feats = apply_svd_from_json(tfidf_mat, svd_spec) if svd_spec is not None else tfidf_mat

            X_b = combine_features(ablation, text_feats, meta_mat, scaler_spec=scaler_spec)
            probs = _predict_proba_batch(model_obj, artifact_format, X_b)
            if cal_spec is not None:
                probs = apply_platt_calibration(probs, cal_spec)
            all_probs.append(probs)

    reading = meter.reading
    assert reading is not None

    proba = np.vstack(all_probs) if all_probs else np.zeros((0, 3), dtype=np.float32)
    pred_idx = np.argmax(proba, axis=1) if len(proba) else np.zeros((0,), dtype=np.int64)
    prob_dark = proba[:, LABEL_MAP["dark"]] if len(proba) else np.zeros((0,), dtype=np.float32)

    tiers = np.where(
        prob_dark >= theta_high,
        "high_rot",
        np.where(prob_dark >= theta_mid, "uncertain_rot", "salvageable"),
    )

    out_df = pd.DataFrame(
        {
            "file_id": df["file_id"].astype(str),
            "rel_path": df["rel_path"].astype(str),
            "source_dataset": df["source_dataset"].astype(str),
            "extension": df["extension"].astype(str),
            "size_bytes": df["size_bytes"].astype("int64"),
            "ground_truth_label": df["ground_truth_label"].astype(str),
            "dark_subtype": df["dark_subtype"].astype(str),
            "prob_white": proba[:, 0].astype(np.float32),
            "prob_grey": proba[:, 1].astype(np.float32),
            "prob_dark": proba[:, 2].astype(np.float32),
            "predicted_label": [CLASSES[int(i)] for i in pred_idx],
            "tier": tiers,
        }
    )

    res_root.mkdir(parents=True, exist_ok=True)
    preds_path = res_root / "classification_results.parquet"
    out_df.to_parquet(preds_path, index=False)

    y_true = df["ground_truth_label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    is_dark = y_true == LABEL_MAP["dark"]
    is_white = y_true == LABEL_MAP["white"]
    is_salv = df["dark_subtype"].to_numpy() == "cold_salvageable"
    flagged = prob_dark >= theta_high
    flagged_mid = prob_dark >= theta_mid

    heldout_metrics = {
        "accuracy": round(float(accuracy_score(y_true, pred_idx)), 6) if len(y_true) else 0.0,
        "f1_macro": round(float(f1_score(y_true, pred_idx, average="macro", zero_division=0)), 6) if len(y_true) else 0.0,
        "dark_pr_auc": round(float(average_precision_score(is_dark.astype(int), prob_dark)), 6) if is_dark.any() else 0.0,
        "dark_recall_at_theta_high": round(float((flagged & is_dark).sum() / max(1, is_dark.sum())), 6),
        "fdr_white_at_theta_high": round(float((flagged & is_white).sum() / max(1, is_white.sum())), 6),
        "fdr_salvageable_at_theta_high": round(
            float((flagged & is_salv).sum() / max(1, is_salv.sum())), 6
        )
        if is_salv.any()
        else 0.0,
        "white_cold_fpr_at_theta_mid": round(float((flagged_mid & is_white).sum() / max(1, is_white.sum())), 6),
    }

    n_files = len(df)
    energy_per_1k = (reading.energy_joules / n_files * 1000.0) if n_files else 0.0
    latency_ms = (reading.wall_time_s / n_files * 1000.0) if n_files else 0.0
    infer_co2 = joules_to_co2_kg(reading.energy_joules, cfg.power_model)

    metrics_payload: dict[str, Any] = {
        "repro_metadata": build_repro_metadata(
            cfg, extra={"model_artifact_sha256": meta["model_artifact_sha256"]}
        ),
        "artifact_format": artifact_format,
        "artifact_filename": meta["artifact_filename"],
        "calibration_method": meta.get("calibration_method"),
        "best_ablation": ablation,
        "best_model": meta["best_model"],
        "n_files": n_files,
        "chosen_theta_high": theta_high,
        "chosen_theta_mid": theta_mid,
        "tier_counts": {k: int((tiers == k).sum()) for k in ("high_rot", "uncertain_rot", "salvageable")},
        "heldout_metrics": heldout_metrics,
        "energy": reading.to_dict(),
        "energy_joules_per_1k_files": round(energy_per_1k, 6),
        "latency_ms_per_file": round(latency_ms, 6),
        "infer_co2_kg": round(infer_co2, 10),
        "library_versions_train": meta.get("library_versions", {}),
        "library_versions_infer": _runtime_versions(),
        "predictions_path": str(preds_path),
    }

    metrics_path = res_root / "inference_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("=" * 66)
    print("  CT213 Frozen-Artifact Inference Complete (Zero Retraining)")
    print("=" * 66)
    print(f"  Model     : {ablation} / {meta['best_model']} ({artifact_format})")
    print(f"  Calib     : {meta.get('calibration_method', 'none')}")
    print(f"  Files     : {n_files}")
    print(f"  Held-out  : acc={heldout_metrics['accuracy']:.4f}  f1={heldout_metrics['f1_macro']:.4f}  pr_auc={heldout_metrics['dark_pr_auc']:.4f}")
    print(
        f"  FDR@{theta_high:.2f}  : white={heldout_metrics['fdr_white_at_theta_high']:.4f}  "
        f"salvageable={heldout_metrics['fdr_salvageable_at_theta_high']:.4f}  "
        f"recall={heldout_metrics['dark_recall_at_theta_high']:.4f}  "
        f"cold_fpr@{theta_mid:.2f}={heldout_metrics['white_cold_fpr_at_theta_mid']:.4f}"
    )
    print(f"  Energy    : {reading.energy_joules:.4f} J ({reading.measurement_mode}) | {energy_per_1k:.4f} J/1k files")
    print(f"  C_infer   : {infer_co2:.8f} kg CO2 | latency={latency_ms:.4f} ms/file | peak_rss={reading.peak_rss_mb:.1f} MB")
    print(f"  Saved to  : {metrics_path}")
    print("=" * 66)
    return metrics_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen-artifact inference on held-out datastore.")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--datastore", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--external-energy-joules", type=float, default=None)
    parser.add_argument("--external-mode", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run_inference(
        cfg=cfg,
        datastore_dir=Path(args.datastore) if args.datastore else None,
        models_dir=Path(args.models_dir) if args.models_dir else None,
        results_dir=Path(args.results_dir) if args.results_dir else None,
        manifest_path=Path(args.manifest) if args.manifest else None,
        external_energy_joules=args.external_energy_joules,
        external_mode=args.external_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
