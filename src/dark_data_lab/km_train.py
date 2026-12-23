"""Chronological ML training, feature ablations, SHAP, CodeCarbon, and frozen artifact export.

Runs on Kaggle (or locally for verification) strictly on the training slice
``created_ts < T_split``. Exports:
  - ``model.onnx`` (or version-pinned ``model.joblib`` fallback if ONNX op unsupported)
  - ``vectorizer_vocab.json`` (pure JSON TF-IDF spec for zero-pickle parity)
  - ``scaler_params.json`` (optional mean/scale JSON for LogisticRegression)
  - ``models/artifact_meta.json`` (SHA-256, library versions, T_split, CodeCarbon C_train)
  - ``results/classification_benchmark.json`` (3x3 Mean±SD, FDR curve, SHAP top-20)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from dark_data_lab.config import ExperimentConfig, build_repro_metadata, load_config
from dark_data_lab.dataset_split import (
    CLASSES,
    LABEL_MAP,
    make_expanding_chronological_folds,
)
from dark_data_lab.features import (
    METADATA_FEATURE_NAMES,
    build_metadata_matrix,
    combine_features,
    export_tfidf_vectorizer,
    resolve_source_ref_ts,
    transform_tfidf_from_json,
    validate_feature_columns,
)

ABLATIONS: tuple[str, ...] = ("metadata_only", "km_text_only", "km_plus_metadata")
MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "random_forest", "lightgbm")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_model(name: str, seed: int) -> Any:
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "lightgbm":
        return LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            class_weight="balanced",
            objective="multiclass",
            num_class=3,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
    raise ValueError(f"Unknown model name: {name}")


def _cap_per_class(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Cap each class deterministically while preserving chronological ordering."""
    if cap <= 0:
        return df.reset_index(drop=True)
    parts: list[pd.DataFrame] = []
    for cls in CLASSES:
        sub = df[df["ground_truth_label"] == cls]
        if len(sub) > cap:
            sub = sub.sample(n=cap, random_state=seed)
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["source_dataset", "created_ts", "file_id"], kind="mergesort").reset_index(drop=True)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    y_dark = (y_true == LABEL_MAP["dark"]).astype(int)
    pr_auc_dark = float(average_precision_score(y_dark, y_proba[:, LABEL_MAP["dark"]])) if y_dark.sum() > 0 else 0.0
    prec, rec, f1_c, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "dark_pr_auc": pr_auc_dark,
        "per_class_precision": {CLASSES[i]: float(prec[i]) for i in range(3)},
        "per_class_recall": {CLASSES[i]: float(rec[i]) for i in range(3)},
        "per_class_f1": {CLASSES[i]: float(f1_c[i]) for i in range(3)},
    }


def _threshold_sweep(
    y_true: np.ndarray,
    dark_subtypes: np.ndarray,
    prob_dark: np.ndarray,
    thresholds: tuple[float, ...],
) -> list[dict[str, float]]:
    """Compute Dark Recall vs False Deletion Rate (FDR) on white and cold_salvageable."""
    is_true_dark = y_true == LABEL_MAP["dark"]
    is_true_white = y_true == LABEL_MAP["white"]
    is_salvageable = dark_subtypes == "cold_salvageable"
    n_dark = max(1, int(is_true_dark.sum()))
    n_white = max(1, int(is_true_white.sum()))
    n_salv = max(1, int(is_salvageable.sum()))

    rows: list[dict[str, float]] = []
    for theta in thresholds:
        flagged = prob_dark >= theta
        dark_recall = float((flagged & is_true_dark).sum() / n_dark)
        fdr_white = float((flagged & is_true_white).sum() / n_white)
        fdr_salv = float((flagged & is_salvageable).sum() / n_salv) if is_salvageable.any() else 0.0
        rows.append(
            {
                "threshold": float(theta),
                "flagged_count": int(flagged.sum()),
                "dark_recall": round(dark_recall, 6),
                "fdr_white": round(fdr_white, 6),
                "fdr_salvageable": round(fdr_salv, 6),
            }
        )
    return rows


def _extract_shap_top_features(
    model: Any,
    X_sample_dense: np.ndarray,
    feature_names: list[str],
    top_k: int = 20,
) -> tuple[list[dict[str, Any]], str]:
    """Compute top-K feature importances using Tree SHAP (fallback to native importance)."""
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_sample_dense)
        if isinstance(sv, list):
            # Multi-class list of (N, F) arrays -> mean |SHAP| over dark class (idx 2) or all classes.
            arr = np.mean([np.abs(np.asarray(a)) for a in sv], axis=0)
            imp = arr.mean(axis=0)
        else:
            sv_arr = np.asarray(sv)
            if sv_arr.ndim == 3:
                # (N, F, C) -> mean |SHAP| across samples & classes
                imp = np.abs(sv_arr).mean(axis=(0, 2))
            else:
                imp = np.abs(sv_arr).mean(axis=0)
        method = "tree_shap"
    except Exception:
        imp = np.asarray(getattr(model, "feature_importances_", np.zeros(len(feature_names))), dtype=np.float64)
        method = "native_feature_importance_fallback"

    order = np.argsort(imp)[::-1][:top_k]
    top = [
        {"feature": feature_names[int(idx)], "importance": round(float(imp[int(idx)]), 8)}
        for idx in order
    ]
    return top, method


def _export_frozen_model(
    *,
    model_name: str,
    model: Any,
    n_features: int,
    X_check: np.ndarray,
    models_dir: Path,
) -> tuple[Path, str, float | None, dict[str, str]]:
    """Export frozen classifier as ONNX (preferred) with numerical parity check."""
    models_dir.mkdir(parents=True, exist_ok=True)
    native_proba = model.predict_proba(X_check).astype(np.float32)

    onnx_path = models_dir / "model.onnx"
    try:
        import onnxruntime as ort

        if model_name == "lightgbm":
            from onnxmltools import convert_lightgbm
            from onnxmltools.convert.common.data_types import FloatTensorType as LgbmFloatTensorType

            lgbm_types = [("float_input", LgbmFloatTensorType([None, int(n_features)]))]
            try:
                onnx_model = convert_lightgbm(model, initial_types=lgbm_types, zipmap=False)
            except TypeError:
                onnx_model = convert_lightgbm(
                    model,
                    initial_types=lgbm_types,
                    options={id(model): {"zipmap": False}},
                )
        else:
            from skl2onnx import convert_sklearn
            from skl2onnx.common.data_types import FloatTensorType as SkFloatTensorType

            sk_types = [("float_input", SkFloatTensorType([None, int(n_features)]))]
            onnx_model = convert_sklearn(
                model,
                initial_types=sk_types,
                options={id(model): {"zipmap": False}},
            )

        with onnx_path.open("wb") as fh:
            fh.write(onnx_model.SerializeToString())

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        outputs = sess.run(None, {in_name: np.asarray(X_check, dtype=np.float32)})
        onnx_proba = np.asarray(outputs[1], dtype=np.float32)
        if onnx_proba.ndim == 1 or onnx_proba.shape != native_proba.shape:
            raise RuntimeError(f"Unexpected ONNX proba shape {onnx_proba.shape} vs {native_proba.shape}")
        max_diff = float(np.max(np.abs(native_proba - onnx_proba)))
        if max_diff >= 1e-4:
            raise RuntimeError(f"ONNX parity exceeded tolerance: max_diff={max_diff:.6e}")
        return onnx_path, "onnx", max_diff, {"onnx_file": onnx_path.name}
    except Exception as exc:
        warnings.warn(f"ONNX export/parity check failed ({exc}); falling back to version-pinned joblib.")
        if onnx_path.exists():
            onnx_path.unlink()
        joblib_path = models_dir / "model.joblib"
        joblib.dump(model, joblib_path)
        return joblib_path, "joblib_fallback", None, {"joblib_file": joblib_path.name, "fallback_reason": str(exc)}


def _collect_library_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "onnxruntime", "pypdf", "pyarrow", "shap", "codecarbon"):
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "unknown"))
        except Exception:
            versions[mod] = "not_installed"
    return versions


def _summarize_fold_metrics(fold_list: list[dict[str, Any]]) -> dict[str, Any]:
    acc = np.array([m["accuracy"] for m in fold_list], dtype=np.float64)
    f1m = np.array([m["f1_macro"] for m in fold_list], dtype=np.float64)
    pr = np.array([m["dark_pr_auc"] for m in fold_list], dtype=np.float64)
    out = {
        "accuracy_mean": round(float(acc.mean()), 6),
        "accuracy_std": round(float(acc.std(ddof=1)) if len(acc) > 1 else 0.0, 6),
        "f1_macro_mean": round(float(f1m.mean()), 6),
        "f1_macro_std": round(float(f1m.std(ddof=1)) if len(f1m) > 1 else 0.0, 6),
        "dark_pr_auc_mean": round(float(pr.mean()), 6),
        "dark_pr_auc_std": round(float(pr.std(ddof=1)) if len(pr) > 1 else 0.0, 6),
        "folds": fold_list,
    }
    return out


def run_training(
    *,
    cfg: ExperimentConfig,
    train_df: pd.DataFrame,
    texts: list[str],
    ref_ts_per_source: dict[str, float],
    t_split_per_source: dict[str, float],
    output_models_dir: Path | None = None,
    output_results_dir: Path | None = None,
    enable_codecarbon: bool = True,
) -> dict[str, Any]:
    """Run expanding chronological CV, 3x3 ablations, SHAP, CodeCarbon, and export artifact."""
    validate_feature_columns(list(METADATA_FEATURE_NAMES))

    models_dir = output_models_dir or cfg.paths.models_dir
    results_dir = output_results_dir or cfg.paths.results_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = train_df.copy().reset_index(drop=True)
    if len(texts) != len(df):
        raise ValueError(f"texts length ({len(texts)}) != train_df length ({len(df)})")
    df["_text_idx"] = np.arange(len(df), dtype=np.int64)
    df = _cap_per_class(df, cfg.experiment.per_class_cap, cfg.experiment.seeds[0])
    capped_texts = [texts[int(i)] for i in df["_text_idx"].to_numpy()]
    df = df.drop(columns=["_text_idx"])

    y = df["ground_truth_label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    subtypes = df["dark_subtype"].to_numpy()
    refs = resolve_source_ref_ts(df, ref_ts_per_source)
    meta_all = build_metadata_matrix(df, refs, cfg.corpus)

    folds = make_expanding_chronological_folds(df, n_folds=cfg.experiment.n_chronological_folds)
    seed = cfg.experiment.seeds[0]

    tracker = None
    codecarbon_meta: dict[str, Any] = {
        "enabled": False,
        "emissions_kg_co2": 0.0,
        "energy_kwh": 0.0,
        "duration_s": 0.0,
        "measurement_mode": "disabled",
    }
    if enable_codecarbon:
        try:
            from codecarbon import EmissionsTracker

            tracker = EmissionsTracker(
                project_name=cfg.project_name,
                output_dir=str(results_dir),
                save_to_file=False,
                log_level="error",
            )
            tracker.start()
        except Exception as exc1:
            try:
                from codecarbon import OfflineEmissionsTracker

                tracker = OfflineEmissionsTracker(
                    project_name=cfg.project_name,
                    output_dir=str(results_dir),
                    save_to_file=False,
                    country_iso_code=cfg.kaggle.train_limits.codecarbon_country_iso,
                    log_level="error",
                )
                tracker.start()
            except Exception as exc2:
                codecarbon_meta["measurement_mode"] = f"unavailable:{exc1}|{exc2}"

    try:
        cv_results: dict[str, dict[str, Any]] = {}
        oof_store: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for ablation in ABLATIONS:
            cv_results[ablation] = {}
            for model_name in MODEL_NAMES:
                fold_metrics: list[dict[str, Any]] = []
                oof_y: list[np.ndarray] = []
                oof_sub: list[np.ndarray] = []
                oof_prob: list[np.ndarray] = []

                for fold_idx, (tr_idx, va_idx) in enumerate(folds):
                    tr_texts = [capped_texts[int(i)] for i in tr_idx]
                    va_texts = [capped_texts[int(i)] for i in va_idx]

                    if ablation != "metadata_only":
                        vec = TfidfVectorizer(
                            max_features=cfg.experiment.tfidf_max_features,
                            ngram_range=cfg.experiment.tfidf_ngram_range,
                            min_df=cfg.experiment.tfidf_min_df,
                            dtype=np.float32,
                        )
                        tr_tfidf = vec.fit_transform(tr_texts)
                        va_tfidf = vec.transform(va_texts)
                    else:
                        tr_tfidf = None
                        va_tfidf = None

                    scaler_spec: dict[str, Any] | None = None
                    if model_name == "logistic_regression" and ablation != "km_text_only":
                        sc = StandardScaler()
                        sc.fit(meta_all[tr_idx])
                        scaler_spec = {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist()}

                    X_tr = combine_features(ablation, tr_tfidf, meta_all[tr_idx], scaler_spec=scaler_spec)
                    X_va = combine_features(ablation, va_tfidf, meta_all[va_idx], scaler_spec=scaler_spec)

                    clf = _make_model(model_name, seed + fold_idx)
                    if model_name == "lightgbm":
                        clf.fit(X_tr, y[tr_idx])
                        proba = clf.predict_proba(X_va)
                    else:
                        clf.fit(X_tr, y[tr_idx])
                        proba = clf.predict_proba(X_va)
                    pred = np.argmax(proba, axis=1)

                    fold_metrics.append(_compute_metrics(y[va_idx], pred, proba))
                    oof_y.append(y[va_idx])
                    oof_sub.append(subtypes[va_idx])
                    oof_prob.append(proba)

                cv_results[ablation][model_name] = _summarize_fold_metrics(fold_metrics)
                oof_store[(ablation, model_name)] = (
                    np.concatenate(oof_y),
                    np.concatenate(oof_sub),
                    np.vstack(oof_prob),
                )

        # Pick winning (ablation, model) by Dark PR-AUC then Macro F1.
        best_key = max(
            ((ab, mn) for ab in ABLATIONS for mn in MODEL_NAMES),
            key=lambda k: (cv_results[k[0]][k[1]]["dark_pr_auc_mean"], cv_results[k[0]][k[1]]["f1_macro_mean"]),
        )
        best_ablation, best_model_name = best_key
        oof_y_best, oof_sub_best, oof_prob_best = oof_store[best_key]
        threshold_curve = _threshold_sweep(
            oof_y_best, oof_sub_best, oof_prob_best[:, LABEL_MAP["dark"]], cfg.experiment.thresholds
        )

        # Fit final winning model on FULL training slice (ts < T_split).
        tfidf_json: dict[str, Any] | None = None
        final_tfidf_mat = None
        tfidf_feature_names: list[str] = []
        if best_ablation != "metadata_only":
            final_vec = TfidfVectorizer(
                max_features=cfg.experiment.tfidf_max_features,
                ngram_range=cfg.experiment.tfidf_ngram_range,
                min_df=cfg.experiment.tfidf_min_df,
                dtype=np.float32,
            )
            final_vec.fit(capped_texts)
            tfidf_path = models_dir / "vectorizer_vocab.json"
            tfidf_json = export_tfidf_vectorizer(final_vec, tfidf_path)
            final_tfidf_mat = transform_tfidf_from_json(capped_texts, tfidf_json)
            inv_vocab = {idx: term for term, idx in tfidf_json["vocabulary"].items()}
            tfidf_feature_names = [f"tfidf:{inv_vocab[i]}" for i in range(len(inv_vocab))]

        scaler_spec_final: dict[str, Any] | None = None
        if best_model_name == "logistic_regression" and best_ablation != "km_text_only":
            sc_final = StandardScaler().fit(meta_all)
            scaler_spec_final = {"mean": sc_final.mean_.tolist(), "scale": sc_final.scale_.tolist()}
            with (models_dir / "scaler_params.json").open("w", encoding="utf-8") as fh:
                json.dump(scaler_spec_final, fh, indent=2, sort_keys=True)

        X_full = combine_features(best_ablation, final_tfidf_mat, meta_all, scaler_spec=scaler_spec_final)
        if best_ablation == "metadata_only":
            feature_names = list(METADATA_FEATURE_NAMES)
        elif best_ablation == "km_text_only":
            feature_names = tfidf_feature_names
        else:
            feature_names = tfidf_feature_names + list(METADATA_FEATURE_NAMES)
        validate_feature_columns(feature_names)

        final_model = _make_model(best_model_name, seed)
        final_model.fit(X_full, y)

        # Best tree model for SHAP feature importance.
        if best_model_name in ("random_forest", "lightgbm"):
            shap_model = final_model
        else:
            shap_model = _make_model("lightgbm", seed)
            shap_model.fit(X_full, y)

        sample_n = min(300, X_full.shape[0])
        X_shap = X_full[:sample_n].toarray().astype(np.float32)
        shap_top, shap_method = _extract_shap_top_features(shap_model, X_shap, feature_names, top_k=20)

        artifact_path, artifact_format, onnx_max_diff, format_meta = _export_frozen_model(
            model_name=best_model_name,
            model=final_model,
            n_features=X_full.shape[1],
            X_check=X_full[: min(64, X_full.shape[0])].toarray().astype(np.float32),
            models_dir=models_dir,
        )
    finally:
        if tracker is not None:
            try:
                emissions = tracker.stop()
                data = tracker.final_emissions_data
                codecarbon_meta = {
                    "enabled": True,
                    "emissions_kg_co2": float(emissions or 0.0),
                    "energy_kwh": float(getattr(data, "energy_consumed", 0.0) or 0.0),
                    "duration_s": float(getattr(data, "duration", 0.0) or 0.0),
                    "region": str(getattr(data, "region", "unknown")),
                    "country_iso_code": str(getattr(data, "country_iso_code", cfg.kaggle.train_limits.codecarbon_country_iso)),
                    "measurement_mode": "codecarbon_tracker",
                }
            except Exception as exc:
                codecarbon_meta["measurement_mode"] = f"stop_error:{exc}"

    artifact_sha256 = _sha256_file(artifact_path)
    tfidf_sha256 = _sha256_file(models_dir / "vectorizer_vocab.json") if tfidf_json is not None else None
    scaler_sha256 = _sha256_file(models_dir / "scaler_params.json") if scaler_spec_final is not None else None

    artifact_meta: dict[str, Any] = {
        "schema_version": 2,
        "artifact_format": artifact_format,
        "artifact_filename": artifact_path.name,
        "model_artifact_sha256": artifact_sha256,
        "vectorizer_filename": "vectorizer_vocab.json" if tfidf_json is not None else None,
        "vectorizer_sha256": tfidf_sha256,
        "scaler_filename": "scaler_params.json" if scaler_spec_final is not None else None,
        "scaler_sha256": scaler_sha256,
        "onnx_max_proba_diff": onnx_max_diff,
        "format_details": format_meta,
        "best_ablation": best_ablation,
        "best_model": best_model_name,
        "n_features": int(X_full.shape[1]),
        "n_train_rows": int(len(df)),
        "t_split_per_source": t_split_per_source,
        "ref_ts_per_source": ref_ts_per_source,
        "chosen_theta_high": cfg.experiment.chosen_theta_high,
        "chosen_theta_mid": cfg.experiment.chosen_theta_mid,
        "codecarbon": codecarbon_meta,
        "library_versions": _collect_library_versions(),
        "repro_metadata": build_repro_metadata(cfg, extra={"model_artifact_sha256": artifact_sha256}),
    }
    meta_path = models_dir / "artifact_meta.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(artifact_meta, fh, indent=2)

    benchmark: dict[str, Any] = {
        "repro_metadata": build_repro_metadata(cfg, extra={"model_artifact_sha256": artifact_sha256}),
        "n_train_rows": int(len(df)),
        "n_folds": len(folds),
        "t_split_per_source": t_split_per_source,
        "ref_ts_per_source": ref_ts_per_source,
        "best_ablation": best_ablation,
        "best_model": best_model_name,
        "cv_results": cv_results,
        "threshold_sweep": threshold_curve,
        "shap_method": shap_method,
        "shap_top_20": shap_top,
        "codecarbon": codecarbon_meta,
    }
    bench_path = results_dir / "classification_benchmark.json"
    with bench_path.open("w", encoding="utf-8") as fh:
        json.dump(benchmark, fh, indent=2)

    return {"artifact_meta": artifact_meta, "benchmark": benchmark}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train frozen dark-data classifier from prepared train parquet.")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--train-manifest", required=True, help="Path to train_manifest.parquet")
    parser.add_argument("--train-texts", required=True, help="Path to train_texts.parquet with column 'text'")
    parser.add_argument("--meta-json", required=True, help="Path to split_meta.json with t_split/ref_ts")
    parser.add_argument("--no-codecarbon", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    train_df = pd.read_parquet(args.train_manifest)
    texts_df = pd.read_parquet(args.train_texts)
    with Path(args.meta_json).open("r", encoding="utf-8") as fh:
        split_meta = json.load(fh)

    out = run_training(
        cfg=cfg,
        train_df=train_df,
        texts=texts_df["text"].fillna("").astype(str).tolist(),
        ref_ts_per_source=split_meta["ref_ts_per_source"],
        t_split_per_source=split_meta["t_split_per_source"],
        enable_codecarbon=not args.no_codecarbon,
    )
    print(f"Best model: {out['benchmark']['best_ablation']} / {out['benchmark']['best_model']}")
    print(f"Artifact  : {out['artifact_meta']['artifact_filename']} ({out['artifact_meta']['artifact_format']})")
    print(f"SHA-256   : {out['artifact_meta']['model_artifact_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
