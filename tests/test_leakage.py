"""Zero-leakage, chronological split, ID disjointness, and feature parity tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from dark_data_lab.config import load_config
from dark_data_lab.dataset_split import (
    MANIFEST_COLUMNS,
    build_manifest_df,
    make_expanding_chronological_folds,
    sha256_bytes,
    split_temporal_manifest,
)
from dark_data_lab.features import (
    FORBIDDEN_COLUMNS,
    METADATA_FEATURE_NAMES,
    apply_platt_calibration,
    apply_svd_from_json,
    build_metadata_matrix,
    compute_metadata_row,
    export_svd_params,
    export_tfidf_vectorizer,
    extract_text_from_bytes,
    extract_text_from_file,
    resolve_source_ref_ts,
    transform_tfidf_from_json,
    validate_feature_columns,
)
from dark_data_lab.km_infer import run_inference
from dark_data_lab.km_train import (
    _fit_platt_per_class,
    _select_theta,
    _select_theta_mid,
    run_training,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "experiment.yaml"


def _make_synthetic_fixture(n_per_source: int = 36) -> tuple[pd.DataFrame, list[str]]:
    """Build deterministic multi-source, multi-class fixture for leakage unit tests."""
    rng = np.random.default_rng(42)
    records = []
    texts = []
    vocab = {
        "white": ["active", "quarterly", "production", "approved", "live", "revenue"],
        "grey": ["archived", "reference", "legacy", "review", "historical", "notes"],
        "dark": ["deleted", "superseded", "duplicate", "obsolete", "draft", "deprecated"],
    }
    exts_cycle = [".eml", ".log", ".pdf", ".json", ".txt", ".csv"]
    base_ts = {"enron": 978307200.0, "zanbil": 1548115200.0, "arxiv": 1609459200.0}
    step_s = {"enron": 86400.0 * 7, "zanbil": 3600.0, "arxiv": 86400.0 * 30}

    for src in ("enron", "zanbil", "arxiv"):
        for i in range(n_per_source):
            cls = ("white", "grey", "dark")[i % 3]
            subtype = "none" if cls != "dark" else ("cold_salvageable" if i % 6 == 2 else "rot_superseded")
            ext = exts_cycle[i % len(exts_cycle)]
            ts = base_ts[src] + i * step_s[src]
            # Deliberately place unique test-only token in tail rows to guard TF-IDF leakage.
            extra_tok = f" futureonlytok{i}" if i >= int(n_per_source * 0.70) else ""
            text = " ".join(rng.choice(vocab[cls], size=8, replace=True)) + f" {src} doc{i}{extra_tok}"
            payload = text.encode("utf-8")
            fid = f"{src}_{i:03d}"
            records.append(
                {
                    "file_id": fid,
                    "rel_path": f"{src}/{fid}{ext}",
                    "source_dataset": src,
                    "extension": ext,
                    "size_bytes": len(payload),
                    "created_ts": ts,
                    "last_access_ts": ts,
                    "history_access_count": int(i % 5),
                    "future_access_count": int(5 if cls == "white" else (1 if cls == "grey" else 0)),
                    "sha256": sha256_bytes(payload),
                    "is_duplicate": False,
                    "is_superseded": bool(subtype == "rot_superseded"),
                    "ground_truth_label": cls,
                    "dark_subtype": subtype,
                }
            )
            texts.append(text)

    df = build_manifest_df(records)
    return df, texts


def test_forbidden_columns_rejected():
    validate_feature_columns(list(METADATA_FEATURE_NAMES))
    for col in ("future_access_count", "ground_truth_label", "dark_subtype", "rel_path", "white_leak/white/x"):
        with pytest.raises(ValueError):
            validate_feature_columns(list(METADATA_FEATURE_NAMES) + [col])
    assert {"future_access_count", "ground_truth_label", "dark_subtype", "rel_path"}.issubset(FORBIDDEN_COLUMNS)


def test_temporal_split_and_disjointness_per_source():
    df, _ = _make_synthetic_fixture(n_per_source=30)
    assert tuple(df.columns) == MANIFEST_COLUMNS
    split = split_temporal_manifest(df, quantile=0.70)

    assert len(split.train_df) > 0 and len(split.test_df) > 0
    assert set(split.train_df["file_id"]).isdisjoint(set(split.test_df["file_id"]))

    non_dup_train = split.train_df[~split.train_df["is_duplicate"]]
    non_dup_test = split.test_df[~split.test_df["is_duplicate"]]
    assert set(non_dup_train["sha256"]).isdisjoint(set(non_dup_test["sha256"]))

    for src in df["source_dataset"].unique():
        tr_s = split.train_df[split.train_df["source_dataset"] == src]
        te_s = split.test_df[split.test_df["source_dataset"] == src]
        assert len(tr_s) > 0 and len(te_s) > 0
        assert tr_s["created_ts"].max() <= te_s["created_ts"].min()
        assert tr_s["created_ts"].max() < split.t_split_per_source[src]
        assert te_s["created_ts"].min() >= split.t_split_per_source[src]


def test_serializers_strip_label_leaking_headers_and_versions():
    from dark_data_lab.dataset_split import format_arxiv_metadata_bytes, format_enron_bytes

    raw_email = (
        "Message-ID: <1@example>\n"
        "Date: Mon, 14 May 2001 16:39:00 -0700 (PDT)\n"
        "From: alice@enron.com\n"
        "To: bob@enron.com\n"
        "Subject: Budget update\n"
        "X-Folder: \\Alice_Test\\Deleted Items\n"
        "X-Origin: Alice-A\n"
        "X-FileName: alice.pst\n\n"
        "Please review Q2 spreadsheet.\n"
    )
    eml_txt = format_enron_bytes(raw_email, ".eml").decode("utf-8")
    assert "x-folder" not in eml_txt.lower()
    assert "x-origin" not in eml_txt.lower()
    assert "x-filename" not in eml_txt.lower()
    assert "Budget update" in eml_txt and "Q2 spreadsheet" in eml_txt

    paper = {"id": "2301.00001", "categories": "cs.LG", "title": "Test", "authors": "A. B.", "abstract": "Body."}
    ver = {"version": "v1", "created": "Mon, 2 Jan 2023 00:00:00 GMT"}
    for ext in (".json", ".tex"):
        txt = format_arxiv_metadata_bytes(paper, ver, ext).decode("utf-8").lower()
        assert "version" not in txt
        assert "v1" not in txt
        assert "body." in txt


def test_parse_nginx_line_zanbil_format():
    from dark_data_lab.dataset_split import parse_nginx_line

    line = '54.36.149.41 - - [22/Jan/2019:03:56:14 +0330] "GET /filter/27?foo=1 HTTP/1.1" 200 30577 "-" "Mozilla/5.0" "-"\n'
    parsed = parse_nginx_line(line)
    assert parsed is not None
    ts, path, status, b_sent = parsed
    assert path == "/filter/27"
    assert status == 200
    assert b_sent == 30577
    assert ts > 1548000000.0


def test_single_era_global_split_ordering():
    df, _ = _make_synthetic_fixture(n_per_source=30)
    one = df[df["source_dataset"] == "arxiv"].copy()
    cutoff = float(one["created_ts"].quantile(0.70))
    split = split_temporal_manifest(one, single_era_cutoff_ts=cutoff)
    assert split.train_df["created_ts"].max() <= split.test_df["created_ts"].min()


def test_expanding_chronological_folds_strict_ordering():
    df, _ = _make_synthetic_fixture(n_per_source=36)
    split = split_temporal_manifest(df, quantile=0.70)
    tr_df = split.train_df.reset_index(drop=True)
    folds = make_expanding_chronological_folds(tr_df, n_folds=5)
    assert len(folds) == 5

    for tr_idx, va_idx in folds:
        assert set(tr_idx.tolist()).isdisjoint(set(va_idx.tolist()))
        tr_part = tr_df.iloc[tr_idx]
        va_part = tr_df.iloc[va_idx]
        for src in tr_df["source_dataset"].unique():
            assert tr_part[tr_part["source_dataset"] == src]["created_ts"].max() <= (
                va_part[va_part["source_dataset"] == src]["created_ts"].min()
            )


def test_features_in_memory_vs_on_disk_and_tfidf_json_parity(tmp_path: Path):
    cfg = load_config(CONFIG_PATH)
    sample_text = "Quarterly active production report for review and archival policy compliance."
    sample_bytes = sample_text.encode("utf-8")
    f_path = tmp_path / "sample.eml"
    f_path.write_bytes(sample_bytes)

    assert extract_text_from_bytes(sample_bytes, ".eml", 4096) == extract_text_from_file(f_path, 4096)

    df = pd.DataFrame(
        [
            {
                "source_dataset": "enron",
                "extension": ".eml",
                "size_bytes": len(sample_bytes),
                "created_ts": 978307200.0,
                "last_access_ts": 978393600.0,
                "history_access_count": 3,
            }
        ]
    )
    ref_ts = 979000000.0
    mat = build_metadata_matrix(df, np.array([ref_ts]), cfg.corpus)
    row = compute_metadata_row(
        extension=".eml",
        size_bytes=len(sample_bytes),
        created_ts=978307200.0,
        last_access_ts=978393600.0,
        history_access_count=3,
        ref_ts=ref_ts,
        corpus_cfg=cfg.corpus,
    )
    np.testing.assert_allclose(mat[0], np.asarray(row, dtype=np.float32), rtol=0, atol=1e-6)

    texts = [
        "active quarterly production live approved",
        "archived reference legacy notes historical",
        "deleted superseded duplicate obsolete draft",
    ]
    vec = TfidfVectorizer(max_features=100, ngram_range=(1, 2), min_df=1, dtype=np.float32)
    sk_mat = vec.fit_transform(texts).toarray()
    spec = export_tfidf_vectorizer(vec, tmp_path / "vocab.json")
    py_mat = transform_tfidf_from_json(texts + ["unseen futureonlytok99"], spec).toarray()
    np.testing.assert_allclose(sk_mat, py_mat[:3], rtol=1e-5, atol=1e-6)
    assert "futureonlytok99" not in spec["vocabulary"]


def test_training_pipeline_no_test_vocab_leakage_and_artifact_meta(tmp_path: Path):
    cfg = load_config(CONFIG_PATH)
    df, texts = _make_synthetic_fixture(n_per_source=36)
    text_map = dict(zip(df["file_id"].tolist(), texts))
    split = split_temporal_manifest(df, quantile=0.70)
    tr_texts = [text_map[fid] for fid in split.train_df["file_id"].tolist()]

    # Tiny config override for fast unit test (min_df=1 so tokens survive).
    import dataclasses

    fast_exp = dataclasses.replace(cfg.experiment, tfidf_min_df=1, tfidf_max_features=200, n_chronological_folds=3)
    fast_cfg = dataclasses.replace(cfg, experiment=fast_exp)

    out = run_training(
        cfg=fast_cfg,
        train_df=split.train_df,
        texts=tr_texts,
        ref_ts_per_source=split.ref_ts_per_source,
        t_split_per_source=split.t_split_per_source,
        output_models_dir=tmp_path / "models",
        output_results_dir=tmp_path / "results",
        enable_codecarbon=False,
    )

    meta_path = tmp_path / "models" / "artifact_meta.json"
    bench_path = tmp_path / "results" / "classification_benchmark.json"
    assert meta_path.is_file() and bench_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    assert meta["model_artifact_sha256"]
    assert set(bench["cv_results"].keys()) == {"metadata_only", "km_text_only", "km_plus_metadata"}
    for ab in bench["cv_results"].values():
        assert set(ab.keys()) == {"logistic_regression", "random_forest", "lightgbm"}
    assert len(bench["threshold_sweep"]) == len(cfg.experiment.thresholds)
    assert len(bench["shap_top_20"]) > 0

    vocab_path = tmp_path / "models" / "vectorizer_vocab.json"
    if vocab_path.is_file():
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))["vocabulary"]
        assert not any(tok.startswith("futureonlytok") for tok in vocab), "Test-only token leaked into TF-IDF vocab!"

    # Verify Phase C calibration, Pareto selection, and companion artifact SHA-256 metadata.
    assert meta["calibration_method"] == "platt_logit_sigmoid_per_class"
    assert meta["calibration_filename"] == "calibration_params.json"
    assert (tmp_path / "models" / "calibration_params.json").is_file()
    assert meta["theta_selection"]["calibration_mode"] == "oof_chronological_split"
    assert meta["chosen_theta_mid"] <= meta["chosen_theta_high"]
    if meta["best_ablation"] != "metadata_only":
        assert meta["svd_filename"] == "svd_params.json"
        assert (tmp_path / "models" / "svd_params.json").is_file()
    if meta["best_ablation"] != "km_text_only":
        assert meta["scaler_filename"] == "scaler_params.json"
        assert (tmp_path / "models" / "scaler_params.json").is_file()

    # Verify end-to-end km_infer loads exported JSON artifacts (TF-IDF, SVD, scaler, calibration) cleanly.
    ds_dir = tmp_path / "datastore"
    ds_dir.mkdir(parents=True, exist_ok=True)
    test_df = split.test_df.reset_index(drop=True)
    for row in test_df.itertuples(index=False):
        fp = ds_dir / str(row.rel_path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(text_map[str(row.file_id)], encoding="utf-8")
    man_path = ds_dir / "manifest.parquet"
    test_df.to_parquet(man_path, index=False)

    inf_out = run_inference(
        cfg=fast_cfg,
        datastore_dir=ds_dir,
        models_dir=tmp_path / "models",
        results_dir=tmp_path / "infer_results",
        manifest_path=man_path,
    )
    assert inf_out["n_files"] == len(test_df)
    assert inf_out["calibration_method"] == "platt_logit_sigmoid_per_class"
    assert inf_out["chosen_theta_high"] == meta["chosen_theta_high"]
    assert inf_out["chosen_theta_mid"] == meta["chosen_theta_mid"]

    # Also sanity-check resolve_source_ref_ts maps cleanly.
    refs = resolve_source_ref_ts(split.train_df, split.ref_ts_per_source)
    assert len(refs) == len(split.train_df)
    assert np.all(refs >= split.train_df["created_ts"].to_numpy())


def test_svd_json_parity_and_zero_row_safety(tmp_path: Path):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import Normalizer

    texts = [
        "active quarterly production live approved budget",
        "archived reference legacy notes historical review",
        "deleted superseded duplicate obsolete draft deprecated",
        "production revenue quarterly approved spreadsheet",
        "legacy archived review compliance policy",
    ]
    vec = TfidfVectorizer(max_features=100, ngram_range=(1, 2), min_df=1, sublinear_tf=True, dtype=np.float32)
    tfidf_sk = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=3, random_state=7)
    sk_out = Normalizer(norm="l2").fit_transform(svd.fit_transform(tfidf_sk)).astype(np.float32)

    tfidf_spec = export_tfidf_vectorizer(vec, tmp_path / "vocab.json")
    svd_spec = export_svd_params(svd, tmp_path / "svd.json")
    assert "mean" not in svd_spec

    # Include an unseen-only text to verify zero-vector handling without NaNs.
    py_tfidf = transform_tfidf_from_json(texts + ["zzzzzz unseenonly"], tfidf_spec)
    py_out = apply_svd_from_json(py_tfidf, svd_spec)
    np.testing.assert_allclose(sk_out, py_out[: len(texts)], rtol=1e-5, atol=1e-6)
    assert np.all(py_out[-1] == 0.0)


def test_platt_logit_calibration_and_pareto_selection():
    rng = np.random.default_rng(7)
    n = 300
    y = np.array([0, 1, 2] * (n // 3), dtype=np.int64)
    # Well-separated raw probabilities that span near 0 and 1.
    raw = np.full((n, 3), 0.05, dtype=np.float64)
    raw[np.arange(n), y] = 0.90
    raw += rng.uniform(0.0, 0.02, size=raw.shape)
    raw /= raw.sum(axis=1, keepdims=True)

    params = _fit_platt_per_class(raw, y)
    cal = apply_platt_calibration(raw, params)
    assert cal.shape == raw.shape
    np.testing.assert_allclose(cal.sum(axis=1), np.ones(n), atol=1e-5)
    # True Platt scaling in logit space must NOT cap high-confidence probs at ~0.73.
    assert float(cal[y == 2, 2].mean()) > 0.90

    rows = [
        {"threshold": 0.40, "dark_recall": 0.95, "fdr_white": 0.06, "fdr_salvageable": 0.02, "white_cold_fpr": 0.06},
        {"threshold": 0.50, "dark_recall": 0.88, "fdr_white": 0.03, "fdr_salvageable": 0.01, "white_cold_fpr": 0.03},
        {"threshold": 0.65, "dark_recall": 0.72, "fdr_white": 0.008, "fdr_salvageable": 0.005, "white_cold_fpr": 0.008},
        {"threshold": 0.80, "dark_recall": 0.40, "fdr_white": 0.002, "fdr_salvageable": 0.0, "white_cold_fpr": 0.002},
    ]
    sel_high = _select_theta(rows, white_fdr_cap=0.01, salvageable_fdr_cap=0.01)
    sel_mid = _select_theta_mid(rows, white_cold_fpr_cap=0.05)
    assert sel_high is not None and sel_high["threshold"] == 0.65
    assert sel_mid is not None and sel_mid["threshold"] == 0.50


def test_get_git_commit_env_and_file_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from dark_data_lab.config import get_git_commit

    monkeypatch.setenv("DDL_GIT_COMMIT", "abc123def456")
    assert get_git_commit(tmp_path) == "abc123def456"
    monkeypatch.delenv("DDL_GIT_COMMIT", raising=False)
    (tmp_path / "git_commit.txt").write_text("deadbeef001122\n", encoding="utf-8")
    assert get_git_commit(tmp_path) == "deadbeef001122"
