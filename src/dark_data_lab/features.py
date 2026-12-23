"""Shared 4 KB text & metadata feature extractor (Kaggle training + CT213 inference parity).

Both ``km_train.py`` (Kaggle cloud) and ``km_infer.py`` (Proxmox CT213) MUST
call these exact functions so there is zero train/test feature skew and zero
target leakage.
"""
from __future__ import annotations

import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from pypdf import PdfReader

from dark_data_lab.config import CorpusConfig

SECONDS_PER_DAY = 86400.0

METADATA_FEATURE_NAMES: tuple[str, ...] = (
    "log_age_days",
    "log_size_kb",
    "extension_code",
    "history_access_count",
    "days_since_last_access",
)

FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "future_access_count",
        "ground_truth_label",
        "dark_subtype",
        "rel_path",
        "file_id",
        "sha256",
        "is_duplicate",
        "is_superseded",
        "label",
    }
)

LABEL_SUBSTRINGS: tuple[str, ...] = (
    "/white/",
    "/grey/",
    "/dark/",
    "rot_duplicate",
    "rot_superseded",
    "rot_deleted",
    "rot_obsolete",
    "cold_salvageable",
)

# Matches sklearn TfidfVectorizer default token_pattern = r"(?u)\b\w\w+\b".
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def extract_text_from_bytes(
    data: bytes,
    extension: str,
    read_window_bytes: int = 4096,
    *,
    max_pdf_pages: int = 3,
) -> str:
    """Extract at most ``read_window_bytes`` characters of text from raw bytes.

    Handles ``.pdf`` via ``pypdf`` (with corrupt-PDF protection) and all text
    formats (``.eml``, ``.log``, ``.txt``, ``.csv``, ``.tex``, ``.json``,
    ``.html``) via UTF-8 decoding with ``errors="ignore"``.
    """
    ext = extension.lower()
    if ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data), strict=False)
            chunks: list[str] = []
            collected = 0
            for page in reader.pages[:max_pdf_pages]:
                txt = page.extract_text() or ""
                if txt:
                    chunks.append(txt)
                    collected += len(txt)
                if collected >= read_window_bytes:
                    break
            return "\n".join(chunks)[:read_window_bytes]
        except Exception:
            # Corrupt or encrypted PDF: fall back safely to empty text rather than crashing batch.
            return ""
    return data[:read_window_bytes].decode("utf-8", errors="ignore")


def extract_text_from_file(
    file_path: str | Path,
    read_window_bytes: int = 4096,
    *,
    extension: str | None = None,
    max_pdf_bytes: int = 2 * 1024 * 1024,
) -> str:
    """Read a file from disk using the exact same extraction rules as bytes input."""
    path = Path(file_path)
    ext = (extension if extension is not None else path.suffix).lower()
    try:
        if ext == ".pdf":
            with path.open("rb") as fh:
                raw = fh.read(max_pdf_bytes)
        else:
            with path.open("rb") as fh:
                raw = fh.read(read_window_bytes)
    except OSError:
        return ""
    return extract_text_from_bytes(raw, ext, read_window_bytes=read_window_bytes)


def compute_metadata_row(
    *,
    extension: str,
    size_bytes: int | float,
    created_ts: float,
    last_access_ts: float,
    history_access_count: int | float,
    ref_ts: float,
    corpus_cfg: CorpusConfig,
) -> list[float]:
    """Compute the 5-element deterministic metadata vector for a single record."""
    age_days = max(0.0, (float(ref_ts) - float(created_ts)) / SECONDS_PER_DAY)
    since_last_days = max(0.0, (float(ref_ts) - float(last_access_ts)) / SECONDS_PER_DAY)
    size_kb = max(0.0, float(size_bytes) / 1024.0)
    ext_code = float(corpus_cfg.extension_codes.get(extension.lower(), corpus_cfg.unknown_extension_code))
    hist_cnt = float(max(0.0, float(history_access_count)))
    return [
        math.log1p(age_days),
        math.log1p(size_kb),
        ext_code,
        hist_cnt,
        since_last_days,
    ]


def build_metadata_matrix(
    df: pd.DataFrame,
    ref_ts: float | pd.Series | np.ndarray,
    corpus_cfg: CorpusConfig,
) -> np.ndarray:
    """Build float32 metadata matrix ``(N, 5)`` matching ``METADATA_FEATURE_NAMES``."""
    required = ("extension", "size_bytes", "created_ts", "last_access_ts", "history_access_count")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required metadata columns: {missing}")

    n = len(df)
    if np.ndim(ref_ts) == 0:
        refs = np.full(n, float(ref_ts), dtype=np.float64)
    else:
        refs = np.asarray(ref_ts, dtype=np.float64)
        if refs.shape != (n,):
            raise ValueError(f"ref_ts length mismatch: expected {n}, got {refs.shape}")

    created = df["created_ts"].to_numpy(dtype=np.float64)
    last_acc = df["last_access_ts"].to_numpy(dtype=np.float64)
    size_kb = np.maximum(0.0, df["size_bytes"].to_numpy(dtype=np.float64) / 1024.0)
    hist_cnt = np.maximum(0.0, df["history_access_count"].to_numpy(dtype=np.float64))
    ext_codes = np.array(
        [corpus_cfg.extension_codes.get(str(e).lower(), corpus_cfg.unknown_extension_code) for e in df["extension"]],
        dtype=np.float32,
    )

    age_days = np.maximum(0.0, (refs - created) / SECONDS_PER_DAY)
    since_last_days = np.maximum(0.0, (refs - last_acc) / SECONDS_PER_DAY)

    out = np.column_stack(
        [
            np.log1p(age_days),
            np.log1p(size_kb),
            ext_codes,
            hist_cnt,
            since_last_days,
        ]
    ).astype(np.float32)
    return out


def resolve_source_ref_ts(
    df: pd.DataFrame,
    ref_ts_by_source: dict[str, float],
    fallback_ref_ts: float | None = None,
) -> np.ndarray:
    """Map each row's ``source_dataset`` to its observation reference timestamp."""
    if fallback_ref_ts is None:
        fallback_ref_ts = max(ref_ts_by_source.values()) if ref_ts_by_source else 0.0
    return np.array(
        [float(ref_ts_by_source.get(str(src), fallback_ref_ts)) for src in df["source_dataset"]],
        dtype=np.float64,
    )


def validate_feature_columns(feature_names: list[str] | tuple[str, ...]) -> None:
    """Raise ``ValueError`` if any forbidden or label-leaking column appears."""
    bad: list[str] = []
    for name in feature_names:
        low = name.lower()
        if name in FORBIDDEN_COLUMNS or low in FORBIDDEN_COLUMNS:
            bad.append(name)
            continue
        if any(sub in low for sub in LABEL_SUBSTRINGS):
            bad.append(name)
    if bad:
        raise ValueError(f"Leakage guard triggered! Forbidden feature names: {bad}")


def export_tfidf_vectorizer(vectorizer: Any, out_path: str | Path) -> dict[str, Any]:
    """Export a fitted sklearn ``TfidfVectorizer`` to pure JSON (no pickle)."""
    vocab = {str(term): int(idx) for term, idx in vectorizer.vocabulary_.items()}
    idf = [float(x) for x in vectorizer.idf_.tolist()]
    payload = {
        "vocabulary": vocab,
        "idf": idf,
        "ngram_range": [int(vectorizer.ngram_range[0]), int(vectorizer.ngram_range[1])],
        "sublinear_tf": bool(vectorizer.sublinear_tf),
        "lowercase": bool(vectorizer.lowercase),
        "norm": vectorizer.norm,
        "n_features": len(vocab),
    }
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)
    return payload


def transform_tfidf_from_json(texts: list[str], tfidf_spec: dict[str, Any]) -> sp.csr_matrix:
    """Pure-Python/SciPy TF-IDF transform matching exported sklearn ``TfidfVectorizer``."""
    vocab: dict[str, int] = tfidf_spec["vocabulary"]
    idf = np.asarray(tfidf_spec["idf"], dtype=np.float32)
    min_n, max_n = int(tfidf_spec["ngram_range"][0]), int(tfidf_spec["ngram_range"][1])
    sublinear = bool(tfidf_spec.get("sublinear_tf", False))
    lowercase = bool(tfidf_spec.get("lowercase", True))
    norm = tfidf_spec.get("norm", "l2")
    n_features = int(tfidf_spec.get("n_features", len(vocab)))

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for row_idx, raw_text in enumerate(texts):
        text = raw_text.lower() if lowercase else raw_text
        tokens = _TOKEN_RE.findall(text)
        counts: Counter[int] = Counter()
        n_tok = len(tokens)
        for n in range(min_n, max_n + 1):
            if n == 1:
                for tok in tokens:
                    idx = vocab.get(tok)
                    if idx is not None:
                        counts[idx] += 1
            else:
                for i in range(n_tok - n + 1):
                    gram = " ".join(tokens[i : i + n])
                    idx = vocab.get(gram)
                    if idx is not None:
                        counts[idx] += 1
        if not counts:
            continue
        col_arr = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
        tf_arr = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
        if sublinear:
            tf_arr = 1.0 + np.log(tf_arr)
        weighted = tf_arr * idf[col_arr]
        if norm == "l2":
            l2 = float(np.linalg.norm(weighted))
            if l2 > 0.0:
                weighted /= l2
        elif norm == "l1":
            l1 = float(np.abs(weighted).sum())
            if l1 > 0.0:
                weighted /= l1
        rows.extend([row_idx] * len(col_arr))
        cols.extend(col_arr.tolist())
        vals.extend(weighted.tolist())

    mat = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(len(texts), n_features),
        dtype=np.float32,
    )
    mat.sort_indices()
    return mat


def combine_features(
    ablation: str,
    text_mat: sp.csr_matrix | np.ndarray | None,
    meta_mat: np.ndarray,
    *,
    scaler_spec: dict[str, Any] | None = None,
) -> sp.csr_matrix:
    """Combine text and/or metadata features for a given ablation mode.

    ``text_mat`` may be a sparse TF-IDF matrix, a dense ndarray (e.g. SVD
    components from :func:`apply_svd_from_json`), or ``None``.
    """
    meta = np.asarray(meta_mat, dtype=np.float32)
    if scaler_spec is not None:
        mean = np.asarray(scaler_spec["mean"], dtype=np.float32)
        scale = np.asarray(scaler_spec["scale"], dtype=np.float32)
        safe_scale = np.where(scale == 0.0, 1.0, scale)
        meta = (meta - mean) / safe_scale

    if ablation == "metadata_only":
        return sp.csr_matrix(meta, dtype=np.float32)

    text: sp.csr_matrix | None = None
    if text_mat is not None:
        if sp.issparse(text_mat):
            text = text_mat.astype(np.float32).tocsr()
        else:
            arr = np.asarray(text_mat, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] > 0 and arr.shape[0] == meta.shape[0]:
                text = sp.csr_matrix(arr)

    if ablation == "km_text_only":
        if text is None:
            return sp.csr_matrix(meta, dtype=np.float32)  # degenerate: no text features available
        return text.astype(np.float32).tocsr()
    if ablation == "km_plus_metadata":
        if text is None:
            return sp.csr_matrix(meta, dtype=np.float32)
        return sp.hstack([text, sp.csr_matrix(meta, dtype=np.float32)], format="csr")
    raise ValueError(f"Unknown ablation mode: {ablation}")


def export_svd_params(svd: Any, out_path: str | Path) -> dict[str, Any]:
    """Export a fitted sklearn ``TruncatedSVD`` (paired with L2 Normalizer) to pure JSON."""
    payload = {
        "n_components": int(svd.n_components),
        "n_features": int(svd.n_features_in_),
        "components": np.asarray(svd.components_, dtype=np.float64).tolist(),
        "explained_variance": [float(x) for x in svd.explained_variance_.tolist()],
        "norm": "l2",
    }
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)
    return payload


def apply_svd_from_json(tfidf_mat: sp.csr_matrix, svd_spec: dict[str, Any]) -> np.ndarray:
    """Apply exported ``TruncatedSVD`` + L2 ``Normalizer`` to a sparse TF-IDF matrix.

    ``TruncatedSVD`` does not center its input; ``transform(X) == X @ components_.T``.
    Returns a dense float32 array ``(N, n_components)`` matching sklearn parity.
    """
    n_components = int(svd_spec["n_components"])
    n_feat = int(svd_spec["n_features"])
    if n_components == 0 or tfidf_mat.shape[0] == 0:
        return np.zeros((tfidf_mat.shape[0], n_components), dtype=np.float32)
    components = np.asarray(svd_spec["components"], dtype=np.float64)
    if components.shape != (n_components, n_feat):
        raise ValueError(f"SVD components shape {components.shape} != ({n_components}, {n_feat})")
    if tfidf_mat.shape[1] != n_feat:
        raise ValueError(f"TF-IDF width {tfidf_mat.shape[1]} != SVD n_features {n_feat}")
    svd_feats = np.asarray(tfidf_mat.astype(np.float64) @ components.T, dtype=np.float64)
    if svd_spec.get("norm", "l2") == "l2":
        norms = np.linalg.norm(svd_feats, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        svd_feats = svd_feats / norms
    return svd_feats.astype(np.float32)


def apply_platt_calibration(
    proba: np.ndarray,
    cal_spec: dict[str, Any] | list[dict[str, float]],
) -> np.ndarray:
    """Apply per-class Platt sigmoid calibration in logit space (zero train/infer skew)."""
    arr = np.asarray(proba, dtype=np.float64)
    if arr.shape[0] == 0:
        return arr.astype(np.float32)
    if isinstance(cal_spec, dict):
        params = cal_spec["params"]
        method = str(cal_spec.get("method", "platt_logit_sigmoid_per_class"))
    else:
        params = cal_spec
        method = "platt_logit_sigmoid_per_class"

    if len(params) != arr.shape[1]:
        raise ValueError(f"Calibration params length ({len(params)}) != proba classes ({arr.shape[1]})")

    cal = np.empty_like(arr, dtype=np.float64)
    if method == "platt_logit_sigmoid_per_class":
        clipped = np.clip(arr, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))
        for i, p in enumerate(params):
            z = np.clip(float(p["coef"]) * logits[:, i] + float(p["intercept"]), -30.0, 30.0)
            cal[:, i] = 1.0 / (1.0 + np.exp(-z))
    elif method == "platt_sigmoid_per_class":
        for i, p in enumerate(params):
            z = np.clip(float(p["coef"]) * arr[:, i] + float(p["intercept"]), -30.0, 30.0)
            cal[:, i] = 1.0 / (1.0 + np.exp(-z))
    else:
        raise ValueError(f"Unsupported calibration method: {method}")

    row_sums = cal.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
    return (cal / row_sums).astype(np.float32)
