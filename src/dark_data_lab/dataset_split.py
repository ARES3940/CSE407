"""Deterministic temporal split (T_split) & ground-truth labeling rules.

Unifies schema and leakage-free partitioning for:
  1. Enron Email Dataset (wcukierski/enron-email-dataset)
  2. Zanbil Nginx Access Logs (eliasdabbas/web-server-access-logs)
  3. arXiv Multi-Version Papers (Cornell-University/arxiv + GCS PDF mirror)

Multi-era design note:
    Enron spans ~1999-2002, Zanbil spans Jan 2019, and arXiv spans ~2007-2026.
    A single global calendar cutoff would send 100% of Enron and Zanbil to
    training and 0% to test. Instead, ``split_temporal_manifest()`` applies
    per-source quantile cutoffs ``T_split[source]`` so EVERY source satisfies
    ``max(train_ts[s]) <= min(test_ts[s])`` while keeping all three sources,
    overlapping extensions, and organic duplicates in both splits.
"""
from __future__ import annotations

import email
import email.utils
import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

MANIFEST_COLUMNS: tuple[str, ...] = (
    "file_id",
    "rel_path",
    "source_dataset",
    "extension",
    "size_bytes",
    "created_ts",
    "last_access_ts",
    "history_access_count",
    "future_access_count",
    "sha256",
    "is_duplicate",
    "is_superseded",
    "ground_truth_label",
    "dark_subtype",
)

CLASSES: tuple[str, ...] = ("white", "grey", "dark")
LABEL_MAP: dict[str, int] = {"white": 0, "grey": 1, "dark": 2}
TARGET_NAMES: tuple[str, ...] = ("White", "Grey", "Dark")

# Valid Enron timestamp range to exclude corrupted client clock values (e.g., 1979/2044).
ENRON_MIN_TS = 883612800.0   # 1998-01-01T00:00:00Z
ENRON_MAX_TS = 1041379200.0  # 2003-01-01T00:00:00Z

_ARXIV_MODERN_ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")
_SUBJECT_NORM_RE = re.compile(r"^(re|fwd|fw)\s*:\s*", flags=re.IGNORECASE)
_NGINX_LOG_RE = re.compile(
    r'^(?P<ip>\S+)\s+\S+\s+\S+\s+\[(?P<ts>[^\]]+)\]\s+"(?P<method>[A-Z]+)\s+(?P<path>\S+)\s+[^"]+"\s+'
    r"(?P<status>\d{3})\s+(?P<bytes>\S+)"
)


@dataclass(frozen=True)
class TemporalSplitResult:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    t_split_per_source: dict[str, float]
    ref_ts_per_source: dict[str, float]
    cross_split_organic_duplicates: int


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_subject(subject: str) -> str:
    s = (subject or "").strip()
    while True:
        new_s = _SUBJECT_NORM_RE.sub("", s).strip()
        if new_s == s:
            break
        s = new_s
    return re.sub(r"\s+", " ", s.lower())


def parse_rfc2822_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        dt_obj = email.utils.parsedate_to_datetime(value)
        if dt_obj is None:
            return None
        return float(dt_obj.timestamp())
    except (TypeError, ValueError, OverflowError):
        return None


def classify_enron_folder(x_folder: str | None) -> tuple[str, str]:
    """Map Enron ``X-Folder`` header semantics to ``(ground_truth_label, dark_subtype)``."""
    folder = (x_folder or "").lower().replace("\\", "/")
    parts = [p.strip() for p in folder.split("/") if p.strip()]
    joined = "/".join(parts)

    if any(k in joined for k in ("deleted", "trash", "junk", "spam")):
        return "dark", "rot_deleted"
    if any(k in joined for k in ("all_documents", "notes_inbox", "discussion_threads", "archive", "contacts", "calendar")):
        return "grey", "none"
    if any(k in joined for k in ("inbox", "sent", "_sent_mail", "sent_items")):
        return "white", "none"
    return "grey", "none"


def enron_extension_for_id(file_id: str) -> str:
    """Deterministic label-independent extension assignment (`.eml` or `.txt`)."""
    h = int(hashlib.blake2b(file_id.encode("utf-8"), digest_size=2).hexdigest(), 16)
    return ".eml" if (h % 5) != 0 else ".txt"


def enron_extension_for_body(body_key: str) -> str:
    """Deterministic body-hash extension assignment preserving cross-mailbox duplicates.

    Assigns ``.txt`` (50%) and ``.eml`` (50%) independently of ground-truth label
    so identical corporate messages forwarded across mailboxes retain matching
    format and remain authentic byte-for-byte duplicates on disk.
    """
    h = int(hashlib.blake2b(body_key.encode("utf-8"), digest_size=2).hexdigest(), 16)
    return ".txt" if (h % 2) == 0 else ".eml"


def recompute_is_duplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute ``is_duplicate`` strictly from exact SHA-256 values present in ``df``."""
    out = df.copy()
    ordered = out.sort_values(["created_ts", "file_id"], kind="mergesort")
    dup_flags = ordered.duplicated(subset=["sha256"], keep="first")
    out["is_duplicate"] = dup_flags.reindex(out.index).astype(bool)
    return out


def duplicate_bytes_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact redundant SHA-256 bytes and cross-class duplicate overlap."""
    total_bytes = int(df["size_bytes"].sum())
    dup_groups = 0
    redundant_files = 0
    redundant_bytes = 0
    cross_cls_groups = 0
    cross_cls_redundant_bytes = 0
    for _digest, g in df.groupby("sha256", sort=False):
        if len(g) < 2:
            continue
        dup_groups += 1
        extra_n = len(g) - 1
        extra_b = int(g["size_bytes"].sum() - g["size_bytes"].iloc[0])
        redundant_files += extra_n
        redundant_bytes += extra_b
        if g["ground_truth_label"].nunique() > 1:
            cross_cls_groups += 1
            cross_cls_redundant_bytes += extra_b
    return {
        "duplicate_groups": dup_groups,
        "redundant_files": redundant_files,
        "redundant_bytes": redundant_bytes,
        "redundant_pct_of_corpus": round(100.0 * redundant_bytes / total_bytes, 4) if total_bytes else 0.0,
        "cross_class_groups": cross_cls_groups,
        "cross_class_redundant_bytes": cross_cls_redundant_bytes,
        "cross_class_redundant_pct_of_corpus": round(100.0 * cross_cls_redundant_bytes / total_bytes, 4) if total_bytes else 0.0,
    }


def zanbil_extension_for_key(resource_key: str) -> str:
    """Deterministic label-independent extension assignment (`.log`, `.csv`, `.json`)."""
    h = int(hashlib.blake2b(resource_key.encode("utf-8"), digest_size=2).hexdigest(), 16)
    r = h % 10
    if r < 6:
        return ".log"
    if r < 8:
        return ".csv"
    return ".json"


def label_zanbil_segment(history_hits: int, future_hits: int) -> tuple[str, str]:
    """Assign leakage-free Zanbil label strictly from future outcome window."""
    if future_hits >= 3:
        return "white", "none"
    if future_hits >= 1:
        return "grey", "none"
    if history_hits >= 3:
        return "dark", "cold_salvageable"
    return "dark", "rot_obsolete"


def label_arxiv_version(
    *,
    version_idx_1based: int,
    total_versions: int,
    created_ts: float,
    ref_ts: float,
) -> tuple[str, str, bool]:
    """Label arXiv paper revision strictly by supersession & revision activity.

    Superseded revisions (v1, v2 when newer exist) are ``dark`` across ALL
    years so timestamp overlap holds across white/grey/dark classes.
    """
    is_superseded = version_idx_1based < total_versions
    if is_superseded:
        return "dark", "rot_superseded", True
    age_years = max(0.0, (ref_ts - created_ts) / (365.25 * 86400.0))
    if total_versions >= 3 or age_years <= 2.0:
        return "white", "none", False
    return "grey", "none", False


def is_modern_arxiv_id(paper_id: str) -> bool:
    return bool(_ARXIV_MODERN_ID_RE.match(paper_id.strip()))


def build_arxiv_pdf_url(paper_id: str, version_str: str, gcs_base: str) -> str:
    """Build Google Cloud public arXiv mirror URL for a modern paper version."""
    pid = paper_id.strip()
    yymm = pid.split(".")[0]
    ver = version_str if version_str.startswith("v") else f"v{version_str}"
    return f"{gcs_base.rstrip('/')}/{yymm}/{pid}{ver}.pdf"


def parse_enron_message(raw_message: str) -> dict[str, Any] | None:
    """Parse RFC-822 Enron message string into timestamp, folder, subject, body."""
    try:
        msg = email.message_from_string(raw_message)
    except Exception:
        return None
    ts = parse_rfc2822_ts(msg.get("Date"))
    if ts is None or not (ENRON_MIN_TS <= ts <= ENRON_MAX_TS):
        return None
    x_folder = msg.get("X-Folder") or ""
    subject = msg.get("Subject") or ""
    payload = msg.get_payload()
    if isinstance(payload, list):
        body = "\n".join(str(p.get_payload() or "") for p in payload)
    else:
        body = str(payload or "")
    return {
        "created_ts": ts,
        "x_folder": x_folder,
        "subject": subject,
        "subject_norm": normalize_subject(subject),
        "body": body,
    }


def parse_nginx_line(line: str) -> tuple[float, str, int, int] | None:
    """Parse one Nginx access log line -> ``(ts_epoch, path, status, bytes_sent)``."""
    import datetime as _dt

    m = _NGINX_LOG_RE.match(line)
    if not m:
        return None
    ts_str = m.group("ts").strip()
    try:
        ts = float(_dt.datetime.strptime(ts_str, "%d/%b/%Y:%H:%M:%S %z").timestamp())
    except ValueError:
        ts_alt = parse_rfc2822_ts(ts_str.replace("/", " ").replace(":", " ", 1))
        if ts_alt is None:
            return None
        ts = ts_alt
    raw_path = m.group("path").split("?", 1)[0]
    try:
        status = int(m.group("status"))
        b_sent = int(m.group("bytes")) if m.group("bytes").isdigit() else 0
    except ValueError:
        return None
    return ts, raw_path, status, b_sent


def build_manifest_df(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Validate and construct canonical 14-column manifest DataFrame."""
    df = pd.DataFrame(records)
    for col in MANIFEST_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Manifest record missing required column '{col}'")
    df = df.loc[:, list(MANIFEST_COLUMNS)].copy()
    df["size_bytes"] = df["size_bytes"].astype("int64")
    df["created_ts"] = df["created_ts"].astype("float64")
    df["last_access_ts"] = df["last_access_ts"].astype("float64")
    df["history_access_count"] = df["history_access_count"].astype("int64")
    df["future_access_count"] = df["future_access_count"].astype("int64")
    df["is_duplicate"] = df["is_duplicate"].astype("bool")
    df["is_superseded"] = df["is_superseded"].astype("bool")
    invalid_labels = set(df["ground_truth_label"].unique()) - set(CLASSES)
    if invalid_labels:
        raise ValueError(f"Invalid ground_truth_label values: {invalid_labels}")
    return df


def split_temporal_manifest(
    df: pd.DataFrame,
    *,
    quantile: float = 0.70,
    single_era_cutoff_ts: float | None = None,
) -> TemporalSplitResult:
    """Split manifest strictly across time (`created_ts < T_split` train, `>= T_split` test).

    When ``single_era_cutoff_ts`` is provided, applies one global cutoff
    (useful for single-source tests). Otherwise applies per-source quantile
    cutoffs so every dataset retains all classes and extensions in both splits
    while satisfying ``max(train_ts[s]) <= min(test_ts[s])`` for each source ``s``.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    t_split_per_source: dict[str, float] = {}
    ref_ts_per_source: dict[str, float] = {}

    for src, group in df.groupby("source_dataset", sort=True):
        g = group.sort_values(["created_ts", "last_access_ts", "file_id"], kind="mergesort").reset_index(drop=True)
        if single_era_cutoff_ts is not None:
            cutoff = float(single_era_cutoff_ts)
        else:
            cutoff = float(g["created_ts"].quantile(quantile))
            # If ties push all rows onto one side, split strictly at exact boundary index.
            if (g["created_ts"] < cutoff).sum() == 0 or (g["created_ts"] >= cutoff).sum() == 0:
                idx = max(1, min(len(g) - 1, int(len(g) * quantile)))
                cutoff = float(g.loc[idx, "created_ts"])

        train_g = g[g["created_ts"] < cutoff].copy()
        test_g = g[g["created_ts"] >= cutoff].copy()
        t_split_per_source[str(src)] = cutoff
        ref_ts_per_source[str(src)] = float(g["last_access_ts"].max())
        train_parts.append(train_g)
        test_parts.append(test_g)

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else df.iloc[0:0].copy()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else df.iloc[0:0].copy()

    train_ids = set(train_df["file_id"])
    test_ids = set(test_df["file_id"])
    if train_ids & test_ids:
        raise AssertionError(f"Train/test file_id overlap detected: {len(train_ids & test_ids)}")

    train_shas = set(train_df["sha256"])
    test_shas = set(test_df["sha256"])
    cross_dup = len(train_shas & test_shas)

    return TemporalSplitResult(
        train_df=train_df,
        test_df=test_df,
        t_split_per_source=t_split_per_source,
        ref_ts_per_source=ref_ts_per_source,
        cross_split_organic_duplicates=cross_dup,
    )


def make_expanding_chronological_folds(
    df: pd.DataFrame,
    *,
    n_folds: int = 5,
    min_train_fraction: float = 0.25,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build ``n_folds`` expanding-window chronological CV splits.

    Each source is sorted strictly by ``(created_ts, last_access_ts, file_id)``
    so within every source and every fold ``max(train_ts[s]) <= min(val_ts[s])``
    and every fold contains all three datasets.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    folds_train: list[list[int]] = [[] for _ in range(n_folds)]
    folds_val: list[list[int]] = [[] for _ in range(n_folds)]

    for _src, group in df.groupby("source_dataset", sort=True):
        ordered = group.sort_values(["created_ts", "last_access_ts", "file_id"], kind="mergesort")
        idxs = ordered.index.to_numpy()
        n = len(idxs)
        start = max(1, int(n * min_train_fraction))
        remaining = n - start
        if remaining < n_folds:
            # Tiny synthetic fixtures: step evenly across available tail rows.
            start = max(1, n - n_folds)
            remaining = n - start
        edges = np.linspace(start, n, n_folds + 1, dtype=int)
        for k in range(n_folds):
            tr_end = int(edges[k])
            va_end = int(edges[k + 1])
            if tr_end == 0 or va_end <= tr_end:
                continue
            folds_train[k].extend(idxs[:tr_end].tolist())
            folds_val[k].extend(idxs[tr_end:va_end].tolist())

    result: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        if folds_train[k] and folds_val[k]:
            result.append((np.asarray(folds_train[k], dtype=np.int64), np.asarray(folds_val[k], dtype=np.int64)))
    if not result:
        raise ValueError("Unable to construct valid chronological folds from DataFrame")
    return result


def audit_manifest_overlap(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize class balance, extension overlap, timestamp overlap, and duplicates."""
    class_counts = {c: int((df["ground_truth_label"] == c).sum()) for c in CLASSES}
    ext_by_class: dict[str, list[str]] = {}
    ts_ranges: dict[str, dict[str, float]] = {}
    for c in CLASSES:
        sub = df[df["ground_truth_label"] == c]
        ext_by_class[c] = sorted(sub["extension"].unique().tolist())
        ts_ranges[c] = {
            "min_created_ts": float(sub["created_ts"].min()) if len(sub) else 0.0,
            "max_created_ts": float(sub["created_ts"].max()) if len(sub) else 0.0,
        }
    common_exts = set.intersection(*(set(v) for v in ext_by_class.values())) if all(ext_by_class.values()) else set()
    latest_min = max(ts_ranges[c]["min_created_ts"] for c in CLASSES)
    earliest_max = min(ts_ranges[c]["max_created_ts"] for c in CLASSES)
    dup_count = int(df["is_duplicate"].sum())
    sup_count = int(df["is_superseded"].sum())
    subtype_counts = {str(k): int(v) for k, v in Counter(df["dark_subtype"]).items()}
    dup_stats = duplicate_bytes_summary(df)
    return {
        "total_rows": int(len(df)),
        "total_bytes": int(df["size_bytes"].sum()),
        "class_counts": class_counts,
        "extensions_by_class": ext_by_class,
        "overlapping_extensions_all_classes": sorted(common_exts),
        "timestamp_ranges_by_class": ts_ranges,
        "has_global_timestamp_overlap": bool(latest_min <= earliest_max),
        "duplicate_rows": dup_count,
        "duplicate_bytes_summary": dup_stats,
        "superseded_rows": sup_count,
        "dark_subtypes": subtype_counts,
    }


_STRIPPED_ENRON_HEADERS = frozenset(
    {"x-folder", "x-origin", "x-filename", "x-from", "x-to", "x-cc", "x-bcc"}
)


def format_enron_bytes(raw_message: str, extension: str) -> bytes:
    """Deterministic serialization stripping label-leaking Enron mailbox headers.

    Preserves authentic content headers (Message-ID, Date, From, To, Cc, Subject)
    and full body while removing X-Folder/X-Origin/X-FileName so TF-IDF cannot
    shortcut on the mailbox folder name used for ground-truth labeling.
    """
    parsed = parse_enron_message(raw_message)
    if parsed is None:
        return b""
    if extension.lower() == ".eml":
        msg = email.message_from_string(raw_message)
        lines: list[str] = []
        for hdr, val in msg.items():
            if hdr.lower() in _STRIPPED_ENRON_HEADERS:
                continue
            lines.append(f"{hdr}: {val}")
        body = parsed["body"]
        return ("\n".join(lines) + "\n\n" + body).encode("utf-8", errors="ignore")
    text = f"Subject: {parsed['subject']}\n\n{parsed['body']}\n"
    return text.encode("utf-8", errors="ignore")


def format_zanbil_bytes(
    *,
    resource_path: str,
    extension: str,
    sample_lines: list[str],
    history_hits: int,
    first_ts: float,
    last_hist_ts: float,
) -> bytes:
    """Deterministic Zanbil segment serialization (history window only; zero future info)."""
    ext = extension.lower()
    if ext == ".csv":
        rows = ["resource_path,history_hits,first_ts,last_hist_ts,sample_line"]
        escaped_path = resource_path.replace('"', '""')
        for line in sample_lines:
            escaped_line = line.replace('"', '""')
            rows.append(f'"{escaped_path}",{history_hits},{first_ts:.3f},{last_hist_ts:.3f},"{escaped_line}"')
        return ("\n".join(rows) + "\n").encode("utf-8", errors="ignore")
    if ext == ".json":
        import json as _json

        payload = {
            "resource_path": resource_path,
            "history_hits": int(history_hits),
            "first_ts": float(first_ts),
            "last_hist_ts": float(last_hist_ts),
            "sample_lines": sample_lines,
        }
        return _json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    return ("\n".join(sample_lines) + "\n").encode("utf-8", errors="ignore")


def format_arxiv_metadata_bytes(paper: dict[str, Any], version_entry: dict[str, Any], extension: str) -> bytes:
    """Deterministic arXiv content serialization omitting version tags (`v1`/`v2`).

    Prevents TF-IDF from shortcutting on literal version strings when
    superseded revisions are labeled ``dark``.
    """
    _ = version_entry  # intentionally excluded to prevent version-string leakage
    title = str(paper.get("title", "")).strip()
    authors = str(paper.get("authors", "")).strip()
    abstract = str(paper.get("abstract", "")).strip()
    cats = str(paper.get("categories", "")).strip()
    pid = str(paper.get("id", "")).strip()
    ext = extension.lower()
    if ext == ".json":
        import json as _json

        payload = {
            "id": pid,
            "categories": cats,
            "title": title,
            "authors": authors,
            "abstract": abstract,
        }
        return _json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    tex = (
        f"% Categories: {cats}\n"
        f"\\title{{{title}}}\n"
        f"\\author{{{authors}}}\n"
        f"\\begin{{abstract}}\n{abstract}\n\\end{{abstract}}\n"
    )
    return tex.encode("utf-8", errors="ignore")

