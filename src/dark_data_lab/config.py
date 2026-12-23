"""Typed YAML configuration loader, validator, hasher, and provenance metadata."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ContainerConfig:
    vmid: int
    hostname: str
    ip: str
    memory_mb: int
    swap_mb: int
    cores: int
    disk_gb: int
    exporter_port: int | None = None
    prometheus_port: int | None = None


@dataclass(frozen=True)
class ProxmoxConfig:
    storage_pool: str
    bridge: str
    gateway: str
    nameserver: str
    template: str
    snapshot_name: str
    forbidden_vmids: tuple[int, ...]
    containers: dict[str, ContainerConfig]


@dataclass(frozen=True)
class PathsConfig:
    datastore_dir: Path
    cold_archive_dir: Path
    raw_cache_dir: Path
    scratch_dir: Path
    results_dir: Path
    tables_dir: Path
    figures_dir: Path
    models_dir: Path
    artifact_meta_path: Path


@dataclass(frozen=True)
class KaggleTrainLimits:
    max_enron_records: int
    max_zanbil_lines: int
    max_zanbil_segments: int
    zanbil_max_sample_lines: int
    max_arxiv_papers: int
    max_train_arxiv_pdfs: int
    max_test_arxiv_pdfs_full: int
    pdf_fetch_workers: int
    pdf_timeout_sec: int
    codecarbon_country_iso: str


@dataclass(frozen=True)
class KaggleConfig:
    username: str
    kernel_slug: str
    kernel_dir: Path
    src_dataset_slug: str
    arxiv_gcs_base: str
    train_limits: KaggleTrainLimits
    datasets: dict[str, str]


@dataclass(frozen=True)
class CorpusConfig:
    target_corpus_gb: float
    quick_corpus_gb: float
    min_free_headroom_gb: float
    t_split_quantile: float
    t_split_iso: str
    zanbil_history_fraction: float
    source_weights: dict[str, float]
    extension_codes: dict[str, int]
    unknown_extension_code: int


@dataclass(frozen=True)
class MLConfig:
    seeds: tuple[int, ...]
    n_chronological_folds: int
    read_window_bytes: int
    tfidf_max_features: int
    tfidf_ngram_range: tuple[int, int]
    tfidf_min_df: int
    per_class_cap: int
    batch_size: int
    tfidf_sublinear_tf: bool
    svd_n_components: int
    calibration_fraction: float
    min_calibration_rows: int
    thresholds: tuple[float, ...]
    chosen_theta_high: float
    chosen_theta_mid: float
    white_fdr_cap: float
    salvageable_fdr_cap: float
    white_cold_fpr_cap: float
    ttl_delete_years: float
    ttl_cold_years: float
    wilcoxon_alpha: float


@dataclass(frozen=True)
class EnergyConfig:
    rapl_path: Path
    rapl_max_range_path: Path
    cpu_tdp_watts_per_core: float
    sample_interval_sec: float


@dataclass(frozen=True)
class TierPowerConfig:
    w_per_tb: float
    idle_w_per_tb: float
    replication: int


@dataclass(frozen=True)
class PowerModelConfig:
    pue: float
    carbon_intensity_kg_per_kwh: float
    backup_overhead_fraction: float
    embodied_co2_kg_per_tb_yr: float
    deprov_tau_days: float
    tiers: dict[str, TierPowerConfig]
    enterprise_scales_tb: tuple[float, ...]
    grid_sensitivity_kg_per_kwh: dict[str, float]
    pue_sensitivity: tuple[float, ...]


@dataclass(frozen=True)
class OrgProfile:
    name: str
    industry: str
    retention_norm: str
    dark_ratio: float
    grey_ratio: float
    white_ratio: float
    mandatory_hold_fraction: float
    dominant_types: tuple[str, ...]


@dataclass(frozen=True)
class ExperimentConfig:
    config_path: Path
    config_hash: str
    project_name: str
    project_version: str
    course: str
    proxmox: ProxmoxConfig
    paths: PathsConfig
    kaggle: KaggleConfig
    corpus: CorpusConfig
    experiment: MLConfig
    energy: EnergyConfig
    power_model: PowerModelConfig
    organizations: dict[str, OrgProfile]


def _require(mapping: dict[str, Any], key: str, ctx: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping:
        raise ValueError(f"Missing required config key: {ctx}.{key}")
    return mapping[key]


def _canonical_hash(raw: dict[str, Any]) -> str:
    payload = json.dumps(raw, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve_path(value: str, env_var: str | None = None, base: Path | None = None) -> Path:
    override = os.environ.get(env_var) if env_var else None
    p = Path(override if override else value).expanduser()
    if not p.is_absolute() and base is not None:
        p = base / p
    return p.resolve()


def _validate_positive(val: float, name: str) -> float:
    f = float(val)
    if f <= 0:
        raise ValueError(f"{name} must be > 0, got {val}")
    return f


def _validate_fraction(val: float, name: str, allow_zero: bool = True) -> float:
    f = float(val)
    lower_ok = f >= 0.0 if allow_zero else f > 0.0
    if not (lower_ok and f <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {val}")
    return f


def load_config(path: str | Path = "config/experiment.yaml") -> ExperimentConfig:
    """Load, validate, and hash experiment YAML configuration."""
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a YAML mapping: {cfg_path}")

    repo_root = cfg_path.parent.parent if cfg_path.parent.name == "config" else cfg_path.parent
    cfg_hash = _canonical_hash(raw)

    proj = _require(raw, "project", "root")
    px = _require(raw, "proxmox", "root")
    forbidden = tuple(int(v) for v in _require(px, "forbidden_vmids", "proxmox"))
    containers: dict[str, ContainerConfig] = {}
    for role, c in _require(px, "containers", "proxmox").items():
        vmid = int(_require(c, "vmid", f"proxmox.containers.{role}"))
        if vmid in forbidden:
            raise ValueError(f"Container '{role}' uses forbidden production VMID {vmid}")
        containers[role] = ContainerConfig(
            vmid=vmid,
            hostname=str(_require(c, "hostname", f"proxmox.containers.{role}")),
            ip=str(_require(c, "ip", f"proxmox.containers.{role}")),
            memory_mb=int(_require(c, "memory_mb", f"proxmox.containers.{role}")),
            swap_mb=int(_require(c, "swap_mb", f"proxmox.containers.{role}")),
            cores=int(_require(c, "cores", f"proxmox.containers.{role}")),
            disk_gb=int(_require(c, "disk_gb", f"proxmox.containers.{role}")),
            exporter_port=int(c["exporter_port"]) if "exporter_port" in c else None,
            prometheus_port=int(c["prometheus_port"]) if "prometheus_port" in c else None,
        )
    proxmox = ProxmoxConfig(
        storage_pool=str(_require(px, "storage_pool", "proxmox")),
        bridge=str(_require(px, "bridge", "proxmox")),
        gateway=str(_require(px, "gateway", "proxmox")),
        nameserver=str(_require(px, "nameserver", "proxmox")),
        template=str(_require(px, "template", "proxmox")),
        snapshot_name=str(_require(px, "snapshot_name", "proxmox")),
        forbidden_vmids=forbidden,
        containers=containers,
    )

    ps = _require(raw, "paths", "root")
    paths = PathsConfig(
        datastore_dir=_resolve_path(str(_require(ps, "datastore_dir", "paths")), "DARK_DATA_BASE", repo_root),
        cold_archive_dir=_resolve_path(str(_require(ps, "cold_archive_dir", "paths")), "DARK_DATA_COLD", repo_root),
        raw_cache_dir=_resolve_path(str(_require(ps, "raw_cache_dir", "paths")), "DARK_DATA_RAW", repo_root),
        scratch_dir=_resolve_path(str(_require(ps, "scratch_dir", "paths")), "DARK_DATA_SCRATCH", repo_root),
        results_dir=_resolve_path(str(_require(ps, "results_dir", "paths")), "DARK_DATA_RESULTS", repo_root),
        tables_dir=_resolve_path(str(_require(ps, "tables_dir", "paths")), None, repo_root),
        figures_dir=_resolve_path(str(_require(ps, "figures_dir", "paths")), None, repo_root),
        models_dir=_resolve_path(str(_require(ps, "models_dir", "paths")), "DARK_DATA_MODELS", repo_root),
        artifact_meta_path=_resolve_path(str(_require(ps, "artifact_meta_path", "paths")), None, repo_root),
    )

    kg = _require(raw, "kaggle", "root")
    tl = _require(kg, "train_limits", "kaggle")
    train_limits = KaggleTrainLimits(
        max_enron_records=int(_require(tl, "max_enron_records", "kaggle.train_limits")),
        max_zanbil_lines=int(_require(tl, "max_zanbil_lines", "kaggle.train_limits")),
        max_zanbil_segments=int(_require(tl, "max_zanbil_segments", "kaggle.train_limits")),
        zanbil_max_sample_lines=int(_require(tl, "zanbil_max_sample_lines", "kaggle.train_limits")),
        max_arxiv_papers=int(_require(tl, "max_arxiv_papers", "kaggle.train_limits")),
        max_train_arxiv_pdfs=int(_require(tl, "max_train_arxiv_pdfs", "kaggle.train_limits")),
        max_test_arxiv_pdfs_full=int(_require(tl, "max_test_arxiv_pdfs_full", "kaggle.train_limits")),
        pdf_fetch_workers=int(_require(tl, "pdf_fetch_workers", "kaggle.train_limits")),
        pdf_timeout_sec=int(_require(tl, "pdf_timeout_sec", "kaggle.train_limits")),
        codecarbon_country_iso=str(_require(tl, "codecarbon_country_iso", "kaggle.train_limits")),
    )
    kaggle = KaggleConfig(
        username=str(_require(kg, "username", "kaggle")),
        kernel_slug=str(_require(kg, "kernel_slug", "kaggle")),
        kernel_dir=_resolve_path(str(_require(kg, "kernel_dir", "kaggle")), None, repo_root),
        src_dataset_slug=str(_require(kg, "src_dataset_slug", "kaggle")),
        arxiv_gcs_base=str(_require(kg, "arxiv_gcs_base", "kaggle")).rstrip("/"),
        train_limits=train_limits,
        datasets={str(k): str(v) for k, v in _require(kg, "datasets", "kaggle").items()},
    )

    cp = _require(raw, "corpus", "root")
    source_weights = {str(k): float(v) for k, v in _require(cp, "source_weights", "corpus").items()}
    if abs(sum(source_weights.values()) - 1.0) > 1e-6:
        raise ValueError(f"corpus.source_weights must sum to 1.0, got {sum(source_weights.values())}")
    corpus = CorpusConfig(
        target_corpus_gb=_validate_positive(_require(cp, "target_corpus_gb", "corpus"), "corpus.target_corpus_gb"),
        quick_corpus_gb=_validate_positive(_require(cp, "quick_corpus_gb", "corpus"), "corpus.quick_corpus_gb"),
        min_free_headroom_gb=float(_require(cp, "min_free_headroom_gb", "corpus")),
        t_split_quantile=_validate_fraction(_require(cp, "t_split_quantile", "corpus"), "corpus.t_split_quantile", allow_zero=False),
        t_split_iso=str(_require(cp, "t_split_iso", "corpus")),
        zanbil_history_fraction=_validate_fraction(
            _require(cp, "zanbil_history_fraction", "corpus"), "corpus.zanbil_history_fraction", allow_zero=False
        ),
        source_weights=source_weights,
        extension_codes={str(k): int(v) for k, v in _require(cp, "extension_codes", "corpus").items()},
        unknown_extension_code=int(_require(cp, "unknown_extension_code", "corpus")),
    )

    ex = _require(raw, "experiment", "root")
    thresholds = tuple(float(t) for t in _require(ex, "thresholds", "experiment"))
    if list(thresholds) != sorted(thresholds) or not all(0.0 < t < 1.0 for t in thresholds):
        raise ValueError(f"experiment.thresholds must be sorted in (0, 1), got {thresholds}")
    theta_high = float(_require(ex, "chosen_theta_high", "experiment"))
    theta_mid = float(_require(ex, "chosen_theta_mid", "experiment"))
    if not (0.0 < theta_mid < theta_high < 1.0):
        raise ValueError(f"Require 0 < theta_mid ({theta_mid}) < theta_high ({theta_high}) < 1")
    ngram = _require(ex, "tfidf_ngram_range", "experiment")
    if len(ngram) != 2 or int(ngram[0]) > int(ngram[1]) or int(ngram[0]) < 1:
        raise ValueError(f"Invalid tfidf_ngram_range: {ngram}")
    seeds = tuple(int(s) for s in _require(ex, "seeds", "experiment"))
    if len(seeds) < 1:
        raise ValueError("experiment.seeds must not be empty")
    ml = MLConfig(
        seeds=seeds,
        n_chronological_folds=int(_require(ex, "n_chronological_folds", "experiment")),
        read_window_bytes=int(_require(ex, "read_window_bytes", "experiment")),
        tfidf_max_features=int(_require(ex, "tfidf_max_features", "experiment")),
        tfidf_ngram_range=(int(ngram[0]), int(ngram[1])),
        tfidf_min_df=int(_require(ex, "tfidf_min_df", "experiment")),
        tfidf_sublinear_tf=bool(_require(ex, "tfidf_sublinear_tf", "experiment")),
        svd_n_components=int(_require(ex, "svd_n_components", "experiment")),
        calibration_fraction=_validate_fraction(
            _require(ex, "calibration_fraction", "experiment"), "experiment.calibration_fraction"
        ),
        min_calibration_rows=int(_require(ex, "min_calibration_rows", "experiment")),
        per_class_cap=int(_require(ex, "per_class_cap", "experiment")),
        batch_size=int(_require(ex, "batch_size", "experiment")),
        thresholds=thresholds,
        chosen_theta_high=theta_high,
        chosen_theta_mid=theta_mid,
        white_fdr_cap=_validate_fraction(_require(ex, "white_fdr_cap", "experiment"), "experiment.white_fdr_cap"),
        salvageable_fdr_cap=_validate_fraction(
            _require(ex, "salvageable_fdr_cap", "experiment"), "experiment.salvageable_fdr_cap"
        ),
        white_cold_fpr_cap=_validate_fraction(
            _require(ex, "white_cold_fpr_cap", "experiment"), "experiment.white_cold_fpr_cap"
        ),
        ttl_delete_years=_validate_positive(_require(ex, "ttl_delete_years", "experiment"), "experiment.ttl_delete_years"),
        ttl_cold_years=_validate_positive(_require(ex, "ttl_cold_years", "experiment"), "experiment.ttl_cold_years"),
        wilcoxon_alpha=_validate_fraction(_require(ex, "wilcoxon_alpha", "experiment"), "experiment.wilcoxon_alpha", allow_zero=False),
    )

    en = _require(raw, "energy", "root")
    energy = EnergyConfig(
        rapl_path=Path(str(_require(en, "rapl_path", "energy"))),
        rapl_max_range_path=Path(str(_require(en, "rapl_max_range_path", "energy"))),
        cpu_tdp_watts_per_core=_validate_positive(
            _require(en, "cpu_tdp_watts_per_core", "energy"), "energy.cpu_tdp_watts_per_core"
        ),
        sample_interval_sec=_validate_positive(
            _require(en, "sample_interval_sec", "energy"), "energy.sample_interval_sec"
        ),
    )

    pm_raw = _require(raw, "power_model", "root")
    tiers: dict[str, TierPowerConfig] = {}
    for tier_name, t in _require(pm_raw, "tiers", "power_model").items():
        w = float(_require(t, "w_per_tb", f"power_model.tiers.{tier_name}"))
        idle = float(_require(t, "idle_w_per_tb", f"power_model.tiers.{tier_name}"))
        rep = int(_require(t, "replication", f"power_model.tiers.{tier_name}"))
        if w < 0 or idle < 0 or rep < 1:
            raise ValueError(f"Invalid tier power config for '{tier_name}': {t}")
        tiers[str(tier_name)] = TierPowerConfig(w_per_tb=w, idle_w_per_tb=idle, replication=rep)
    for req_tier in ("white", "grey", "dark", "cold"):
        if req_tier not in tiers:
            raise ValueError(f"power_model.tiers missing required tier '{req_tier}'")
    power_model = PowerModelConfig(
        pue=_validate_positive(_require(pm_raw, "pue", "power_model"), "power_model.pue"),
        carbon_intensity_kg_per_kwh=float(
            _validate_positive(_require(pm_raw, "carbon_intensity_kg_per_kwh", "power_model"), "carbon_intensity_kg_per_kwh")
        ),
        backup_overhead_fraction=_validate_fraction(
            _require(pm_raw, "backup_overhead_fraction", "power_model"), "power_model.backup_overhead_fraction"
        ),
        embodied_co2_kg_per_tb_yr=float(_require(pm_raw, "embodied_co2_kg_per_tb_yr", "power_model")),
        deprov_tau_days=_validate_positive(_require(pm_raw, "deprov_tau_days", "power_model"), "power_model.deprov_tau_days"),
        tiers=tiers,
        enterprise_scales_tb=tuple(float(s) for s in _require(pm_raw, "enterprise_scales_tb", "power_model")),
        grid_sensitivity_kg_per_kwh={
            str(k): float(v) for k, v in _require(pm_raw, "grid_sensitivity_kg_per_kwh", "power_model").items()
        },
        pue_sensitivity=tuple(float(p) for p in _require(pm_raw, "pue_sensitivity", "power_model")),
    )
    if power_model.pue < 1.0:
        raise ValueError(f"power_model.pue must be >= 1.0, got {power_model.pue}")
    if power_model.embodied_co2_kg_per_tb_yr < 0.0:
        raise ValueError("power_model.embodied_co2_kg_per_tb_yr must be >= 0")

    orgs: dict[str, OrgProfile] = {}
    for org_name, o in _require(raw, "organizations", "root").items():
        dr = _validate_fraction(_require(o, "dark_ratio", f"organizations.{org_name}"), "dark_ratio")
        gr = _validate_fraction(_require(o, "grey_ratio", f"organizations.{org_name}"), "grey_ratio")
        wr = _validate_fraction(_require(o, "white_ratio", f"organizations.{org_name}"), "white_ratio")
        if abs((dr + gr + wr) - 1.0) > 1e-6:
            raise ValueError(f"Org '{org_name}' tier ratios must sum to 1.0, got {dr + gr + wr}")
        orgs[str(org_name)] = OrgProfile(
            name=str(org_name),
            industry=str(_require(o, "industry", f"organizations.{org_name}")),
            retention_norm=str(_require(o, "retention_norm", f"organizations.{org_name}")),
            dark_ratio=dr,
            grey_ratio=gr,
            white_ratio=wr,
            mandatory_hold_fraction=_validate_fraction(
                _require(o, "mandatory_hold_fraction", f"organizations.{org_name}"), "mandatory_hold_fraction"
            ),
            dominant_types=tuple(str(x) for x in _require(o, "dominant_types", f"organizations.{org_name}")),
        )

    return ExperimentConfig(
        config_path=cfg_path,
        config_hash=cfg_hash,
        project_name=str(_require(proj, "name", "project")),
        project_version=str(_require(proj, "version", "project")),
        course=str(_require(proj, "course", "project")),
        proxmox=proxmox,
        paths=paths,
        kaggle=kaggle,
        corpus=corpus,
        experiment=ml,
        energy=energy,
        power_model=power_model,
        organizations=orgs,
    )


def get_git_commit(cwd: Path | None = None) -> str:
    """Return HEAD git commit hash via env override, git CLI, or staged git_commit.txt."""
    env_commit = os.environ.get("DDL_GIT_COMMIT", "").strip()
    if env_commit and env_commit.lower() != "unknown":
        return env_commit
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = res.stdout.strip()
        if commit:
            return commit
    except (OSError, subprocess.SubprocessError):
        pass
    if cwd is not None:
        for candidate in (cwd / "git_commit.txt", cwd.parent / "git_commit.txt"):
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8").strip()
                if text and text.lower() != "unknown":
                    return text
    return "unknown"


def read_model_artifact_sha256(artifact_meta_path: Path | None) -> str | None:
    """Read frozen model artifact SHA-256 from models/artifact_meta.json if present."""
    if artifact_meta_path is None or not artifact_meta_path.is_file():
        return None
    try:
        with artifact_meta_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        val = data.get("model_artifact_sha256")
        return str(val) if val else None
    except (OSError, ValueError, TypeError):
        return None


def build_repro_metadata(
    cfg: ExperimentConfig,
    *,
    artifact_meta_path: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build mandatory reproducibility provenance block embedded in every output JSON."""
    meta_path = artifact_meta_path or cfg.paths.artifact_meta_path
    meta: dict[str, Any] = {
        "git_commit": get_git_commit(cfg.config_path.parent),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config_hash": cfg.config_hash,
        "model_artifact_sha256": read_model_artifact_sha256(meta_path),
        "seeds": list(cfg.experiment.seeds),
    }
    if extra:
        meta.update(extra)
    return meta
