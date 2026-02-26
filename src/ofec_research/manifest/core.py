from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import uuid
from typing import Any


@dataclass(frozen=True)
class ManifestConfig:
    enabled: bool = True
    output_dir: str = "artifacts/manifests"
    project_name: str = "ofec-research"
    include_git_commit: bool = True
    include_config_snapshot: bool = True


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    task: str
    timestamp: str
    project_name: str
    config_ref: str | None
    config_snapshot: dict[str, Any] | None
    runtime_meta: dict[str, Any]
    checkpoint_path: str | None
    artifact_inputs: list[str]
    artifact_outputs: list[str]
    dependency_runs: list[str]
    git_commit: str | None


def _normalize_paths(paths: list[str | Path] | None) -> list[str]:
    if paths is None:
        return []
    out: list[str] = []
    for p in paths:
        out.append(str(Path(p).resolve()))
    return out


def _try_get_git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    commit = out.stdout.strip()
    return commit if commit else None


def create_run_manifest(
    *,
    task: str,
    config_path: str | Path | None,
    config_snapshot: dict[str, Any] | None,
    runtime_meta: dict[str, Any] | None,
    artifact_inputs: list[str | Path] | None,
    artifact_outputs: list[str | Path] | None,
    dependency_runs: list[str] | None = None,
    checkpoint_path: str | Path | None = None,
    manifest_config: ManifestConfig | None = None,
    run_id: str | None = None,
    timestamp: str | None = None,
) -> RunManifest:
    if task.strip() == "":
        raise ValueError("task must not be empty")
    if config_path is None and config_snapshot is None:
        raise ValueError("either config_path or config_snapshot must be provided")

    cfg = manifest_config or ManifestConfig()
    run_id_val = run_id or uuid.uuid4().hex
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    config_ref = None if config_path is None else str(Path(config_path).resolve())
    snapshot = config_snapshot if cfg.include_config_snapshot else None
    git_commit = _try_get_git_commit() if cfg.include_git_commit else None

    return RunManifest(
        run_id=run_id_val,
        task=task,
        timestamp=ts,
        project_name=cfg.project_name,
        config_ref=config_ref,
        config_snapshot=snapshot,
        runtime_meta=dict(runtime_meta or {}),
        checkpoint_path=None if checkpoint_path is None else str(Path(checkpoint_path).resolve()),
        artifact_inputs=_normalize_paths(artifact_inputs),
        artifact_outputs=_normalize_paths(artifact_outputs),
        dependency_runs=list(dependency_runs or []),
        git_commit=git_commit,
    )


def write_run_manifest(manifest: RunManifest, *, output_dir: str | Path) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_task = manifest.task.replace(" ", "_").replace("/", "_")
    out_path = out_dir / f"manifest_{safe_task}_{manifest.run_id}.json"
    out_path.write_text(
        json.dumps(asdict(manifest), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


def load_run_manifest(path: str | Path) -> RunManifest:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"manifest not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    required = {
        "run_id",
        "task",
        "timestamp",
        "project_name",
        "config_ref",
        "config_snapshot",
        "runtime_meta",
        "checkpoint_path",
        "artifact_inputs",
        "artifact_outputs",
        "dependency_runs",
        "git_commit",
    }
    missing = sorted(required.difference(set(data.keys())))
    if missing:
        raise ValueError(f"{p} missing required field(s): {missing}")
    return RunManifest(
        run_id=str(data["run_id"]),
        task=str(data["task"]),
        timestamp=str(data["timestamp"]),
        project_name=str(data["project_name"]),
        config_ref=None if data["config_ref"] is None else str(data["config_ref"]),
        config_snapshot=None if data["config_snapshot"] is None else dict(data["config_snapshot"]),
        runtime_meta=dict(data["runtime_meta"]),
        checkpoint_path=None if data["checkpoint_path"] is None else str(data["checkpoint_path"]),
        artifact_inputs=[str(x) for x in data["artifact_inputs"]],
        artifact_outputs=[str(x) for x in data["artifact_outputs"]],
        dependency_runs=[str(x) for x in data["dependency_runs"]],
        git_commit=None if data["git_commit"] is None else str(data["git_commit"]),
    )


def link_report_to_runs(
    report_manifest: RunManifest,
    upstream_manifests: list[RunManifest],
) -> RunManifest:
    input_set = {str(Path(p).resolve()) for p in report_manifest.artifact_inputs}
    matched: list[str] = []
    for m in upstream_manifests:
        out_set = {str(Path(p).resolve()) for p in m.artifact_outputs}
        if len(input_set.intersection(out_set)) > 0:
            matched.append(m.run_id)
    merged = sorted(set(list(report_manifest.dependency_runs) + matched))
    return replace(report_manifest, dependency_runs=merged)


# TODO(research-simplification): manifest currently tracks artifact files and core
# run metadata only; full environment fingerprinting is deferred.
# TODO(standard-gap): standards-grade traceability may require stronger provenance
# chain (hashes/signatures) than this research baseline json manifest.
