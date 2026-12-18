#!/usr/bin/env python3
"""Prepara y verifica el paquete de release en `release/` y fija `requirements-serve.txt` sin mlflow ni pytest.

Uso:
    python scripts/prepare_release.py
    python scripts/prepare_release.py --verify-only [--release-dir release]
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = ROOT / "mlflow" / "export"
DEFAULT_RELEASE_DIR = ROOT / "release"
GOLD_PANEL = ROOT / "data" / "gold" / "panel_canton_semana_20261205.csv"
SERVE_PACKAGES = ("fastapi", "uvicorn", "pydantic", "scikit-learn", "numpy", "pandas", "scipy", "joblib")
ARTIFACTS = ("model.joblib", "metadata.json", "schema.json", "input_example.json", "canton_features_futuro.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(export_dir: Path = EXPORT_DIR, release_dir: Path = DEFAULT_RELEASE_DIR, gold_panel: Path = GOLD_PANEL) -> dict:
    meta = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
    if not gold_panel.exists():
        raise FileNotFoundError(f"Falta {gold_panel}; recupere con `dvc pull data/gold.dvc`")
    gold_sha = sha256_file(gold_panel)
    expected_gold_sha = meta["datasets_sha256"]["gold_panel"]
    if gold_sha != expected_gold_sha:
        raise ValueError(f"SHA-256 de gold no coincide: {gold_sha} != {expected_gold_sha}")

    release_dir.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:
        src = export_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Falta artefacto exportado: {src}")
        shutil.copy2(src, release_dir / name)

    deps = {pkg: version(pkg) for pkg in SERVE_PACKAGES}
    (ROOT / "requirements-serve.txt").write_text(
        "".join(f"{pkg}=={ver}\n" for pkg, ver in deps.items()),
        encoding="utf-8",
    )

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip() or "uncommitted"

    manifest = {
        "registered_model": meta["registered_model"],
        "model_version": str(meta["model_version"]),
        "alias": meta["alias"],
        "run_id": meta["run_id"],
        "evaluation_run_id": meta["evaluation_run_id"],
        "model_family": meta.get("model_family", "blend"),
        "code_commit": commit,
        "datasets_sha256": meta["datasets_sha256"],
        "model_sha256": sha256_file(release_dir / "model.joblib"),
        "canton_features_sha256": sha256_file(release_dir / "canton_features_futuro.json"),
        "schema_sha256": sha256_file(release_dir / "schema.json"),
        "metadata_sha256": sha256_file(release_dir / "metadata.json"),
        "input_example_sha256": sha256_file(release_dir / "input_example.json"),
        "platt_a": float(meta["platt_a"]),
        "platt_b": float(meta["platt_b"]),
        "calib_frac": float(meta["calib_frac"]),
        "input_columns": meta["input_columns"],
        "n_features": int(meta["n_features"]),
        "cv_metrics": meta.get("cv_metrics", {}),
        "test_metrics": meta.get("test_metrics", {}),
        "advertencia_test": meta["advertencia_test"],
        "dependencies": deps,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (release_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_release(release_dir: Path = DEFAULT_RELEASE_DIR) -> dict:
    manifest_path = release_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Falta {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = {
        "model.joblib": "model_sha256",
        "canton_features_futuro.json": "canton_features_sha256",
        "schema.json": "schema_sha256",
        "metadata.json": "metadata_sha256",
        "input_example.json": "input_example_sha256",
    }
    for fname, key in checks.items():
        fpath = release_dir / fname
        if not fpath.exists():
            raise SystemExit(f"Falta artefacto de release: {fpath}")
        got = sha256_file(fpath)
        expected = manifest[key]
        if got != expected:
            raise SystemExit(f"Integridad inválida en {fname}: {got} != {expected}")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify-only", action="store_true", help="solo verifica hashes de release/ contra manifest.json")
    ap.add_argument("--export-dir", type=Path, default=EXPORT_DIR)
    ap.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    ap.add_argument("--gold-panel", type=Path, default=GOLD_PANEL)
    args = ap.parse_args()

    if args.verify_only:
        m = verify_release(args.release_dir)
        print(
            f"OK release v{m['model_version']} ({m['registered_model']}@{m['alias']}): "
            f"model_sha256={m['model_sha256'][:12]}... verificado"
        )
    else:
        m = prepare(export_dir=args.export_dir, release_dir=args.release_dir, gold_panel=args.gold_panel)
        verify_release(args.release_dir)
        print(
            f"Release preparado y verificado en {args.release_dir}: "
            f"{m['registered_model']} v{m['model_version']} (commit={m['code_commit'][:7]})"
        )


if __name__ == "__main__":
    main()
