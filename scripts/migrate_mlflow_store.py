#!/usr/bin/env python3
"""Migra experimentos, runs, modelos logueados, artefactos y Model Registry de MLflow sqlite local a un servidor HTTP.

Uso en el servidor MLflow:
    MLFLOW_TRACKING_URI=http://127.0.0.1:15000 PYTHONPATH=src python scripts/migrate_mlflow_store.py --replace-rm
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag
from mlflow.exceptions import MlflowException

DEFAULT_EXPERIMENTS = ("taller1-entrega-panel", "taller2-historico-2010-2023")
DEFAULT_RM = "afectacion-vial-canton-semana"


def _chunked(seq: list, size: int = 100):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def _rewrite_mlmodel_file(mlmodel_path: Path, new_exp_id: str, new_model_id: str, new_run_id: str, old_model_id: str) -> None:
    """Actualiza artifact_path, model_id, model_uuid y run_id dentro de MLmodel tras recrear el LoggedModel."""
    if not mlmodel_path.exists():
        return
    lines = []
    for line in mlmodel_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("artifact_path:"):
            lines.append(f"artifact_path: mlflow-artifacts:/{new_exp_id}/models/{new_model_id}/artifacts")
        elif line.startswith("model_id:"):
            lines.append(f"model_id: {new_model_id}")
        elif line.startswith("model_uuid:"):
            lines.append(f"model_uuid: {new_model_id}")
        elif line.startswith("run_id:"):
            lines.append(f"run_id: {new_run_id}")
        else:
            lines.append(line.replace(old_model_id, new_model_id))
    mlmodel_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def migrate(
    source_db: Path,
    source_artifacts: Path,
    target_uri: str,
    experiments: tuple[str, ...],
    registered_model: str,
    replace_rm: bool,
) -> None:
    con = sqlite3.connect(str(source_db))
    con.row_factory = sqlite3.Row
    client = MlflowClient(tracking_uri=target_uri, registry_uri=target_uri)

    old_to_new_run: dict[str, str] = {}
    old_to_new_model: dict[str, str] = {}

    for exp_name in experiments:
        deferred_model_uri_tags: list[tuple[str, str, str]] = []
        exp_row = con.execute(
            "SELECT experiment_id, name FROM experiments WHERE name = ? AND lifecycle_stage = 'active'",
            (exp_name,),
        ).fetchone()
        if not exp_row:
            raise RuntimeError(f"Experimento '{exp_name}' no existe en {source_db}")
        old_exp_id = str(exp_row["experiment_id"])

        existing = client.get_experiment_by_name(exp_name)
        if existing is not None:
            existing_runs = client.search_runs([existing.experiment_id], max_results=1)
            if existing_runs:
                raise RuntimeError(
                    f"El experimento '{exp_name}' ya tiene runs en {target_uri} (id={existing.experiment_id}); "
                    "aborta para evitar duplicados."
                )
            new_exp_id = existing.experiment_id
        else:
            exp_tags = {
                r["key"]: r["value"]
                for r in con.execute("SELECT key, value FROM experiment_tags WHERE experiment_id = ?", (old_exp_id,))
            }
            new_exp_id = client.create_experiment(exp_name, tags=exp_tags or None)

        print(f"[migrate] Experimento '{exp_name}': local id={old_exp_id} -> remoto id={new_exp_id}")

        run_rows = con.execute(
            """
            SELECT run_uuid, name, start_time, end_time, status
            FROM runs
            WHERE experiment_id = ? AND lifecycle_stage = 'active'
            ORDER BY start_time ASC, run_uuid ASC
            """,
            (old_exp_id,),
        ).fetchall()

        for rr in run_rows:
            old_run_id = rr["run_uuid"]
            raw_tags = {
                r["key"]: r["value"]
                for r in con.execute("SELECT key, value FROM tags WHERE run_uuid = ?", (old_run_id,))
            }
            run_name = raw_tags.get("mlflow.runName") or rr["name"]

            # Reasignar referencias a runs ya creados (p. ej. parentRunId, optuna_parent_run_id)
            create_tags: dict[str, str] = {}
            extra_tags: list[RunTag] = []
            for k, v in raw_tags.items():
                if k == "model_uri":
                    deferred_model_uri_tags.append((old_run_id, k, v))
                    continue
                mapped_v = old_to_new_run.get(v, v)
                if k.startswith("mlflow."):
                    create_tags[k] = mapped_v
                else:
                    extra_tags.append(RunTag(k, mapped_v))

            created = client.create_run(
                experiment_id=new_exp_id,
                start_time=rr["start_time"],
                tags=create_tags,
                run_name=run_name,
            )
            new_run_id = created.info.run_id
            old_to_new_run[old_run_id] = new_run_id

            params = [
                Param(r["key"], r["value"])
                for r in con.execute("SELECT key, value FROM params WHERE run_uuid = ?", (old_run_id,))
            ]
            metrics = [
                Metric(r["key"], float(r["value"]), int(r["timestamp"]), int(r["step"]))
                for r in con.execute("SELECT key, value, timestamp, step FROM metrics WHERE run_uuid = ?", (old_run_id,))
            ]
            for batch in _chunked(params, 100):
                client.log_batch(new_run_id, params=batch)
            for batch in _chunked(metrics, 500):
                client.log_batch(new_run_id, metrics=batch)
            for batch in _chunked(extra_tags, 100):
                client.log_batch(new_run_id, tags=batch)

            local_art_dir = source_artifacts / old_exp_id / old_run_id / "artifacts"
            if local_art_dir.exists() and any(local_art_dir.iterdir()):
                client.log_artifacts(new_run_id, str(local_art_dir))

        # Segunda pasada sobre tags que referencian runs hermanos/posteriores (p. ej. selected_run_id)
        for rr in run_rows:
            old_run_id = rr["run_uuid"]
            new_run_id = old_to_new_run[old_run_id]
            for r in con.execute("SELECT key, value FROM tags WHERE run_uuid = ?", (old_run_id,)):
                if r["value"] in old_to_new_run and r["key"] != "mlflow.parentRunId":
                    client.set_tag(new_run_id, r["key"], old_to_new_run[r["value"]])

        # Migrar LoggedModels del experimento y sus artefactos
        lm_rows = con.execute(
            """
            SELECT model_id, name, model_type, source_run_id
            FROM logged_models
            WHERE experiment_id = ? AND lifecycle_stage = 'active'
            ORDER BY creation_timestamp_ms ASC, model_id ASC
            """,
            (old_exp_id,),
        ).fetchall()

        for lm in lm_rows:
            old_mid = lm["model_id"]
            new_source_run = old_to_new_run.get(lm["source_run_id"], lm["source_run_id"])
            lm_tags = {
                r["tag_key"]: old_to_new_run.get(r["tag_value"], r["tag_value"])
                for r in con.execute(
                    "SELECT tag_key, tag_value FROM logged_model_tags WHERE model_id = ?", (old_mid,)
                )
            }
            lm_params = {
                r["param_key"]: r["param_value"]
                for r in con.execute(
                    "SELECT param_key, param_value FROM logged_model_params WHERE model_id = ?", (old_mid,)
                )
            }
            created_lm = client.create_logged_model(
                experiment_id=new_exp_id,
                name=lm["name"],
                source_run_id=new_source_run,
                tags=lm_tags or None,
                params=lm_params or None,
                model_type=lm["model_type"] or None,
            )
            new_mid = created_lm.model_id
            old_to_new_model[old_mid] = new_mid

            local_lm_dir = source_artifacts / old_exp_id / "models" / old_mid / "artifacts"
            if local_lm_dir.exists() and any(local_lm_dir.iterdir()):
                with tempfile.TemporaryDirectory() as tmp:
                    staged = Path(tmp) / "model"
                    shutil.copytree(local_lm_dir, staged)
                    _rewrite_mlmodel_file(staged / "MLmodel", new_exp_id, new_mid, new_source_run, old_mid)
                    client.log_model_artifacts(new_mid, str(staged))
            client.finalize_logged_model(new_mid, "READY")

        # Actualizar model_uri en los runs y cerrar con estado original
        for old_run_id, k, v in deferred_model_uri_tags:
            if old_run_id in old_to_new_run:
                old_mid = v.removeprefix("models:/")
                new_val = f"models:/{old_to_new_model[old_mid]}" if old_mid in old_to_new_model else v
                client.set_tag(old_to_new_run[old_run_id], k, new_val)

        for rr in run_rows:
            client.set_terminated(
                old_to_new_run[rr["run_uuid"]],
                status=rr["status"] or "FINISHED",
                end_time=rr["end_time"],
            )
        print(f"[migrate]   runs={len(run_rows)}, logged_models={len(lm_rows)} migrados.")

    # Model Registry: asegurar v1 y v2 exactas en registered_model
    try:
        client.get_registered_model(registered_model)
        if not replace_rm:
            raise RuntimeError(
                f"'{registered_model}' ya existe en {target_uri}; pasa --replace-rm para reemplazarlo."
            )
        print(f"[migrate] Eliminando registered model previo '{registered_model}' (respaldo tomado previamente)")
        client.delete_registered_model(registered_model)
    except MlflowException:
        pass

    client.create_registered_model(registered_model)

    mv_rows = con.execute(
        """
        SELECT version, source, run_id, description
        FROM model_versions
        WHERE name = ?
        ORDER BY CAST(version AS INTEGER) ASC
        """,
        (registered_model,),
    ).fetchall()

    for mv in mv_rows:
        old_ver = str(mv["version"])
        old_mid = mv["source"].removeprefix("models:/")
        new_mid = old_to_new_model[old_mid]
        new_run_id = old_to_new_run[mv["run_id"]]
        mv_tags = {
            r["key"]: old_to_new_run.get(r["value"], r["value"])
            for r in con.execute(
                "SELECT key, value FROM model_version_tags WHERE name = ? AND version = ?",
                (registered_model, mv["version"]),
            )
        }
        created_mv = client.create_model_version(
            name=registered_model,
            source=f"models:/{new_mid}",
            run_id=new_run_id,
            tags=mv_tags,
            description=mv["description"] or None,
            model_id=new_mid,
        )
        print(f"[migrate]   model_version local v{old_ver} -> remoto v{created_mv.version} (model_id={new_mid})")

    for ar in con.execute(
        "SELECT alias, version FROM registered_model_aliases WHERE name = ?", (registered_model,)
    ).fetchall():
        client.set_registered_model_alias(registered_model, ar["alias"], str(ar["version"]))
        print(f"[migrate]   alias @{ar['alias']} -> v{ar['version']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-db", type=Path, default=Path("mlflow/tracking/mlflow.db"))
    ap.add_argument("--source-artifacts", type=Path, default=Path("mlflow/tracking/artifacts"))
    ap.add_argument("--target-uri", default=os.environ.get("MLFLOW_TRACKING_URI", ""))
    ap.add_argument("--experiments", nargs="+", default=list(DEFAULT_EXPERIMENTS))
    ap.add_argument("--registered-model", default=DEFAULT_RM)
    ap.add_argument("--replace-rm", action="store_true")
    a = ap.parse_args()
    if not a.target_uri:
        ap.error("--target-uri o MLFLOW_TRACKING_URI es obligatorio")
    migrate(
        source_db=a.source_db,
        source_artifacts=a.source_artifacts,
        target_uri=a.target_uri,
        experiments=tuple(a.experiments),
        registered_model=a.registered_model,
        replace_rm=a.replace_rm,
    )


if __name__ == "__main__":
    main()
