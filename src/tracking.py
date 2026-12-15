# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Local experiment tracking wrapper around `trackio` (replaces remote `wandb`).

Provides zero-network local SQLite + media experiment tracking via `trackio`.
Supports disabling tracking via `config.use_trackio = False`, `TRACKIO_MODE=disabled`,
or legacy `WANDB_MODE=disabled` (for backward compatibility with existing shell drivers).
"""

from __future__ import annotations

import json
import os
from typing import Any

_ACTIVE_RUN: Any = None
_PREV_TRACKIO_DIR_ENV: tuple[bool, str | None] | None = None


def _sync_trackio_module_dirs(target_dir: str | os.PathLike[str] | None) -> None:
    """Synchronize cached ``TRACKIO_DIR`` / ``MEDIA_DIR`` / ``ARTIFACTS_DIR`` across loaded ``trackio`` modules."""
    from pathlib import Path
    import sys

    resolved_target = target_dir or os.environ.get("TRACKIO_DIR") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
        "trackio",
    )
    t_path = Path(str(resolved_target)).expanduser().resolve()
    m_path = t_path / "media"
    a_path = t_path / "artifacts"
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("trackio"):
            continue
        if hasattr(mod, "TRACKIO_DIR"):
            setattr(mod, "TRACKIO_DIR", t_path)
        if hasattr(mod, "MEDIA_DIR"):
            setattr(mod, "MEDIA_DIR", m_path)
        if hasattr(mod, "ARTIFACTS_DIR"):
            setattr(mod, "ARTIFACTS_DIR", a_path)


def is_tracking_enabled(config: Any = None) -> bool:
    """Return True if local trackio logging should be active for this process."""
    if config is not None and not getattr(config, "use_trackio", True):
        return False
    trackio_mode = os.environ.get("TRACKIO_MODE", "").strip().lower()
    if trackio_mode in ("disabled", "off", "false", "0", "none"):
        return False
    if trackio_mode in ("enabled", "on", "true", "1", "local"):
        return True
    wandb_mode = os.environ.get("WANDB_MODE", "").strip().lower()
    if wandb_mode == "disabled":
        return False
    return True


def checkpoint_run_tag(weights_path: str | None) -> str:
    """Build a collision-free run tag `<parent_dir>-<stem>` from a checkpoint path."""
    if not weights_path:
        return "unweighted"
    norm = os.path.normpath(str(weights_path))
    stem = os.path.basename(norm).removesuffix(".safetensors").removesuffix(".pkl")
    parent = os.path.basename(os.path.dirname(norm))
    if parent and parent not in (".", "..", "checkpoints"):
        return f"{parent}-{stem}"
    return stem


def _resolve_run_name(
    config: Any = None,
    explicit_name: str | None = None,
    default_name: str | None = None,
) -> str | None:
    if explicit_name:
        return explicit_name
    cfg_name = (
        getattr(config, "run_name", None)
        if config is not None and not isinstance(config, dict)
        else (config.get("run_name") if isinstance(config, dict) else None)
    )
    if cfg_name:
        return str(cfg_name)
    env_name = os.environ.get("TRACKIO_RUN_NAME") or os.environ.get("WANDB_NAME")
    if env_name:
        return env_name
    if default_name:
        return default_name
    if config is not None:
        ckpt_dir = (
            config.get("checkpoint_dir")
            if isinstance(config, dict)
            else getattr(config, "checkpoint_dir", None)
        )
        if ckpt_dir:
            norm = os.path.normpath(str(ckpt_dir))
            base = os.path.basename(norm)
            if base and base not in (".", "checkpoints"):
                return base
    return None


def _resolve_run_group(config: Any = None, explicit_group: str | None = None) -> str | None:
    if explicit_group:
        return explicit_group
    cfg_group = (
        config.get("run_group")
        if isinstance(config, dict)
        else (getattr(config, "run_group", None) if config is not None else None)
    )
    if cfg_group:
        return str(cfg_group)
    return os.environ.get("TRACKIO_RUN_GROUP") or os.environ.get("WANDB_RUN_GROUP") or None


def _sanitize_config_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Ensure config payload is JSON-serializable and free of '_'-prefixed keys reserved by trackio."""
    filtered = {str(k): v for k, v in d.items() if not str(k).startswith("_")}
    try:
        return json.loads(json.dumps(filtered, default=str))
    except Exception:
        return {k: str(v) for k, v in filtered.items()}


def _extract_config_dict(config: Any) -> dict[str, Any] | None:
    """Extract a plain dict from ConfigDict, dict, or argparse.Namespace."""
    if config is None:
        return None
    if hasattr(config, "to_dict"):
        return config.to_dict()
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "__dict__"):
        return {k: v for k, v in vars(config).items() if not k.startswith("_")}
    return None


def init_tracker(
    config: Any = None,
    *,
    project: str | None = None,
    name: str | None = None,
    default_name: str | None = None,
    group: str | None = None,
    trackio_dir: str | None = None,
    config_dict: dict[str, Any] | None = None,
    resume: str = "allow",
    capture_console: bool | None = None,
) -> Any:
    """Initialize a local `trackio` run and persist `config.json` to `checkpoint_dir`."""
    global _ACTIVE_RUN, _PREV_TRACKIO_DIR_ENV

    if _PREV_TRACKIO_DIR_ENV is not None:
        had_prev, prev_val = _PREV_TRACKIO_DIR_ENV
        if had_prev and prev_val is not None:
            os.environ["TRACKIO_DIR"] = prev_val
        else:
            os.environ.pop("TRACKIO_DIR", None)
        _PREV_TRACKIO_DIR_ENV = None

    # Always persist local config.json into checkpoint_dir when training config is given.
    ckpt_dir = (
        config.get("checkpoint_dir")
        if isinstance(config, dict)
        else (getattr(config, "checkpoint_dir", None) if config is not None else None)
    )
    if ckpt_dir:
        try:
            os.makedirs(ckpt_dir, exist_ok=True)
            cfg_path = os.path.join(ckpt_dir, "config.json")
            if hasattr(config, "save_json"):
                config.save_json(cfg_path)
            else:
                extracted = _extract_config_dict(config)
                if extracted is not None:
                    with open(cfg_path, "w") as f:
                        json.dump(_sanitize_config_dict(extracted), f, indent=2)
        except Exception as exc:
            print(f"Warning: could not write local config.json ({exc})")

    if not is_tracking_enabled(config):
        _sync_trackio_module_dirs(None)
        _ACTIVE_RUN = None
        return None

    explicit_dir = trackio_dir or (
        config.get("trackio_dir")
        if isinstance(config, dict)
        else (getattr(config, "trackio_dir", None) if config is not None else None)
    )
    resolved_dir = explicit_dir or os.environ.get("TRACKIO_DIR")
    if explicit_dir:
        _PREV_TRACKIO_DIR_ENV = (
            "TRACKIO_DIR" in os.environ,
            os.environ.get("TRACKIO_DIR"),
        )
        os.environ["TRACKIO_DIR"] = str(explicit_dir)

    import trackio
    from pathlib import Path

    target_dir = resolved_dir or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
        "trackio",
    )
    t_path = Path(str(target_dir)).expanduser().resolve()
    t_path.mkdir(parents=True, exist_ok=True)
    _sync_trackio_module_dirs(t_path)

    cfg_proj = (
        config.get("trackio_project")
        if isinstance(config, dict)
        else (getattr(config, "trackio_project", None) if config is not None else None)
    )
    resolved_project = (
        project
        or os.environ.get("TRACKIO_PROJECT")
        or cfg_proj
        or "sinter-ssl"
    )
    resolved_name = _resolve_run_name(
        config, explicit_name=name, default_name=default_name
    )
    resolved_group = _resolve_run_group(config, group)

    if config_dict is None:
        config_dict = _extract_config_dict(config)
    clean_cfg = _sanitize_config_dict(config_dict) if config_dict is not None else None

    resolved_capture_console: bool | None = capture_console
    if resolved_capture_console is None:
        env_cc = os.environ.get("TRACKIO_CAPTURE_CONSOLE", "").strip().lower()
        if env_cc in ("1", "true", "yes", "on"):
            resolved_capture_console = True
        elif env_cc in ("0", "false", "no", "off"):
            resolved_capture_console = False
        elif config is not None:
            cfg_cc = (
                config.get("trackio_capture_console")
                if isinstance(config, dict)
                else getattr(config, "trackio_capture_console", None)
            )
            if cfg_cc is not None:
                resolved_capture_console = bool(cfg_cc)

    _ACTIVE_RUN = trackio.init(
        project=resolved_project,
        name=resolved_name,
        group=resolved_group,
        config=clean_cfg,
        resume=resume,
        embed=False,
        capture_console=resolved_capture_console,
    )
    return _ACTIVE_RUN


def log_metrics(metrics: dict[str, Any], step: int | None = None) -> None:
    """Log scalar, media, or trace metrics to active local `trackio` run (no-op if disabled)."""
    if _ACTIVE_RUN is None or not metrics:
        return
    import trackio

    passthrough_types = tuple(
        t
        for t in (
            getattr(trackio, "Image", None),
            getattr(trackio, "Video", None),
            getattr(trackio, "Audio", None),
            getattr(trackio, "Html", None),
            getattr(trackio, "Table", None),
            getattr(trackio, "Histogram", None),
            getattr(trackio, "Trace", None),
            getattr(trackio, "Markdown", None),
        )
        if t is not None
    )
    trace_cls = getattr(trackio, "Trace", None)

    cleaned: dict[str, Any] = {}
    for k, v in metrics.items():
        if v is None:
            continue
        if passthrough_types and isinstance(v, passthrough_types):
            cleaned[k] = v
        elif (
            trace_cls is not None
            and isinstance(v, list)
            and v
            and all(isinstance(item, trace_cls) for item in v)
        ):
            cleaned[k] = v
        elif isinstance(v, (int, float, bool, str)):
            cleaned[k] = v
        elif hasattr(v, "item"):
            cleaned[k] = float(v.item())
        else:
            try:
                cleaned[k] = float(v)
            except Exception:
                cleaned[k] = str(v)

    if not cleaned:
        return

    def _is_trace_only_value(val: Any) -> bool:
        if trace_cls is None:
            return False
        if isinstance(val, trace_cls):
            return True
        return (
            isinstance(val, list)
            and bool(val)
            and all(isinstance(item, trace_cls) for item in val)
        )

    if (
        step is not None
        and getattr(_ACTIVE_RUN, "_is_local", False)
        and all(_is_trace_only_value(v) for v in cleaned.values())
    ):
        for k, v in cleaned.items():
            log_trace_only(k, v, step=int(step))
        return

    trackio.log(cleaned, step=step)


def make_trace(
    messages: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
    spans: list[dict[str, Any]] | None = None,
) -> Any:
    """Create a `trackio.Trace` when tracking is active, else None."""
    if _ACTIVE_RUN is None:
        return None
    import trackio

    trace_cls = getattr(trackio, "Trace", None)
    if trace_cls is None:
        return None
    return trace_cls(messages=messages, metadata=metadata, spans=spans)


def log_trace_only(
    key: str,
    trace_obj: Any,
    *,
    step: int = 0,
    timestamp: str | None = None,
    log_id: str | None = None,
) -> bool:
    """Persist a `trackio.Trace` directly to `traces` without inserting an empty `{}` `metrics` row."""
    if _ACTIVE_RUN is None or trace_obj is None:
        return False
    import uuid
    from datetime import datetime, timezone
    from trackio.sqlite_storage import SQLiteStorage

    try:
        project = str(_ACTIVE_RUN.project)
        run_name = str(_ACTIVE_RUN.name)
        run_id = str(_ACTIVE_RUN.id or run_name)
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        lid = log_id or uuid.uuid4().hex
        if isinstance(trace_obj, list):
            payload = [
                item._to_dict(project=project, run=run_name, step=int(step))
                if hasattr(item, "_to_dict")
                else item
                for item in trace_obj
            ]
        else:
            payload = (
                trace_obj._to_dict(project=project, run=run_name, step=int(step))
                if hasattr(trace_obj, "_to_dict")
                else trace_obj
            )
        _clean, rows = SQLiteStorage._split_trace_metrics(
            {str(key): payload},
            run=run_name,
            run_id=run_id,
            step=int(step),
            timestamp=ts,
            log_id=lid,
            space_id=None,
        )
        if not rows:
            return False
        db_path = SQLiteStorage.init_db(project)
        with SQLiteStorage._get_process_lock(project):
            with SQLiteStorage._get_connection(db_path) as conn:
                SQLiteStorage._insert_trace_rows(conn.cursor(), rows)
                conn.commit()
        SQLiteStorage.write_trace_sessions(project, rows)
        return True
    except Exception as exc:
        print(f"Warning: log_trace_only skipped ({exc})")
        return False


def backfill_epoch_traces_from_metrics(*, up_to_step: int | None = None) -> int:
    """Idempotently backfill missing `epoch_trace` entries in `traces` from prior `metrics` rows on resume."""
    if _ACTIVE_RUN is None:
        return 0
    import math
    from trackio.sqlite_storage import SQLiteStorage

    try:
        project = str(_ACTIVE_RUN.project)
        run_name = str(_ACTIVE_RUN.name)
        run_id = str(_ACTIVE_RUN.id or run_name)
        db_path = SQLiteStorage.get_project_db_path(project)
        if not db_path.exists():
            return 0
        db_path = SQLiteStorage.init_db(project)
        with SQLiteStorage._get_process_lock(project):
            with SQLiteStorage._get_connection(db_path) as conn:
                cur = conn.cursor()
                existing_steps = {
                    int(r[0])
                    for r in cur.execute(
                        "SELECT DISTINCT step FROM traces WHERE run_id = ? AND key = 'epoch_trace'",
                        (run_id,),
                    ).fetchall()
                }
                query = (
                    "SELECT step, timestamp, metrics, log_id FROM metrics "
                    "WHERE run_id = ? ORDER BY step ASC, id ASC"
                )
                metric_rows = cur.execute(query, (run_id,)).fetchall()
                to_insert = []
                seen_steps = set(existing_steps)
                for step_val, ts_val, raw_m, lid_val in metric_rows:
                    st = int(step_val)
                    if st in seen_steps:
                        continue
                    if up_to_step is not None and st > int(up_to_step):
                        continue
                    try:
                        m_dict = json.loads(
                            raw_m.decode("utf-8")
                            if isinstance(raw_m, (bytes, bytearray))
                            else str(raw_m)
                        )
                    except Exception:
                        continue
                    if not isinstance(m_dict, dict) or not m_dict:
                        continue
                    seen_steps.add(st)
                    loss_v = m_dict.get("train loss")
                    c1_v = m_dict.get("centroid test acc")
                    ema_c1_v = m_dict.get("EMA centroid test acc")
                    nn1_v = m_dict.get("1NN test acc")
                    ema_nn1_v = m_dict.get("EMA 1NN test acc")
                    summary_parts = [f"Epoch {st:03d} (historical metric trace)"]
                    if isinstance(loss_v, (int, float)):
                        summary_parts.append(f"loss={loss_v:.4f}")
                    if isinstance(nn1_v, (int, float)):
                        summary_parts.append(f"val_1nn={nn1_v:.4f}")
                    if isinstance(c1_v, (int, float)):
                        summary_parts.append(f"val_cent={c1_v:.4f}")
                    if isinstance(ema_nn1_v, (int, float)):
                        summary_parts.append(f"ema_1nn={ema_nn1_v:.4f}")
                    if isinstance(ema_c1_v, (int, float)):
                        summary_parts.append(f"ema_cent={ema_c1_v:.4f}")
                    raw_skip = m_dict.get("Train/spike_skip", 0.0)
                    try:
                        skip_rate = float(raw_skip)
                    except (TypeError, ValueError):
                        skip_rate = 0.0
                    if not math.isfinite(skip_rate) or skip_rate < 0.0:
                        skip_rate = 0.0
                    tr_obj = make_trace(
                        messages=[
                            {
                                "role": "user",
                                "content": f"Epoch {st:03d} summary ({run_name})",
                            },
                            {
                                "role": "assistant",
                                "content": " | ".join(summary_parts),
                            },
                        ],
                        metadata={
                            "status": "ok" if skip_rate == 0.0 else "warn",
                            "epoch": st,
                            "backfilled_from_metrics": True,
                            "spike_skip_rate": round(skip_rate, 6),
                        },
                        spans=[
                            {
                                "id": f"ep{st:03d}_hist",
                                "name": f"epoch_{st:03d}",
                                "kind": "span",
                                "status": "ok",
                                "start_time": str(ts_val),
                                "end_time": str(ts_val),
                                "output": {
                                    k: m_dict[k]
                                    for k in (
                                        "train loss",
                                        "1NN test acc",
                                        "centroid test acc",
                                        "EMA 1NN test acc",
                                        "EMA centroid test acc",
                                        "Train/ssl_grad_norm",
                                        "Train/roi_loss",
                                    )
                                    if k in m_dict
                                },
                            }
                        ],
                    )
                    if tr_obj is None:
                        continue
                    det_lid = str(lid_val or f"hist-ep{st:03d}")
                    payload = tr_obj._to_dict(
                        project=project, run=run_name, step=st
                    )
                    _c, rows = SQLiteStorage._split_trace_metrics(
                        {"epoch_trace": payload},
                        run=run_name,
                        run_id=run_id,
                        step=st,
                        timestamp=str(ts_val),
                        log_id=det_lid,
                        space_id=None,
                    )
                    to_insert.extend(rows)
                if to_insert:
                    SQLiteStorage._insert_trace_rows(cur, to_insert)
                    conn.commit()
        if to_insert:
            SQLiteStorage.write_trace_sessions(project, to_insert)
        return len(to_insert)
    except Exception as exc:
        print(f"Warning: backfill_epoch_traces_from_metrics skipped ({exc})")
        return 0


def make_image(value: Any, caption: str | None = None) -> Any:
    """Create a `trackio.Image` when tracking is active, else None."""
    if _ACTIVE_RUN is None:
        return None
    import trackio

    return trackio.Image(value, caption=caption)


def make_video(
    value: Any, caption: str | None = None, fps: int = 15, format: str = "mp4"
) -> Any:
    """Create a `trackio.Video` when tracking is active, else None."""
    if _ACTIVE_RUN is None:
        return None
    import trackio

    return trackio.Video(value, caption=caption, fps=fps, format=format)


def _glob_base_dir(glob_str: str) -> str:
    """Return the non-wildcard base directory prefix of a glob pattern."""
    parts = []
    for part in os.path.normpath(glob_str).split(os.sep):
        if any(ch in part for ch in ("*", "?", "[")):
            break
        parts.append(part)
    if not parts:
        return "."
    base = os.sep.join(parts) or os.sep
    return base if os.path.isdir(base) else (os.path.dirname(base) or ".")


def save_files(
    glob_str: str,
    project: str | None = None,
    dest_dir: str | None = None,
) -> None:
    """Save source/config files recursively into `dest_dir/src_snapshot` and local trackio storage."""
    if dest_dir:
        import glob
        import shutil

        try:
            snap_dir = os.path.join(dest_dir, "src_snapshot")
            os.makedirs(snap_dir, exist_ok=True)
            base_dir = _glob_base_dir(glob_str)
            for path in glob.glob(glob_str, recursive=True):
                if os.path.isfile(path):
                    rel = os.path.relpath(path, base_dir)
                    if rel.startswith(".."):
                        rel = os.path.basename(path)
                    target = os.path.join(snap_dir, rel)
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    shutil.copy2(path, target)
        except Exception as exc:
            print(f"Warning: local file snapshot skipped ({exc})")

    if _ACTIVE_RUN is None:
        return
    import trackio

    try:
        trackio.save(glob_str, project=project)
    except Exception as exc:
        print(f"Warning: trackio.save skipped ({exc})")


def finish_tracker() -> None:
    """Finish the active local `trackio` run cleanly."""
    global _ACTIVE_RUN, _PREV_TRACKIO_DIR_ENV

    if _ACTIVE_RUN is None:
        if _PREV_TRACKIO_DIR_ENV is not None:
            had_prev, prev_val = _PREV_TRACKIO_DIR_ENV
            if had_prev and prev_val is not None:
                os.environ["TRACKIO_DIR"] = prev_val
            else:
                os.environ.pop("TRACKIO_DIR", None)
            _PREV_TRACKIO_DIR_ENV = None
            _sync_trackio_module_dirs(None)
        return
    import trackio

    try:
        trackio.finish()
    except Exception as exc:
        print(f"Warning: trackio.finish warning ({exc})")
    finally:
        _ACTIVE_RUN = None
        if _PREV_TRACKIO_DIR_ENV is not None:
            had_prev, prev_val = _PREV_TRACKIO_DIR_ENV
            if had_prev and prev_val is not None:
                os.environ["TRACKIO_DIR"] = prev_val
            else:
                os.environ.pop("TRACKIO_DIR", None)
            _PREV_TRACKIO_DIR_ENV = None
            _sync_trackio_module_dirs(None)
