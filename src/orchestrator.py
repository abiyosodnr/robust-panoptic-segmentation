"""Crash-Resumable Experiment Orchestrator & Registry Reporter."""

from __future__ import annotations

import gc
import json
import shutil
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable


class ExperimentOrchestrator:
    """
    Tracks multi-stage ML experiments in persistent JSON + Markdown registries,
    auto-skips completed stages on resume, and promotes the highest-scoring artifact.
    """

    def __init__(self, out_dir: Path, best_artifact_path: Path, hardware_label: str = "GPU"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.reg_path = self.out_dir / "experiment_registry.json"
        self.md_path = self.out_dir / "experiment_summary.md"
        self.best_artifact_path = Path(best_artifact_path)
        self.hardware_label = hardware_label

        if self.reg_path.exists():
            self.registry = json.loads(self.reg_path.read_text(encoding="utf-8"))
        else:
            self.registry = {
                "created_at": datetime.now().isoformat(),
                "hardware": hardware_label,
                "best_hard_pq": -1.0,
                "best_exp": None,
                "experiments": {},
            }
            self._save()

    def _save(self) -> None:
        self.reg_path.write_text(json.dumps(self.registry, indent=2), encoding="utf-8")
        lines = [
            f"# Experiment Registry ({self.hardware_label})\n",
            f"**Best Experiment:** `{self.registry['best_exp']}` | "
            f"**Best Hard-Val PQ:** `{self.registry['best_hard_pq']:.5f}`\n",
            "| Exp ID | Status | Clean-Val PQ | Hard-Val PQ | PQ_1 | PQ_2 | PQ_3 | PQ_4 | Time (m) | Notes |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for eid, info in self.registry["experiments"].items():
            pc = info.get("hard_per_class", {})
            lines.append(
                f"| `{eid}` | {info.get('status', '?')} | "
                f"{info.get('clean_pq', 0.0):.5f} | **{info.get('hard_pq', 0.0):.5f}** | "
                f"{pc.get('1', {}).get('PQ', 0):.4f} | {pc.get('2', {}).get('PQ', 0):.4f} | "
                f"{pc.get('3', {}).get('PQ', 0):.4f} | {pc.get('4', {}).get('PQ', 0):.4f} | "
                f"{info.get('elapsed_min', 0.0):.1f} | {info.get('notes', '')} |"
            )
        self.md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def is_done(self, exp_id: str) -> bool:
        return self.registry["experiments"].get(exp_id, {}).get("status") == "done"

    def run(self, exp_id: str, fn: Callable[[], dict | None], force: bool = False) -> dict | None:
        if not force and self.is_done(exp_id):
            info = self.registry["experiments"][exp_id]
            print(f"[Orchestrator] SKIPPING {exp_id} (already DONE | Hard-PQ={info.get('hard_pq', 0):.5f})")
            return info

        print(f"\n{'=' * 72}\n[Orchestrator] STARTING {exp_id}\n{'=' * 72}")
        t0 = time.time()
        self.registry["experiments"][exp_id] = {
            "status": "running",
            "started_at": datetime.now().isoformat(),
        }
        self._save()
        try:
            res = fn() or {}
            elapsed = (time.time() - t0) / 60.0
            res["status"] = "done"
            res["elapsed_min"] = round(elapsed, 2)
            res["finished_at"] = datetime.now().isoformat()
            self.registry["experiments"][exp_id] = res

            hard_pq = float(res.get("hard_pq", -1.0))
            sub_path = res.get("submission_path")
            if sub_path and Path(sub_path).exists() and hard_pq > self.registry["best_hard_pq"]:
                self.registry["best_hard_pq"] = hard_pq
                self.registry["best_exp"] = exp_id
                self.best_artifact_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sub_path, self.best_artifact_path)
            self._save()
            return res
        except Exception as exc:
            elapsed = (time.time() - t0) / 60.0
            print(f"[Orchestrator] ERROR in {exp_id} after {elapsed:.1f}m:\n{traceback.format_exc()}")
            self.registry["experiments"][exp_id] = {
                "status": "failed",
                "elapsed_min": round(elapsed, 2),
                "error": str(exc),
            }
            self._save()
            return None
        finally:
            gc.collect()
