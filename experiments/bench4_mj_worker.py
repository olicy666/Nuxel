"""Persistent JSON-lines MuJoCo 4.1.0 worker for Bench 4-v2 closed-loop probe & action execution.
Runs under `.venv/bin/python` (CUDA_VISIBLE_DEVICES="") so GPU inference (`miniconda3/bin/python`)
can execute real MuJoCo 4.1.0 rollouts without mutating any server Python environment."""

from __future__ import annotations

import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from physel3d.v06_bench4 import evaluate_bench4_action, mujoco_real_probe
from physel3d.v06_stats import runtime_metadata
from physel3d.world import PhyselWorld


def main() -> None:
    env = runtime_metadata(require_mujoco_410=True)
    sys.stdout.write(json.dumps({"ready": True, "runtime_env": env}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        w = PhyselWorld.from_physir(req["world_physir"], fmt="json")
        if cmd == "probe":
            res = mujoco_real_probe(w, req["truth"], req["probe_action"], req["task_id"], int(req["call_idx"]))
            out = {"observation": res["observation"].tolist(), "crushed": bool(res["crushed"]), "engine": res["engine"]}
        elif cmd == "eval":
            task_stub = {
                "subtype": req["subtype"],
                "true_params": req["truth"],
                "init_xy": req["init_xy"],
                "table_top_z": req["table_top_z"],
            }
            out = evaluate_bench4_action(task_stub, w, req["kind"], req["payload"])
        else:
            out = {"error": f"unknown cmd {cmd!r}"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
