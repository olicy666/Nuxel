"""Nuxel v2.2 Benchmark: Geometry-Grounded Differentiable Physics World Model (Nuxel-GeoWM)
vs. Black-Box MLP World Model, Blind SuperMimic-Style World Model, and Matched/5x Model-Free PPO.

Evaluates ALL 4 real MuJoCo 4.1 multi-physics manipulation tasks across 3 independent seeds (2026, 2027, 2028)
on strictly disjoint Held-Out ID (64 worlds/task) and Held-Out OOD (64 worlds/task) suites:
  1. PPO_Blind_24k            (Model-Free PPO, 24k transitions, no physics)
  2. PPO_Oracle_24k           (Model-Free PPO, 24k transitions, same known phi + safety prior)
  3. PPO_Oracle_120k          (Model-Free PPO, 5x = 120k transitions, same known phi + safety prior)
  4. Blind_WM_BPTT            (SuperMimic-style differentiable WM + BPTT, 24k transitions, no physics)
  5. MLP_WM_KnownPhi          (Black-box physics MLP WM + BPTT, 24k transitions, NO analytical SDF/geometry layer)
  6. MLP_WM_OnlineGradID      (Black-box MLP WM + zero-privilege Online Gradient System-ID)
  7. Nuxel_GeoWM_PriorOnly    (Full Nuxel-GeoWM + BPTT, evaluated with prior mean only — NO online ID)
  8. Nuxel_GeoWM_OnlineGradID (Full Nuxel-GeoWM + BPTT, ZERO privileged hidden physics + Online Gradient System-ID!)
  9. Nuxel_GeoWM_KnownPhi     (Full Nuxel-GeoWM + BPTT with known phi — upper bound matching PPO_Oracle)

Outputs:
  - results_v22_geowm/v22_geowm_results.json (saved incrementally after every task/seed!)
  - results_v22_geowm/checkpoints/{task}_seed{seed}.pt (for seed 2026 video rendering & audit)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from nuxel.envs.manipulation import (
    MultiPhysicsNuxelEnvPool,
    TASK_NAMES,
    sample_task_spec,
)
from nuxel.world_model import (
    evaluate_policy_in_mujoco,
    evaluate_wm_rollout_mse,
    train_ppo_baseline,
    train_world_model_bptt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results_v22_geowm"
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_JSON = OUT_DIR / "v22_geowm_results.json"

METHOD_ORDER = [
    "PPO_Blind_24k",
    "PPO_Oracle_24k",
    "PPO_Oracle_120k",
    "Blind_WM_BPTT",
    "MLP_WM_KnownPhi",
    "MLP_WM_OnlineGradID",
    "Nuxel_GeoWM_PriorOnly",
    "Nuxel_GeoWM_OnlineGradID",
    "Nuxel_GeoWM_KnownPhi",
]


def _aggregate_seeds(per_seed: dict[str, dict]) -> dict:
    """Compute Mean +/- SD across seeds for every task, split, and method."""
    agg: dict = {}
    for task in TASK_NAMES:
        seeds_avail = [s for s in sorted(per_seed.keys()) if task in per_seed[s]]
        if not seeds_avail:
            continue
        agg[task] = {"n_seeds": len(seeds_avail), "seeds": seeds_avail, "id": {}, "ood": {}, "wm_mse_id": {}, "wm_mse_ood": {}, "train_wall_s": {}}
        for split in ("id", "ood"):
            for m in METHOD_ORDER:
                vals = [per_seed[s][task][split][m] for s in seeds_avail if m in per_seed[s][task][split]]
                if not vals:
                    continue
                entry = {}
                for metric in ("success_rate", "mean_return", "crush_rate", "tip_rate", "mean_goal_err_mm", "mean_yaw_deg", "mean_grad_id_ms_per_env"):
                    arr = np.array([v[metric] for v in vals], dtype=np.float64)
                    entry[metric] = {"mean": round(float(arr.mean()), 4), "sd": round(float(arr.std(ddof=0)), 4)}
                # Aggregate parameter recovery MAE
                p_keys = list(vals[0].get("inferred_param_mae", {}).keys())
                if p_keys:
                    entry["prior_param_mae"] = {
                        k: round(float(np.mean([v["prior_param_mae"][k] for v in vals])), 4) for k in p_keys
                    }
                    entry["inferred_param_mae"] = {
                        k: round(float(np.mean([v["inferred_param_mae"][k] for v in vals])), 4) for k in p_keys
                    }
                agg[task][split][m] = entry
        for split_k in ("wm_mse_id", "wm_mse_ood"):
            for vname in ("blind", "mlp_phys", "nuxel_geowm"):
                vals = [per_seed[s][task][split_k][vname] for s in seeds_avail if vname in per_seed[s][task][split_k]]
                if vals:
                    agg[task][split_k][vname] = {
                        mk: {"mean": round(float(np.mean([v[mk] for v in vals])), 3),
                             "sd": round(float(np.std([v[mk] for v in vals], ddof=0)), 3)}
                        for mk in vals[0].keys()
                    }
        for k_time in per_seed[seeds_avail[0]][task]["train_wall_s"].keys():
            arr = np.array([per_seed[s][task]["train_wall_s"][k_time] for s in seeds_avail], dtype=np.float64)
            agg[task]["train_wall_s"][k_time] = round(float(arr.mean()), 2)
    return agg


def run_task_seed(
    task: str,
    seed: int,
    device: torch.device,
    n_envs: int = 16,
    n_workers: int = 12,
    n_eval: int = 64,
    save_ckpt: bool = False,
) -> dict:
    t_task0 = time.perf_counter()
    print(f"\n==================== [{task}] seed={seed} (device={device}) ====================", flush=True)

    # Strictly disjoint paired ID & OOD evaluation worlds (fixed eval RNG per task so paired across seeds & methods!)
    task_salt = (TASK_NAMES.index(task) + 1) * 100003
    rng_id = np.random.default_rng(700001 + task_salt)
    rng_ood = np.random.default_rng(900007 + task_salt)
    id_specs = [sample_task_spec(task, rng_id, split="id") for _ in range(n_eval)]
    ood_specs = [sample_task_spec(task, rng_ood, split="ood") for _ in range(n_eval)]

    id_steps = (2, 4, 7, 11, 16)
    res: dict = {"id": {}, "ood": {}, "wm_mse_id": {}, "wm_mse_ood": {}, "train_wall_s": {}, "train_info": {}}
    ckpts_to_save: dict = {}

    with MultiPhysicsNuxelEnvPool(task, n_envs=n_envs, n_workers=n_workers, sensor_noise=True, seed=seed) as pool:
        # 1. Blind World Model + BPTT (SuperMimic-style pose-only baseline, 24k transitions)
        wm_blind, pol_blind, inf_b = train_world_model_bptt(
            task, "blind", pool, device, seed=seed,
            init_episodes=320, dagger_rounds=3, round_episodes=160, wm_epochs=26, bptt_iters=160,
        )
        res["train_wall_s"]["Blind_WM_BPTT"] = inf_b["train_wall_s"]
        res["train_info"]["Blind_WM_BPTT"] = inf_b
        res["id"]["Blind_WM_BPTT"] = evaluate_policy_in_mujoco(task, pool, id_specs, pol_blind, device, mode="blind")
        res["ood"]["Blind_WM_BPTT"] = evaluate_policy_in_mujoco(task, pool, ood_specs, pol_blind, device, mode="blind")
        res["wm_mse_id"]["blind"] = evaluate_wm_rollout_mse(wm_blind, pool, id_specs, pol_blind, device)
        res["wm_mse_ood"]["blind"] = evaluate_wm_rollout_mse(wm_blind, pool, ood_specs, pol_blind, device)
        print(f"  Blind_WM_BPTT         | ID succ={res['id']['Blind_WM_BPTT']['success_rate']*100:5.1f}% ret={res['id']['Blind_WM_BPTT']['mean_return']:6.2f} | OOD succ={res['ood']['Blind_WM_BPTT']['success_rate']*100:5.1f}% ret={res['ood']['Blind_WM_BPTT']['mean_return']:6.2f} ({inf_b['train_wall_s']}s)", flush=True)

        # 2. Black-Box Physics MLP World Model + BPTT (NO DifferentiableNuxelGeometryLayer, 24k transitions)
        wm_mlp, pol_mlp, inf_m = train_world_model_bptt(
            task, "mlp_phys", pool, device, seed=seed,
            init_episodes=320, dagger_rounds=3, round_episodes=160, wm_epochs=26, bptt_iters=160,
        )
        res["train_wall_s"]["MLP_WM_BPTT"] = inf_m["train_wall_s"]
        res["train_info"]["MLP_WM_BPTT"] = inf_m
        res["id"]["MLP_WM_KnownPhi"] = evaluate_policy_in_mujoco(task, pool, id_specs, pol_mlp, device, mode="known_phi")
        res["ood"]["MLP_WM_KnownPhi"] = evaluate_policy_in_mujoco(task, pool, ood_specs, pol_mlp, device, mode="known_phi")
        res["id"]["MLP_WM_OnlineGradID"] = evaluate_policy_in_mujoco(
            task, pool, id_specs, pol_mlp, device, mode="online_grad_id", world_model=wm_mlp, id_steps=id_steps, grad_steps=16,
        )
        res["ood"]["MLP_WM_OnlineGradID"] = evaluate_policy_in_mujoco(
            task, pool, ood_specs, pol_mlp, device, mode="online_grad_id", world_model=wm_mlp, id_steps=id_steps, grad_steps=16,
        )
        res["wm_mse_id"]["mlp_phys"] = evaluate_wm_rollout_mse(wm_mlp, pool, id_specs, pol_mlp, device)
        res["wm_mse_ood"]["mlp_phys"] = evaluate_wm_rollout_mse(wm_mlp, pool, ood_specs, pol_mlp, device)
        print(f"  MLP_WM (Known/GradID) | ID succ={res['id']['MLP_WM_KnownPhi']['success_rate']*100:5.1f}%/{res['id']['MLP_WM_OnlineGradID']['success_rate']*100:5.1f}% | OOD succ={res['ood']['MLP_WM_KnownPhi']['success_rate']*100:5.1f}%/{res['ood']['MLP_WM_OnlineGradID']['success_rate']*100:5.1f}% ({inf_m['train_wall_s']}s)", flush=True)

        # 3. Full Nuxel-GeoWM (Analytical SDF + Lever Arm + Oil-Patch + Physics Primitives) + BPTT (24k transitions)
        wm_geo, pol_geo, inf_g = train_world_model_bptt(
            task, "nuxel_geowm", pool, device, seed=seed,
            init_episodes=320, dagger_rounds=3, round_episodes=160, wm_epochs=26, bptt_iters=160,
        )
        res["train_wall_s"]["Nuxel_GeoWM_BPTT"] = inf_g["train_wall_s"]
        res["train_info"]["Nuxel_GeoWM_BPTT"] = inf_g
        res["id"]["Nuxel_GeoWM_KnownPhi"] = evaluate_policy_in_mujoco(task, pool, id_specs, pol_geo, device, mode="known_phi")
        res["ood"]["Nuxel_GeoWM_KnownPhi"] = evaluate_policy_in_mujoco(task, pool, ood_specs, pol_geo, device, mode="known_phi")
        res["id"]["Nuxel_GeoWM_PriorOnly"] = evaluate_policy_in_mujoco(task, pool, id_specs, pol_geo, device, mode="blind")
        res["ood"]["Nuxel_GeoWM_PriorOnly"] = evaluate_policy_in_mujoco(task, pool, ood_specs, pol_geo, device, mode="blind")
        res["id"]["Nuxel_GeoWM_OnlineGradID"] = evaluate_policy_in_mujoco(
            task, pool, id_specs, pol_geo, device, mode="online_grad_id", world_model=wm_geo, id_steps=id_steps, grad_steps=16,
        )
        res["ood"]["Nuxel_GeoWM_OnlineGradID"] = evaluate_policy_in_mujoco(
            task, pool, ood_specs, pol_geo, device, mode="online_grad_id", world_model=wm_geo, id_steps=id_steps, grad_steps=16,
        )
        res["wm_mse_id"]["nuxel_geowm"] = evaluate_wm_rollout_mse(wm_geo, pool, id_specs, pol_geo, device)
        res["wm_mse_ood"]["nuxel_geowm"] = evaluate_wm_rollout_mse(wm_geo, pool, ood_specs, pol_geo, device)
        print(
            f"  Nuxel_GeoWM (Prior/GradID/Known) | ID={res['id']['Nuxel_GeoWM_PriorOnly']['success_rate']*100:5.1f}%/{res['id']['Nuxel_GeoWM_OnlineGradID']['success_rate']*100:5.1f}%/{res['id']['Nuxel_GeoWM_KnownPhi']['success_rate']*100:5.1f}% | "
            f"OOD={res['ood']['Nuxel_GeoWM_PriorOnly']['success_rate']*100:5.1f}%/{res['ood']['Nuxel_GeoWM_OnlineGradID']['success_rate']*100:5.1f}%/{res['ood']['Nuxel_GeoWM_KnownPhi']['success_rate']*100:5.1f}% ({inf_g['train_wall_s']}s)",
            flush=True,
        )
        print(f"    -> GradID Param MAE (ID):  prior={res['id']['Nuxel_GeoWM_OnlineGradID']['prior_param_mae']} -> est={res['id']['Nuxel_GeoWM_OnlineGradID']['inferred_param_mae']}", flush=True)
        print(f"    -> GradID Param MAE (OOD): prior={res['ood']['Nuxel_GeoWM_OnlineGradID']['prior_param_mae']} -> est={res['ood']['Nuxel_GeoWM_OnlineGradID']['inferred_param_mae']}", flush=True)

        # 4. Matched Model-Free PPO Baselines (24k Blind, 24k Oracle, and 5x = 120k Oracle!)
        ppo_b24, inf_pb = train_ppo_baseline(task, False, pool, device, seed=seed, total_transitions=24000)
        res["train_wall_s"]["PPO_Blind_24k"] = inf_pb["train_wall_s"]
        res["id"]["PPO_Blind_24k"] = evaluate_policy_in_mujoco(task, pool, id_specs, ppo_b24, device, mode="ppo_blind")
        res["ood"]["PPO_Blind_24k"] = evaluate_policy_in_mujoco(task, pool, ood_specs, ppo_b24, device, mode="ppo_blind")

        ppo_o24, inf_po24 = train_ppo_baseline(task, True, pool, device, seed=seed, total_transitions=24000)
        res["train_wall_s"]["PPO_Oracle_24k"] = inf_po24["train_wall_s"]
        res["id"]["PPO_Oracle_24k"] = evaluate_policy_in_mujoco(task, pool, id_specs, ppo_o24, device, mode="ppo_oracle")
        res["ood"]["PPO_Oracle_24k"] = evaluate_policy_in_mujoco(task, pool, ood_specs, ppo_o24, device, mode="ppo_oracle")

        ppo_o120, inf_po120 = train_ppo_baseline(task, True, pool, device, seed=seed, total_transitions=120000)
        res["train_wall_s"]["PPO_Oracle_120k"] = inf_po120["train_wall_s"]
        res["id"]["PPO_Oracle_120k"] = evaluate_policy_in_mujoco(task, pool, id_specs, ppo_o120, device, mode="ppo_oracle")
        res["ood"]["PPO_Oracle_120k"] = evaluate_policy_in_mujoco(task, pool, ood_specs, ppo_o120, device, mode="ppo_oracle")

        print(
            f"  PPO (Blind24k/Orac24k/Orac120k)  | ID={res['id']['PPO_Blind_24k']['success_rate']*100:5.1f}%/{res['id']['PPO_Oracle_24k']['success_rate']*100:5.1f}%/{res['id']['PPO_Oracle_120k']['success_rate']*100:5.1f}% | "
            f"OOD={res['ood']['PPO_Blind_24k']['success_rate']*100:5.1f}%/{res['ood']['PPO_Oracle_24k']['success_rate']*100:5.1f}%/{res['ood']['PPO_Oracle_120k']['success_rate']*100:5.1f}% "
            f"(wall={inf_pb['train_wall_s']}/{inf_po24['train_wall_s']}/{inf_po120['train_wall_s']}s)",
            flush=True,
        )

        if save_ckpt:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            ckpts_to_save = {
                "wm_blind": wm_blind.state_dict(),
                "pol_blind": pol_blind.state_dict(),
                "wm_mlp": wm_mlp.state_dict(),
                "pol_mlp": pol_mlp.state_dict(),
                "wm_geo": wm_geo.state_dict(),
                "pol_geo": pol_geo.state_dict(),
                "ppo_blind_24k": ppo_b24.state_dict(),
                "ppo_oracle_120k": ppo_o120.state_dict(),
            }
            torch.save(ckpts_to_save, CKPT_DIR / f"{task}_seed{seed}.pt")

    print(f"  [DONE] {task} seed={seed} in {time.perf_counter() - t_task0:.1f}s", flush=True)
    return res


def _validate_incremental_provenance(old_dig: object, new_dig: dict[str, str]) -> None:
    """Strictly verify incremental resume provenance: exact key set, valid 16/64-char hex, exact match."""
    hex_chars = frozenset("0123456789abcdef")
    if not isinstance(old_dig, dict) or not old_dig:
        raise RuntimeError(
            "Incremental resume aborted: existing JSON is missing valid provenance.core_files_sha256. "
            "Re-run with --fresh."
        )
    if set(old_dig.keys()) != set(new_dig.keys()):
        raise RuntimeError(
            f"Incremental resume aborted: tracked provenance key mismatch "
            f"({sorted(old_dig.keys())} vs {sorted(new_dig.keys())}). Re-run with --fresh."
        )
    for k, old_v in old_dig.items():
        new_v = new_dig[k]
        if (
            not isinstance(old_v, str)
            or len(old_v) not in (16, 64)
            or not all(ch in hex_chars for ch in old_v)
        ):
            raise RuntimeError(
                f"Incremental resume aborted: invalid provenance digest format for {k}: {old_v!r}. "
                "Re-run with --fresh."
            )
        expected = new_v if len(old_v) == 64 else new_v[:16]
        if old_v != expected:
            raise RuntimeError(
                f"Incremental resume aborted: SHA-256 mismatch for {k} ({old_v} != {expected}). "
                "Re-run with --fresh to avoid mixing provenance across code versions."
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASK_NAMES))
    ap.add_argument("--seeds", default="2026,2027,2028")
    ap.add_argument("--n_envs", type=int, default=16)
    ap.add_argument("--n_workers", type=int, default=8)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--fresh", action="store_true", help="Ignore any existing JSON and write a clean run from scratch")
    args = ap.parse_args()

    from experiments._provenance import collect_provenance

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Nuxel v2.2 GeoWM Benchmark | device={device} ({gpu_name}) | tasks={tasks} | seeds={seeds}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prov = collect_provenance(REPO_ROOT, Path(__file__))
    if OUT_JSON.exists() and not args.fresh:
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        _validate_incremental_provenance(
            payload.get("provenance", {}).get("core_files_sha256"),
            prov["core_files_sha256"],
        )
    else:
        payload = {
            "provenance": prov,
            "meta": {
                "device": str(device),
                "gpu_name": gpu_name,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "n_eval_per_split": args.n_eval,
                "wm_transitions": 24000,
                "ppo_matched_transitions": 24000,
                "ppo_5x_transitions": 120000,
                "force_monitor_hz": 400,
                "force_definition": "net_world_normal_resultant_ee_object",
            },
            "per_seed": {},
            "summary": {},
        }

    for seed in seeds:
        sk = str(seed)
        if sk not in payload["per_seed"]:
            payload["per_seed"][sk] = {}
        for task in tasks:
            payload["per_seed"][sk][task] = run_task_seed(
                task, seed, device,
                n_envs=args.n_envs, n_workers=args.n_workers, n_eval=args.n_eval,
                save_ckpt=(seed == seeds[0]),
            )
            payload["summary"] = _aggregate_seeds(payload["per_seed"])
            OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nALL DONE -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
