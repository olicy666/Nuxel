"""Benchmark 6: Fixed-slot discrete tokenizer rate-distortion and MuJoCo physics preservation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.canonical import canonicalize_world
from physel3d.factory import ARCHETYPES, sample_procedural_world
from physel3d.primitives import Physel, PhyselBody, quat_normalize
from physel3d.tokenizer import PhyselTokenizer
from physel3d.world import PhyselWorld


def _eval_worlds() -> list[tuple[str, PhyselWorld]]:
    rng = np.random.default_rng(77)
    worlds = []
    for idx in range(12):
        arch = ARCHETYPES[idx % len(ARCHETYPES)]
        w, _ = sample_procedural_world(rng, arch, split="train")
        # Inject an exact 180-deg (qw == 0) rotated box on idx==2 to stress-test smallest-3 quaternion
        if idx == 2:
            for b in w.bodies:
                if b.regime != "fixed":
                    b.physels[0].quat = quat_normalize([0.0, 0.0, 1.0, 0.0])
                    break
        worlds.append((f"{arch}_{idx}", canonicalize_world(w, rename_bodies=True, rename_physels=True)))
    return worlds


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(np.dot(quat_normalize(q1), quat_normalize(q2))))
    return float(np.degrees(2.0 * np.arccos(np.clip(dot, -1.0, 1.0))))


def run(out_dir: str = "results_v02") -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    worlds = _eval_worlds()
    rng = np.random.default_rng(123)
    probe_pts = rng.uniform(-0.35, 0.35, size=(160, 3))

    try:
        import mujoco  # noqa: F401
        verifier = MuJoCoVerifier()
    except ImportError:
        verifier = None

    # Precompute reference MuJoCo rollouts on original unquantized worlds
    ref_rollouts = {}
    if verifier is not None:
        for wid, w in worlds:
            ref_rollouts[wid] = verifier.verify_rollout(w, duration_s=0.30)

    bit_rows = []
    for bits in (6, 8, 10, 12):
        n_bins = 2 ** bits
        tok = PhyselTokenizer(n_bins=n_bins)
        pos_errs, size_errs, sdf_errs, quat_errs = [], [], [], []
        g_vec_errs, g_xy_errs, m_errs, mu_errs, k_errs, y_errs = [], [], [], [], [], []
        tok_counts, str_char_counts, yaml_tok_counts = [], [], []
        mj_pass, mj_rest_pass, mj_drifts = [], [], []
        clipped_total = 0

        for wid, w in worlds:
            yaml_toks = max(1, round(len(w.to_physir("yaml")) / 4))
            ids = tok.encode(w, canonicalize=False)
            g_str = tok.encode_to_str(w, canonicalize=False)
            clipped_total += int(tok.last_encode_stats.get("clipped_count", 0))
            dec = tok.decode(ids, strict=True)
            tok_counts.append(len(ids))
            str_char_counts.append(len(g_str))
            yaml_tok_counts.append(yaml_toks)
            g_diff = np.asarray(w.field.gravity_mps2, dtype=float) - np.asarray(dec.field.gravity_mps2, dtype=float)
            g_vec_errs.append(float(np.linalg.norm(g_diff)))
            g_xy_errs.append(float(np.hypot(g_diff[0], g_diff[1])))

            for b0, b1 in zip(w.bodies, dec.bodies):
                sdf_errs.append(float(np.sqrt(np.mean((b0.sdf(probe_pts) - b1.sdf(probe_pts)) ** 2))))
                for p0, p1 in zip(b0.physels, b1.physels):
                    pos_errs.append(float(np.linalg.norm(p0.pos - p1.pos)))
                    size_errs.append(float(np.linalg.norm(p0.size - p1.size)))
                    quat_errs.append(_quat_angle_deg(p0.quat, p1.quat))
                    if p0.sign > 0 and p0.belief.mass_kg.mean > 1e-4:
                        m_errs.append(abs(p0.belief.mass_kg.mean - p1.belief.mass_kg.mean) / p0.belief.mass_kg.mean)
                        mu_errs.append(abs(p0.belief.friction.mean - p1.belief.friction.mean) / p0.belief.friction.mean)
                        k_errs.append(abs(p0.belief.stiffness_npm.mean - p1.belief.stiffness_npm.mean) / p0.belief.stiffness_npm.mean)
                        y_errs.append(abs(p0.belief.yield_force_n.mean - p1.belief.yield_force_n.mean) / p0.belief.yield_force_n.mean)

            if verifier is not None:
                res = verifier.verify_rollout(dec, duration_s=0.30)
                mj_pass.append(bool(res["passed"]))
                mj_rest_pass.append(bool(res["passed"] and res.get("rest_stable", True)))
                ref = ref_rollouts[wid]
                drifts = [
                    float(np.linalg.norm(
                        np.asarray(res["final_poses"][bid]["pos"]) - np.asarray(ref["final_poses"][bid]["pos"])
                    ))
                    for bid in ref["final_poses"]
                    if bid in res["final_poses"]
                ]
                if drifts:
                    mj_drifts.append(float(np.mean(drifts)))

        bit_rows.append({
            "bits": bits,
            "n_bins": n_bins,
            "vocab_size": tok.vocab_size,
            "mean_discrete_tokens": float(np.mean(tok_counts)),
            "mean_grammar_chars": float(np.mean(str_char_counts)),
            "mean_grammar_bpe_est": float(np.mean(str_char_counts) / 3.0),
            "mean_yaml_tokens": float(np.mean(yaml_tok_counts)),
            "compression_vs_yaml_x": float(np.mean(yaml_tok_counts) / max(np.mean(tok_counts), 1e-9)),
            "pos_rmse_mm": float(1000.0 * np.sqrt(np.mean(np.square(pos_errs)))),
            "size_rmse_mm": float(1000.0 * np.sqrt(np.mean(np.square(size_errs)))),
            "sdf_rmse_mm": float(1000.0 * np.mean(sdf_errs)),
            "quat_err_deg": float(np.mean(quat_errs)),
            "gravity_err_mps2": float(np.mean(g_vec_errs)),
            "gravity_lateral_xy_err_mps2": float(np.mean(g_xy_errs)),
            "mass_rel_err_pct": float(100.0 * np.mean(m_errs)),
            "friction_rel_err_pct": float(100.0 * np.mean(mu_errs)),
            "stiffness_rel_err_pct": float(100.0 * np.mean(k_errs)),
            "yield_rel_err_pct": float(100.0 * np.mean(y_errs)),
            "clipped_values": clipped_total,
            "mujoco_verified": verifier is not None,
            "mujoco_stability_pass_pct": float(100.0 * np.mean(mj_rest_pass)) if mj_rest_pass else None,
            "mujoco_raw_pass_pct": float(100.0 * np.mean(mj_pass)) if mj_pass else None,
            "mujoco_pose_drift_mm": float(1000.0 * np.mean(mj_drifts)) if mj_drifts else None,
        })

    result = {"benchmark": "bench6_tokenizer_rate_distortion", "n_worlds": len(worlds), "bitwidths": bit_rows}
    (out_path / "bench6_tokenizer.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v02")
    args = parser.parse_args()
    run(args.out_dir)


if __name__ == "__main__":
    main()
