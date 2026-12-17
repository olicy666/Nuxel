"""Command-line interface for Nuxel v1.0 (`nuxel demo | convert | inspect | playground`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .bridges.mesh_bridge import export_to_mesh, from_mesh
from .bridges.urdf_bridge import compile_to_urdf, load_from_urdf
from .sdk import DEMO_SCENES, demo_world, format_world, parse, simulate_world


def _load_any_world(path: Path, codec: str = "auto"):
    import xml.etree.ElementTree as ET
    ext = path.suffix.lower()
    if ext in (".urdf", ".xml"):
        raw = path.read_text(encoding="utf-8")
        tag = ET.fromstring(raw).tag
        if tag == "robot":
            return load_from_urdf(raw)
        raise ValueError(f"Unsupported XML root <{tag}> in {path}; expected URDF <robot> (MJCF import is not supported).")
    if ext in (".glb", ".gltf", ".obj", ".stl", ".ply"):
        return from_mesh(path)
    return parse(path.read_text(encoding="utf-8"), codec=codec, strict=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nuxel", description="Nuxel v1.0 Physical AI 3D World Representation CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Print, export, or simulate a built-in Nuxel demo world")
    p_demo.add_argument("--scene", choices=DEMO_SCENES, default="stack")
    p_demo.add_argument("--codec", default="full_decimal_anchored")
    p_demo.add_argument("--sim", action="store_true", help="Run MuJoCo rollout verification")
    p_demo.add_argument("--export-glb", type=Path, default=None)
    p_demo.add_argument("--export-urdf", type=Path, default=None)
    p_demo.add_argument("--export-mjcf", type=Path, default=None)

    p_conv = sub.add_parser("convert", help="Convert between Nuxel tokens, NuxIR, MJCF, URDF, GLB/OBJ, and Blender")
    p_conv.add_argument("input", type=Path, help="Input file (.nuxel, .txt, .yaml, .json, .urdf, .glb, .obj, .stl)")
    p_conv.add_argument("--from-codec", default="auto", help="Explicit input codec (required for opaque_8bit/opaque_10bit)")
    p_conv.add_argument("--to", required=True, choices=("tokens", "full_decimal", "compact_json", "yaml", "json", "mjcf", "urdf", "glb", "obj", "stl", "blender"))
    p_conv.add_argument("-o", "--output", type=Path, required=True)

    p_insp = sub.add_parser("inspect", help="Inspect geometry, material beliefs, joints, and contact diagnostics")
    p_insp.add_argument("input", type=Path)
    p_insp.add_argument("--from-codec", default="auto", help="Explicit input codec (required for opaque_8bit/opaque_10bit)")

    p_play = sub.add_parser("playground", help="Launch interactive Gradio Web Playground")
    p_play.add_argument("--host", default="127.0.0.1")
    p_play.add_argument("--port", type=int, default=7860)
    p_play.add_argument("--share", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "demo":
        w = demo_world(args.scene)
        print(f"=== Nuxel Demo Scene: {args.scene} ({len(w.bodies)} bodies, {w.primitive_count()} nuxels) ===")
        print(format_world(w, codec=args.codec))
        if args.export_glb:
            export_to_mesh(w, args.export_glb)
            print(f"[Exported GLB] {args.export_glb}")
        if args.export_urdf:
            args.export_urdf.write_text(compile_to_urdf(w), encoding="utf-8")
            print(f"[Exported URDF] {args.export_urdf}")
        if args.export_mjcf:
            args.export_mjcf.write_text(w.to_mjcf(), encoding="utf-8")
            print(f"[Exported MJCF] {args.export_mjcf}")
        if args.sim:
            res = simulate_world(w, duration_s=0.4)
            print(json.dumps({k: res[k] for k in ("passed", "rest_stable", "max_contact_force_n", "max_penetration_m", "diagnostics_text")}, indent=2))
        return 0

    if args.cmd == "convert":
        w = _load_any_world(args.input, codec=args.from_codec)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tgt = args.to
        if tgt == "tokens":
            args.output.write_text(format_world(w, codec="full_decimal_anchored"), encoding="utf-8")
        elif tgt in ("full_decimal", "compact_json"):
            args.output.write_text(format_world(w, codec=tgt), encoding="utf-8")
        elif tgt in ("yaml", "json"):
            args.output.write_text(w.to_nuxir(tgt), encoding="utf-8")
        elif tgt == "mjcf":
            args.output.write_text(w.to_mjcf(), encoding="utf-8")
        elif tgt == "urdf":
            args.output.write_text(compile_to_urdf(w), encoding="utf-8")
        elif tgt == "blender":
            args.output.write_text(w.to_blender_script(), encoding="utf-8")
        elif tgt in ("glb", "obj", "stl"):
            export_to_mesh(w, args.output)
        print(f"[Converted] {args.input} -> {args.output} ({tgt})")
        return 0

    if args.cmd == "inspect":
        w = _load_any_world(args.input, codec=args.from_codec)
        diag = w.compute_diagnostics()
        summary = {
            "gravity_mps2": list(w.field.gravity_mps2),
            "n_bodies": len(w.bodies),
            "n_nuxels": w.primitive_count(),
            "n_interactions": len(w.interactions),
            "bodies": [
                {
                    "id": b.id,
                    "regime": b.regime,
                    "n_nuxels": len(b.nuxels),
                    "hollow": any(p.sign < 0 for p in b.nuxels),
                    "mass_kg": round(b.total_mass_belief().mean, 3),
                    "com_world": [round(float(x), 4) for x in b.com_world()],
                }
                for b in w.bodies
            ],
            "diagnostics": diag,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "playground":
        from .playground import launch_playground
        launch_playground(server_name=args.host, server_port=args.port, share=args.share)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
