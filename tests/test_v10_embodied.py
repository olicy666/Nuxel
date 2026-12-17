"""Unit tests for the Nuxel v1.0 7-DoF Franka Panda embodied suite."""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
import numpy as np
import pytest

from nuxel.embodied.franka import FRANKA_HOME_QPOS, compile_world_with_franka, topdown_rotmat
from nuxel.embodied.tasks import (
    EMBODIED_TASKS,
    perturb_world_vlm_noise,
    run_embodied_episode,
    sample_embodied_scene,
)

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


def test_franka_xml_compilation_for_all_tasks():
    for task in EMBODIED_TASKS:
        w, meta = sample_embodied_scene(task, seed=0)
        xml = compile_world_with_franka(w, body_colors=meta.get("body_colors"))
        root = ET.fromstring(xml)
        assert root.tag == "mujoco"
        jnames = {el.get("name") for el in root.iter("joint")}
        for idx in range(1, 8):
            assert f"panda_joint{idx}" in jnames
        assert "panda_finger_joint1" in jnames
        assert "panda_finger_joint2" in jnames
        # Ensure hand body has real solid collision (no ghosting!)
        hand_geom = next(el for el in root.iter("geom") if el.get("name") == "panda_hand_body")
        assert hand_geom.get("contype", "1") != "0"


def test_vlm_noise_perturbation_matches_4b_scale():
    w, _ = sample_embodied_scene("anti_collapse_stack", seed=0)
    pw = perturb_world_vlm_noise(w, seed=0)
    pos_diffs = [
        float(np.linalg.norm(pw.get_body(b.id).nuxels[0].pos - b.nuxels[0].pos))
        for b in w.bodies if b.regime != "fixed"
    ]
    assert all(0.0 < d < 0.025 for d in pos_diffs)
    R0 = topdown_rotmat(0.0)
    assert np.allclose(R0 @ R0.T, np.eye(3), atol=1e-9)
    assert len(FRANKA_HOME_QPOS) == 7


@pytest.mark.skipif(not HAS_MUJOCO, reason="requires optional mujoco")
def test_live_mujoco_hollow_and_drawer_nuxel_pass():
    res_h = run_embodied_episode("hollow_fragile_grasp", "nuxel_closedloop", seed=0)
    assert res_h["metrics"]["success"] is True
    assert len(res_h["metrics"]["crush_events"]) == 0

    res_d = run_embodied_episode("articulated_drawer_open", "nuxel_closedloop", seed=0)
    assert res_d["metrics"]["success"] is True
    assert res_d["metrics"]["travel_m"] >= 0.12
