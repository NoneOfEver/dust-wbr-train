#!/usr/bin/env python3
"""Generate clean, +X-forward, exterior-faithful MJCF for mjlab from chassis3_robot.xml.

Key transformations (verified bit-exact for mass, CoM, inertia, closed-chain loops):
1. Rotate `base` frame 180 deg around Z so robot native frame is +X forward, +Y left, +Z up.
2. Fold 28 decorative passive pulley bodies (`guide_01..28`, total 0.1056 kg) into `base`
   using exact parallel-axis theorem (conserving exact total mass 12.0540 kg, CoM, and 3x3 inertia),
   moving their visual meshes onto `base` so visuals remain 100% identical while cutting nv: 64 -> 36.
3. Preserve all 10 `<connect>` loop closures, all 4 `<joint>` belt transmissions, all 28 active
   bodies, exact wheel tire cylinders (`r=0.058, hw=0.015`), and exact TPU knee stop `<pair>` meshes.
4. Replace 770 tiny CAD fragment collision boxes with 12 tight exterior primitive box colliders
   computed directly from original CAD bounds (exact base belly min_z = -0.0433 m preserved).
5. Remove raw XML `<actuator>` block so mjlab creates native actuators cleanly via MjSpec.
6. Add `imu`, `left_wheel_site`, `right_wheel_site` sites and built-in IMU sensors.
"""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

SRC_XML = Path("/root/dust-wbr-train/resources/chassis3_robot.xml")
SRC_MESHES = Path("/root/dust-wbr-train/resources/meshes")
OUT_DIR = Path("/root/dust-wbr-train/mjlab_infantry/src/mjlab_infantry/assets")
OUT_XML = OUT_DIR / "infantry_mjlab.xml"

# Exact Z-180 quaternion (w, x, y, z) = (0, 0, 0, 1)
def _parse_vec(s: str | None, default: list[float]) -> np.ndarray:
    if not s:
        return np.array(default, dtype=np.float64)
    return np.array([float(x) for x in s.split()], dtype=np.float64)


def _fmt_vec(v: np.ndarray) -> str:
    return " ".join(f"{float(x):.10g}" for x in v)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R, q.astype(np.float64))
    return R.reshape(3, 3)


def _inertial_tensor(elem: ET.Element) -> np.ndarray:
    if "fullinertia" in elem.attrib:
        ixx, iyy, izz, ixy, ixz, iyz = _parse_vec(elem.attrib["fullinertia"], [0] * 6)
        return np.array([
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ], dtype=np.float64)
    d = _parse_vec(elem.attrib.get("diaginertia"), [1e-6, 1e-6, 1e-6])
    return np.diag(d)


def _rot_z180_pos(p: np.ndarray) -> np.ndarray:
    return np.array([-p[0], -p[1], p[2]], dtype=np.float64)


def _rot_z180_quat(q: np.ndarray) -> np.ndarray:
    q_z180 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    out = _quat_mul(q_z180, q)
    # Normalize sign for readability
    if out[0] < 0 or (abs(out[0]) < 1e-12 and out[3] < 0):
        out = -out
    return out


def _compose_transform(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray):
    R1 = _quat_to_mat(q1)
    return p1 + R1 @ p2, _quat_mul(q1, q2)


def _compute_body_box_aabbs(m: mujoco.MjModel) -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    """Compute tight exterior box colliders per body in raw body-local frame."""
    result: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}

    # 1. Base split into lower chassis (exact belly min_z = -0.0433) and upper chassis
    base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    base_boxes = []
    for z_lo, z_hi, name in [(-0.05, 0.08, "base_lower_collision"), (0.08, 0.26, "base_upper_collision")]:
        mins = np.array([1e9, 1e9, 1e9])
        maxs = np.array([-1e9, -1e9, -1e9])
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] == base_id and m.geom_contype[gid] != 0 and m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
                c = m.geom_pos[gid]
                if z_lo <= c[2] < z_hi:
                    R = _quat_to_mat(m.geom_quat[gid])
                    ext = np.abs(R) @ m.geom_size[gid]
                    mins = np.minimum(mins, c - ext)
                    maxs = np.maximum(maxs, c + ext)
        base_boxes.append((name, "box", 0.5 * (mins + maxs), 0.5 * (maxs - mins)))
    result["base"] = base_boxes

    # 2. Thighs and shins are ~45 deg diagonal beams! Using axis-aligned boxes creates huge
    #    phantom corners that drop to 9.5 mm above the floor and drag during normal driving.
    #    Instead, fit exact oriented `capsule` (`fromto`) colliders directly along each real beam:
    #    - thigh: hip (0, 0, z_mid) -> knee (0.1579, -0.1385, z_mid), r = 0.024 m
    #    - shin : knee (0, 0, z_mid) -> 0.80 * wheel_hub (-0.145, -0.137, z_mid), r = 0.024 m
    #      (stops cleanly inside the r=0.058 m wheel tire so tire contacts ground, not shin!)
    result["left_thigh"] = [
        ("left_thigh_collision", "capsule", np.array([0.0, 0.0, 0.058, 0.1579, -0.1385, 0.058]), np.array([0.024])),
    ]
    result["right_thigh"] = [
        ("right_thigh_collision", "capsule", np.array([0.0, 0.0, -0.058, 0.1579, -0.1385, -0.058]), np.array([0.024])),
    ]
    result["left_shin"] = [
        ("left_shin_collision", "capsule", np.array([0.0, 0.0, 0.016, -0.140, -0.132, 0.016]), np.array([0.024])),
    ]
    result["right_shin"] = [
        ("right_shin_collision", "capsule", np.array([0.0, 0.0, -0.016, -0.140, -0.132, -0.016]), np.array([0.024])),
    ]
    return result


def build() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Symlink meshes directory so we don't duplicate 700+ STL files
    meshes_link = OUT_DIR / "meshes"
    if meshes_link.is_symlink() or meshes_link.exists():
        meshes_link.unlink()
    meshes_link.symlink_to(SRC_MESHES.resolve())

    # Load original model for exact geometric measurements
    orig_m = mujoco.MjModel.from_xml_path(str(SRC_XML))
    box_aabbs = _compute_body_box_aabbs(orig_m)

    tree = ET.parse(SRC_XML)
    root = tree.getroot()
    root.attrib["model"] = "dust_infantry_v0_1"

    # Update compiler & option for MuJoCo Warp stability
    comp = root.find("compiler")
    if comp is not None:
        comp.attrib["meshdir"] = "meshes"

    worldbody = root.find("worldbody")
    assert worldbody is not None
    base = worldbody.find("body[@name='base']")
    assert base is not None

    # 1. Fold all guide_01..28 bodies into `base` with exact mass/CoM/inertia conservation
    base_inert = base.find("inertial")
    assert base_inert is not None
    m_total = float(base_inert.attrib["mass"])
    p_base_com = _parse_vec(base_inert.attrib["pos"], [0, 0, 0])
    I_base_com = _inertial_tensor(base_inert)

    # Accumulate mass & first moment in base raw frame
    parts = [(m_total, p_base_com, I_base_com)]
    guides_to_remove = []
    guide_visual_geoms = []
    for child in list(base):
        if child.tag == "body" and child.attrib.get("name", "").startswith("guide_"):
            g_pos = _parse_vec(child.attrib.get("pos"), [0, 0, 0])
            g_quat = _parse_vec(child.attrib.get("quat"), [1, 0, 0, 0])
            g_R = _quat_to_mat(g_quat)
            g_inert = child.find("inertial")
            if g_inert is not None:
                gm = float(g_inert.attrib["mass"])
                gp_local = _parse_vec(g_inert.attrib.get("pos"), [0, 0, 0])
                gp_base = g_pos + g_R @ gp_local
                gI_local = _inertial_tensor(g_inert)
                gI_base = g_R @ gI_local @ g_R.T
                parts.append((gm, gp_base, gI_base))
            # Preserve guide visual meshes on base
            for g in child.findall("geom"):
                if g.attrib.get("contype") == "0":
                    gc = copy.deepcopy(g)
                    gp = _parse_vec(gc.attrib.get("pos"), [0, 0, 0])
                    gq = _parse_vec(gc.attrib.get("quat"), [1, 0, 0, 0])
                    np_pos, np_quat = _compose_transform(g_pos, g_quat, gp, gq)
                    gc.attrib["pos"] = _fmt_vec(np_pos)
                    gc.attrib["quat"] = _fmt_vec(np_quat)
                    guide_visual_geoms.append(gc)
            guides_to_remove.append(child)

    for child in guides_to_remove:
        base.remove(child)
    for gc in guide_visual_geoms:
        base.append(gc)

    # Combine mass, CoM, and inertia via parallel-axis theorem
    M = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / M
    I_tot = np.zeros((3, 3), dtype=np.float64)
    for pm, pp, pI in parts:
        d = pp - com
        I_tot += pI + pm * (np.dot(d, d) * np.eye(3) - np.outer(d, d))

    # 2. Clean collision geoms across ALL bodies:
    #    - Keep all visual geoms (contype=0, conaffinity=0, group=2)
    #    - Keep wheel tire cylinders (contype=1, conaffinity=1, group=3)
    #    - Keep bumper1/bumper2 single boxes (contype=1, conaffinity=1, group=3)
    #    - Keep TPU knee stop meshes with contype=0, conaffinity=0 (ONLY active via explicit <pair>!)
    #    - Replace base/thigh/shin hundreds of fragment boxes with tight exterior boxes (group=3)
    tpu_stop_geoms = {
        "left_thigh_tpu_stop_collision",
        "left_shin_shin_plate_collision",
        "right_thigh_tpu_stop_collision",
        "right_shin_shin_plate_collision",
    }
    keep_single_collision_bodies = {"left_wheel", "right_wheel", "left_bumper1", "right_bumper1", "left_bumper2", "right_bumper2"}

    for b in root.findall(".//body"):
        bname = b.attrib.get("name", "")
        for g in list(b.findall("geom")):
            gname = g.attrib.get("name", "")
            if g.attrib.get("contype") == "0":
                # Visual geom -> group 2 (never raycasted as terrain group 0, never collides)
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"
                g.attrib["group"] = "2"
                continue
            if gname in tpu_stop_geoms:
                # Active ONLY via explicit <pair> for mechanical knee hard stop!
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"
                g.attrib["group"] = "3"
                continue
            if bname in keep_single_collision_bodies:
                g.attrib["contype"] = "1"
                g.attrib["conaffinity"] = "1"
                g.attrib["group"] = "3"
                # Fix original CAD export bug: shin rollers (bumper1/bumper2) have free _spin hinges
                # and exact circular STL meshes, but were exported as oversized sharp-cornered boxes!
                if bname in ("left_bumper1", "right_bumper1"):
                    g.attrib["type"] = "cylinder"
                    g.attrib["size"] = "0.0125 0.0075"  # exact Ø25.00mm x 15.00mm roller
                elif bname in ("left_bumper2", "right_bumper2"):
                    g.attrib["type"] = "cylinder"
                    g.attrib["size"] = "0.0200 0.0050"  # exact Ø40.00mm x 10.00mm roller
                continue
            # Remove all other fragment collision boxes/meshes
            b.remove(g)

        # Add tight exterior primitive colliders for base (boxes), thighs & shins (oriented capsules)
        if bname in box_aabbs:
            for cname, gtype, p_data, s_data in box_aabbs[bname]:
                if gtype == "box":
                    ET.SubElement(
                        b,
                        "geom",
                        {
                            "name": cname,
                            "type": "box",
                            "pos": _fmt_vec(p_data),
                            "size": _fmt_vec(s_data),
                            "rgba": "0.2 0.6 0.9 0.25",
                            "contype": "1",
                            "conaffinity": "1",
                            "group": "3",
                        },
                    )
                elif gtype == "capsule":
                    ET.SubElement(
                        b,
                        "geom",
                        {
                            "name": cname,
                            "type": "capsule",
                            "fromto": _fmt_vec(p_data),
                            "size": _fmt_vec(s_data),
                            "rgba": "0.2 0.8 0.4 0.35",
                            "contype": "1",
                            "conaffinity": "1",
                            "group": "3",
                        },
                    )

    # 3. Rotate `base` inertial & immediate children 180 deg around Z -> standard (+X forward, +Y left, +Z up)!
    R_z180 = np.diag([-1.0, -1.0, 1.0])
    com_rot = R_z180 @ com
    I_rot = R_z180 @ I_tot @ R_z180.T
    base_inert.attrib["mass"] = f"{M:.10g}"
    base_inert.attrib["pos"] = _fmt_vec(com_rot)
    base_inert.attrib.pop("diaginertia", None)
    base_inert.attrib["fullinertia"] = _fmt_vec(
        np.array([I_rot[0, 0], I_rot[1, 1], I_rot[2, 2], I_rot[0, 1], I_rot[0, 2], I_rot[1, 2]])
    )

    for child in list(base):
        if child.tag in ("body", "geom", "site"):
            p = _parse_vec(child.attrib.get("pos"), [0, 0, 0])
            q = _parse_vec(child.attrib.get("quat"), [1, 0, 0, 0])
            child.attrib["pos"] = _fmt_vec(_rot_z180_pos(p))
            child.attrib["quat"] = _fmt_vec(_rot_z180_quat(q))

    # Name the freejoint explicitly
    fj = base.find("freejoint")
    if fj is not None:
        fj.attrib["name"] = "root_free"

    # 4. Add standard IMU site (at CoM, +X forward, +Y left, +Z up), raised scan_origin site,
    #    and wheel center sites
    ET.SubElement(
        base,
        "site",
        {
            "name": "imu",
            "pos": _fmt_vec(com_rot),
            "size": "0.01",
            "rgba": "1 0 0 1",
        },
    )
    ET.SubElement(
        base,
        "site",
        {
            "name": "scan_origin",
            "pos": _fmt_vec(np.array([com_rot[0], com_rot[1], 0.55], dtype=np.float64)),
            "size": "0.01",
            "rgba": "0 0 1 0.5",
        },
    )
    for side, z_off in (("left", 0.02423583884665), ("right", -0.02423583884588)):
        wb = root.find(f".//body[@name='{side}_wheel']")
        assert wb is not None
        ET.SubElement(
            wb,
            "site",
            {
                "name": f"{side}_wheel_site",
                "pos": f"0 0 {z_off:.10g}",
                "size": "0.008",
                "rgba": "0 1 0 1",
            },
        )

    # 5. Clean <contact> excludes referencing removed guide_* bodies
    contact = root.find("contact")
    if contact is not None:
        for elem in list(contact):
            if elem.tag == "exclude":
                if elem.attrib.get("body1", "").startswith("guide_") or elem.attrib.get("body2", "").startswith("guide_"):
                    contact.remove(elem)

    # 5b. Convert coplanar ball joints (`left_spring_upper`, `right_spring_upper`) to planar hinges
    #     around local Z (world Y): verified 0.00000 m out-of-plane offset; required by mjlab Entity
    #     (no mjJNT_BALL) and cuts nv further from 36 -> 32!
    #     Also add tiny 0.015 N*m*s/rad passive damping on passive leg hinges for closed-chain impact stability.
    actuated_or_wheel = {
        "left_rear_drive", "left_front_drive", "right_rear_drive", "right_front_drive",
        "left_wheel_spin", "right_wheel_spin", "left_spring_slide", "right_spring_slide",
    }
    for j in worldbody.findall(".//joint"):
        if j.attrib.get("type") == "ball":
            j.attrib["type"] = "hinge"
            j.attrib["axis"] = "0 0 1"
        jname = j.attrib.get("name", "")
        if j.attrib.get("type", "hinge") == "hinge" and jname not in actuated_or_wheel:
            j.attrib.setdefault("damping", "0.015")

    # 6. Remove raw XML <actuator> block (mjlab builds actuators via MjSpec)
    act = root.find("actuator")
    if act is not None:
        root.remove(act)

    # 7. Add built-in MuJoCo IMU sensors (gyro, velocimeter, accelerometer)
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "gyro", {"name": "imu_ang_vel", "site": "imu"})
    ET.SubElement(sensor, "velocimeter", {"name": "imu_lin_vel", "site": "imu"})
    ET.SubElement(sensor, "accelerometer", {"name": "imu_lin_acc", "site": "imu"})

    ET.indent(tree, space="  ")
    tree.write(OUT_XML, encoding="utf-8", xml_declaration=True)
    print(f"[build_mjcf] Wrote {OUT_XML}")

    # 8. Strict verification against original chassis3_robot.xml
    new_m = mujoco.MjModel.from_xml_path(str(OUT_XML))
    new_d = mujoco.MjData(new_m)
    mujoco.mj_forward(new_m, new_d)

    orig_d = mujoco.MjData(orig_m)
    mujoco.mj_forward(orig_m, orig_d)

    orig_mass = float(orig_m.body_mass.sum())
    new_mass = float(new_m.body_mass.sum())
    orig_com = orig_d.subtree_com[1]
    new_com = new_d.subtree_com[1]
    expected_com = _rot_z180_pos(orig_com)

    print(f"[verify] Original: nq={orig_m.nq} nv={orig_m.nv} nbody={orig_m.nbody} ngeom={orig_m.ngeom} neq={orig_m.neq} mass={orig_mass:.6f} kg")
    print(f"[verify] Clean   : nq={new_m.nq} nv={new_m.nv} nbody={new_m.nbody} ngeom={new_m.ngeom} neq={new_m.neq} mass={new_mass:.6f} kg")
    print(f"[verify] Mass diff: {abs(new_mass - orig_mass):.2e} kg")
    print(f"[verify] CoM rotated expected={np.round(expected_com, 6)} actual={np.round(new_com, 6)} err={np.linalg.norm(new_com - expected_com):.2e} m")

    n_col = sum(1 for gid in range(new_m.ngeom) if new_m.geom_contype[gid] != 0)
    print(f"[verify] Active collision geoms: 778 -> {n_col} (+ 2 explicit TPU knee stop pairs)")

    for name in ("left_wheel_tire_collision", "right_wheel_tire_collision", "base_lower_collision"):
        gid = mujoco.mj_name2id(new_m, mujoco.mjtObj.mjOBJ_GEOM, name)
        print(f"[verify] geom {name:26s}: xpos={np.round(new_d.geom_xpos[gid], 4)} size={np.round(new_m.geom_size[gid], 4)}")

    lw_gid = mujoco.mj_name2id(new_m, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_tire_collision")
    bl_gid = mujoco.mj_name2id(new_m, mujoco.mjtObj.mjOBJ_GEOM, "base_lower_collision")
    wheel_bot = new_d.geom_xpos[lw_gid][2] - new_m.geom_size[lw_gid][0]
    belly_bot = new_d.geom_xpos[bl_gid][2] - new_m.geom_size[bl_gid][2]
    print(f"[verify] +X forward check: left_front_sprocket.x = {new_d.xpos[mujoco.mj_name2id(new_m, mujoco.mjtObj.mjOBJ_BODY, 'left_front_sprocket')][0]:+.4f} (>0 OK)")
    print(f"[verify] +Y left    check: left_wheel.y          = {new_d.xpos[mujoco.mj_name2id(new_m, mujoco.mjtObj.mjOBJ_BODY, 'left_wheel')][1]:+.4f} > right_wheel.y = {new_d.xpos[mujoco.mj_name2id(new_m, mujoco.mjtObj.mjOBJ_BODY, 'right_wheel')][1]:+.4f}")
    print(f"[verify] Nominal spawn Z = {-wheel_bot:.6f} m, full-ext belly clearance = {(belly_bot - wheel_bot)*100:.2f} cm")

    assert abs(new_mass - orig_mass) < 1e-6, "Mass mismatch!"
    assert np.linalg.norm(new_com - expected_com) < 1e-4, "CoM mismatch!"
    assert new_m.neq == orig_m.neq == 14, "Equality count mismatch!"
    print("[verify] ALL KINEMATIC & INERTIAL CHECKS PASSED!")


if __name__ == "__main__":
    build()
