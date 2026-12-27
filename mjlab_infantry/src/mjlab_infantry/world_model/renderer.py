"""Studio-grade MuJoCo OffscreenRenderer with SuperMimic Translucent Blue Ghost overlay.

Builds a clean, high-contrast studio MuJoCo scene containing:
  - 1 solid Dust Infantry robot (sleek white/silver chassis + dark charcoal tires)
  - K collision-free translucent glowing-blue ghost robots (SuperMimic aesthetic!)
    rendered natively in the same MuJoCo 3D scene via pure `mj_kinematics` (zero physics cost).

Supports dynamic per-ghost opacity for:
  - Future Imagination Trail (3-5 fading blue ghosts predicting +0.1s .. +0.5s ahead)
  - 1:1 Closed-Loop World-Model Overlay (solid real physics vs pure neural world-model ghost)
  - Multi-stage Training Evolution comparison
"""

from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw" if os.environ.get("DISPLAY") else "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..robot_cfg import DUST_LEG_ACT_JOINTS, DUST_WHEEL_JOINTS, INFANTRY_XML
from .state import PASSIVE_JOINT_NAMES


def _build_studio_scene_xml(num_ghosts: int = 5) -> tuple[str, Path]:
    """Assemble a clean studio MJCF string with 1 solid robot + `num_ghosts` translucent blue ghosts."""
    src_tree = ET.parse(INFANTRY_XML)
    src_root = src_tree.getroot()
    mesh_dir = (INFANTRY_XML.parent / "meshes").resolve()

    root = ET.Element("mujoco", model="supermimic_infantry_studio")
    ET.SubElement(
        root,
        "compiler",
        angle="radian",
        meshdir=str(mesh_dir),
        balanceinertia="true",
        boundmass="1e-6",
        boundinertia="1e-12",
    )
    ET.SubElement(root, "option", timestep="0.002")

    # Studio visual settings (crisp shadows, soft fog, high-res offscreen framebuffer)
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1920", offheight="1080", fovy="42")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(
        visual,
        "headlight",
        diffuse="0.72 0.74 0.78",
        ambient="0.38 0.40 0.44",
        specular="0.30 0.32 0.36",
    )
    ET.SubElement(visual, "rgba", haze="0.0 0.0 0.0 1.0")
    ET.SubElement(visual, "map", fogstart="22.0", fogend="55.0", shadowclip="2.0")

    # Assets: copy all robot meshes + classic MuJoCo black sky & high-contrast checkerboard floor
    asset = ET.SubElement(root, "asset")
    src_asset = src_root.find("asset")
    if src_asset is not None:
        for child in src_asset:
            asset.append(copy.deepcopy(child))

    ET.SubElement(
        asset,
        "texture",
        name="studio_sky",
        type="skybox",
        builtin="gradient",
        rgb1="0.0 0.0 0.0",
        rgb2="0.0 0.0 0.0",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "texture",
        name="studio_grid_tex",
        type="2d",
        builtin="checker",
        rgb1="0.22 0.32 0.42",
        rgb2="0.10 0.15 0.21",
        mark="edge",
        markrgb="0.45 0.55 0.65",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="studio_floor_mat",
        texture="studio_grid_tex",
        texuniform="true",
        texrepeat="2.0 2.0",
        reflectance="0.06",
        specular="0.25",
        shininess="0.30",
    )

    # Solid robot materials (SuperMimic crisp white chassis + dark mechanical accents + rubber tires)
    ET.SubElement(
        asset,
        "material",
        name="solid_chassis",
        rgba="0.91 0.93 0.96 1.0",
        specular="0.45",
        shininess="0.45",
    )
    ET.SubElement(
        asset,
        "material",
        name="solid_leg",
        rgba="0.32 0.36 0.42 1.0",
        specular="0.55",
        shininess="0.55",
    )
    ET.SubElement(
        asset,
        "material",
        name="solid_tire",
        rgba="0.11 0.12 0.14 1.0",
        specular="0.15",
        shininess="0.15",
    )
    ET.SubElement(
        asset,
        "material",
        name="solid_accent",
        rgba="0.16 0.18 0.22 1.0",
        specular="0.60",
        shininess="0.65",
    )

    # Translucent electric-blue ghost materials (one per ghost slot so alpha can be tuned per ghost!)
    for g in range(num_ghosts):
        ET.SubElement(
            asset,
            "material",
            name=f"ghost_mat_{g}",
            rgba="0.06 0.54 1.0 0.28",
            emission="0.26",
            specular="0.50",
            shininess="0.55",
        )

    worldbody = ET.SubElement(root, "worldbody")
    # Studio 3-point lighting
    ET.SubElement(
        worldbody,
        "light",
        name="key_light",
        pos="2.5 -2.5 5.0",
        dir="-0.4 0.4 -1.0",
        diffuse="0.82 0.84 0.88",
        specular="0.35 0.35 0.38",
        directional="true",
        castshadow="true",
    )
    ET.SubElement(
        worldbody,
        "light",
        name="fill_light",
        pos="-3.0 3.0 4.0",
        dir="0.5 -0.5 -1.0",
        diffuse="0.32 0.36 0.42",
        specular="0.10 0.12 0.15",
        directional="true",
        castshadow="false",
    )
    ET.SubElement(
        worldbody,
        "geom",
        name="studio_floor",
        type="plane",
        size="50 50 0.1",
        material="studio_floor_mat",
        contype="0",
        conaffinity="0",
        group="0",
    )

    src_world = src_root.find("worldbody")
    assert src_world is not None
    src_base = src_world.find("body")
    assert src_base is not None

    def _clone_robot_body(prefix: str, is_ghost: bool, ghost_idx: int = -1) -> ET.Element:
        b = copy.deepcopy(src_base)
        for elem in b.iter():
            tag = elem.tag
            if tag == "body" and "name" in elem.attrib:
                elem.attrib["name"] = f"{prefix}{elem.attrib['name']}"
            elif tag in ("joint", "freejoint") and "name" in elem.attrib:
                elem.attrib["name"] = f"{prefix}{elem.attrib['name']}"
            elif tag == "site":
                if "name" in elem.attrib:
                    elem.attrib["name"] = f"{prefix}{elem.attrib['name']}"
                # Hide debug closure sites in promo render
                elem.attrib["rgba"] = "0 0 0 0"
                elem.attrib["group"] = "4"
            elif tag == "geom":
                orig_name = elem.attrib.get("name", "")
                if orig_name:
                    elem.attrib["name"] = f"{prefix}{orig_name}"
                # Render-only model: disable all collision
                elem.attrib["contype"] = "0"
                elem.attrib["conaffinity"] = "0"

                grp = elem.attrib.get("group", "0")
                if grp == "3" or orig_name.endswith("_collision"):
                    # Keep collision geoms hidden (group 3 not rendered)
                    elem.attrib["rgba"] = "0 0 0 0"
                    elem.attrib["group"] = "3"
                else:
                    elem.attrib["group"] = "2"
                    elem.attrib.pop("rgba", None)
                    if is_ghost:
                        elem.attrib["material"] = f"ghost_mat_{ghost_idx}"
                    else:
                        if "wheel_tire" in orig_name:
                            elem.attrib["material"] = "solid_tire"
                        elif any(k in orig_name for k in ("thigh", "shin", "first", "second", "third", "fourth")):
                            elem.attrib["material"] = "solid_leg"
                        elif any(k in orig_name for k in ("sprocket", "spring", "bumper", "guide")):
                            elem.attrib["material"] = "solid_accent"
                        else:
                            elem.attrib["material"] = "solid_chassis"
        return b

    # Add solid robot (prefix "real_")
    worldbody.append(_clone_robot_body("real_", is_ghost=False))
    # Add K translucent blue ghost robots (prefix "ghost{k}_")
    for k in range(num_ghosts):
        worldbody.append(_clone_robot_body(f"ghost{k}_", is_ghost=True, ghost_idx=k))

    xml_str = ET.tostring(root, encoding="unicode")
    return xml_str, mesh_dir


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _load_regular_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


class SuperMimicGhostRenderer:
    """High-contrast MuJoCo studio renderer with 1 solid robot + K translucent blue ghosts."""

    def __init__(
        self,
        num_ghosts: int = 5,
        width: int = 1280,
        height: int = 720,
    ):
        self.num_ghosts = num_ghosts
        self.width = width
        self.height = height

        xml_str, _ = _build_studio_scene_xml(num_ghosts=num_ghosts)
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)

        # Render only groups 0 (floor) and 2 (visual meshes)
        self.scene_opt = mujoco.MjvOption()
        self.scene_opt.geomgroup[:] = 0
        self.scene_opt.geomgroup[0] = 1
        self.scene_opt.geomgroup[2] = 1
        self.scene_opt.sitegroup[:] = 0

        # Cache qpos addresses for solid robot and every ghost slot
        self._real_map = self._index_robot_qpos("real_")
        self._ghost_maps = [self._index_robot_qpos(f"ghost{k}_") for k in range(num_ghosts)]
        self._ghost_mat_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, f"ghost_mat_{k}")
            for k in range(num_ghosts)
        ]

        # Hide all ghosts initially
        for k in range(num_ghosts):
            self.hide_ghost(k)

        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = 2.0
        self.camera.elevation = -18.0
        self.camera.azimuth = 132.0
        self.camera.lookat[:] = [0.0, 0.0, 0.22]
        self._smooth_lookat: np.ndarray | None = None

    def _index_robot_qpos(self, prefix: str) -> dict[str, int | list[int]]:
        root_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root_free")
        leg_adrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{name}")])
            for name in DUST_LEG_ACT_JOINTS
        ]
        wheel_adrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{name}")])
            for name in DUST_WHEEL_JOINTS
        ]
        passive_adrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{name}")])
            for name in PASSIVE_JOINT_NAMES
        ]
        return {
            "root": int(self.model.jnt_qposadr[root_jid]),
            "leg": leg_adrs,
            "wheel": wheel_adrs,
            "passive": passive_adrs,
        }

    def _set_robot_pose(
        self,
        qmap: dict[str, int | list[int]],
        root_pos: np.ndarray,
        root_quat: np.ndarray,
        leg_q: np.ndarray,
        wheel_q: np.ndarray,
        passive_q: np.ndarray,
    ) -> None:
        r0 = int(qmap["root"])  # type: ignore[arg-type]
        self.data.qpos[r0 : r0 + 3] = root_pos
        self.data.qpos[r0 + 3 : r0 + 7] = root_quat
        for adr, val in zip(qmap["leg"], leg_q):  # type: ignore[arg-type]
            self.data.qpos[adr] = float(val)
        for adr, val in zip(qmap["wheel"], wheel_q):  # type: ignore[arg-type]
            self.data.qpos[adr] = float(val)
        for adr, val in zip(qmap["passive"], passive_q):  # type: ignore[arg-type]
            self.data.qpos[adr] = float(val)

    def set_real_pose(
        self,
        root_pos: np.ndarray,
        root_quat: np.ndarray,
        leg_q: np.ndarray,
        wheel_q: np.ndarray,
        passive_q: np.ndarray,
    ) -> None:
        self._set_robot_pose(self._real_map, root_pos, root_quat, leg_q, wheel_q, passive_q)

    def set_ghost_pose(
        self,
        ghost_idx: int,
        root_pos: np.ndarray,
        root_quat: np.ndarray,
        leg_q: np.ndarray,
        wheel_q: np.ndarray,
        passive_q: np.ndarray,
        alpha: float = 0.36,
        rgb: tuple[float, float, float] = (0.06, 0.56, 1.0),
    ) -> None:
        self._set_robot_pose(
            self._ghost_maps[ghost_idx], root_pos, root_quat, leg_q, wheel_q, passive_q
        )
        mid = self._ghost_mat_ids[ghost_idx]
        self.model.mat_rgba[mid, 0] = rgb[0]
        self.model.mat_rgba[mid, 1] = rgb[1]
        self.model.mat_rgba[mid, 2] = rgb[2]
        self.model.mat_rgba[mid, 3] = float(alpha)

    def hide_ghost(self, ghost_idx: int) -> None:
        r0 = int(self._ghost_maps[ghost_idx]["root"])  # type: ignore[arg-type]
        self.data.qpos[r0 : r0 + 3] = [0.0, 0.0, -50.0]
        self.data.qpos[r0 + 3 : r0 + 7] = [1.0, 0.0, 0.0, 0.0]
        self.model.mat_rgba[self._ghost_mat_ids[ghost_idx], 3] = 0.0

    def update_camera(
        self,
        target_pos: np.ndarray,
        *,
        distance: float = 2.05,
        elevation: float = -18.0,
        azimuth: float = 132.0,
        smooth: float = 0.14,
    ) -> None:
        t = np.array([target_pos[0], target_pos[1], 0.24], dtype=np.float64)
        if self._smooth_lookat is None:
            self._smooth_lookat = t.copy()
        else:
            self._smooth_lookat = (1.0 - smooth) * self._smooth_lookat + smooth * t
        self.camera.lookat[:] = self._smooth_lookat
        self.camera.distance = distance
        self.camera.elevation = elevation
        self.camera.azimuth = azimuth

    def reset_camera(self) -> None:
        self._smooth_lookat = None

    def render_frame(self) -> np.ndarray:
        """Run fast pure kinematics and render an RGB frame [H, W, 3] uint8."""
        mujoco.mj_kinematics(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.scene_opt)
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


def draw_promo_hud(
    frame: np.ndarray,
    *,
    title: str,
    subtitle: str,
    badge_right: str = "",
    footer_left: str = "",
    footer_right: str = "",
    legend: bool = True,
) -> np.ndarray:
    """Overlay crisp, modern semi-transparent HUD tailored for compute-platform promo videos."""
    img = Image.fromarray(frame).convert("RGBA")
    W, H = img.size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_title = _load_font(max(18, int(H * 0.030)))
    f_sub = _load_regular_font(max(13, int(H * 0.020)))
    f_badge = _load_font(max(13, int(H * 0.020)))
    f_foot = _load_regular_font(max(13, int(H * 0.019)))

    # Top sleek translucent bar
    top_h = int(H * 0.105)
    draw.rectangle([0, 0, W, top_h], fill=(12, 18, 28, 195))
    draw.rectangle([0, top_h - 2, W, top_h], fill=(20, 148, 255, 220))

    pad_x = int(W * 0.018)
    draw.text((pad_x, int(top_h * 0.14)), title, fill=(245, 249, 255, 255), font=f_title)
    draw.text((pad_x, int(top_h * 0.56)), subtitle, fill=(165, 205, 245, 255), font=f_sub)

    # Right pill badge
    if badge_right:
        bb = draw.textbbox((0, 0), badge_right, font=f_badge)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        bx2 = W - pad_x
        bx1 = bx2 - tw - 24
        by1 = int((top_h - th - 14) * 0.5)
        by2 = by1 + th + 14
        draw.rounded_rectangle([bx1, by1, bx2, by2], radius=8, fill=(18, 118, 235, 215))
        draw.text((bx1 + 12, by1 + 6), badge_right, fill=(255, 255, 255, 255), font=f_badge)

    # Bottom status & legend bar
    if footer_left or footer_right or legend:
        bot_h = int(H * 0.068)
        by0 = H - bot_h
        draw.rectangle([0, by0, W, H], fill=(12, 18, 28, 185))
        cy = by0 + int(bot_h * 0.27)
        if footer_left:
            draw.text((pad_x, cy), footer_left, fill=(230, 238, 248, 255), font=f_foot)
        if footer_right:
            bb = draw.textbbox((0, 0), footer_right, font=f_foot)
            tw = bb[2] - bb[0]
            draw.text((W - pad_x - tw, cy), footer_right, fill=(140, 210, 255, 255), font=f_foot)
        elif legend:
            # Right-aligned color-coded legend: White = Real Physics, Blue = World Model Rollout
            t1 = "Real Physics (MuJoCo)"
            t2 = "World Model Rollout"
            w1 = draw.textbbox((0, 0), t1, font=f_foot)[2]
            w2 = draw.textbbox((0, 0), t2, font=f_foot)[2]
            lx2 = W - pad_x - w2 - 20
            lx1 = lx2 - 28 - w1 - 20
            draw.rounded_rectangle([lx1, cy + 2, lx1 + 14, cy + 16], radius=3, fill=(235, 240, 246, 255))
            draw.text((lx1 + 20, cy), t1, fill=(235, 240, 246, 255), font=f_foot)
            draw.rounded_rectangle([lx2, cy + 2, lx2 + 14, cy + 16], radius=3, fill=(20, 148, 255, 235))
            draw.text((lx2 + 20, cy), t2, fill=(125, 205, 255, 255), font=f_foot)

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(out)


def make_title_card(
    width: int,
    height: int,
    heading: str,
    subheading: str,
    tag: str = "SUPERMIMIC DIFFERENTIABLE WORLD MODEL RL",
) -> np.ndarray:
    """Create a sleek dark-slate title card between showcase chapters."""
    img = Image.new("RGB", (width, height), (12, 18, 28))
    draw = ImageDraw.Draw(img)
    # Subtle glowing horizontal accent bar
    cy = height // 2
    draw.rectangle([width // 2 - 220, cy - 68, width // 2 + 220, cy - 64], fill=(20, 148, 255))

    f_tag = _load_font(max(16, int(height * 0.024)))
    f_h1 = _load_font(max(30, int(height * 0.056)))
    f_sub = _load_regular_font(max(18, int(height * 0.028)))

    for text, font, y_off, color in [
        (tag, f_tag, -108, (90, 185, 255)),
        (heading, f_h1, -36, (245, 249, 255)),
        (subheading, f_sub, 38, (175, 198, 224)),
    ]:
        bb = draw.textbbox((0, 0), text, font=font)
        tw = bb[2] - bb[0]
        draw.text(((width - tw) // 2, cy + y_off), text, fill=color, font=font)

    return np.asarray(img)
