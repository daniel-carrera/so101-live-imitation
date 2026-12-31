"""The SO-101 with the Paraflex gripper as geometry: where every link is for a set of joint angles,
and which way a push at the gripper points for a given gap between command and position.

Pure NumPy, no hardware and no drawing. The geometry is read from the robot description in
assets/so101_paraflex (see SOURCE.md there). Joint angles are the recorded ones: degrees for the five
arm joints, 0 to 100 for the gripper, in the follower's calibration.

Two things this gets wrong on purpose, and says so:
  - every joint is treated as an equally stiff spring (same servo, same gains), with no gearbox friction;
  - the push is a pure force at the grasp point, with no twisting.
So the push direction is a guide for the hand, not a measurement.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "assets" / "so101_paraflex"
URDF_PATH = MODEL_DIR / "so101_paraflex.urdf"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JAW_JOINT = "paraflex_left_jaw"
TIP_LINK = "gripper_frame_link"          # the grasp point between the fins
ENCODER_STEPS = 4095                      # lerobot: degrees = (raw - middle of range) * 360 / 4095
ENCODER_ZERO = 2047.5                     # the raw reading at the description's zero pose


def rpy_matrix(rpy) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def _xyz(text: str | None) -> np.ndarray:
    return np.array([float(v) for v in (text or "0 0 0").split()])


@dataclass
class Visual:
    mesh: Path
    rotation: np.ndarray      # in the link's frame
    position: np.ndarray
    scale: float
    rgb: tuple[int, int, int]


@dataclass
class Joint:
    name: str
    kind: str                 # revolute, prismatic or fixed
    parent: str
    child: str
    rotation: np.ndarray      # the child's frame in the parent's, at joint value 0
    position: np.ndarray
    axis: np.ndarray
    lower: float = 0.0
    upper: float = 0.0
    mimic: str | None = None


@dataclass
class ArmModel:
    joints: list[Joint]
    visuals: dict[str, list[Visual]]
    offsets_deg: np.ndarray = field(default_factory=lambda: np.zeros(5))   # recorded degrees + this = description degrees

    @classmethod
    def load(cls, urdf: Path = URDF_PATH, calibration: Path | None = None) -> "ArmModel":
        root = ET.parse(urdf).getroot()
        colours = {}
        for mat in root.findall("material"):
            rgba = mat.find("color")
            if rgba is not None:
                colours[mat.get("name")] = tuple(int(255 * float(v)) for v in rgba.get("rgba").split()[:3])
        visuals: dict[str, list[Visual]] = {}
        for link in root.findall("link"):
            items = []
            for vis in link.findall("visual"):
                mesh = vis.find("geometry/mesh")
                if mesh is None:
                    continue
                origin = vis.find("origin")
                mat = vis.find("material")
                items.append(Visual(
                    mesh=urdf.parent / mesh.get("filename"),
                    rotation=rpy_matrix(_xyz(origin.get("rpy") if origin is not None else None)),
                    position=_xyz(origin.get("xyz") if origin is not None else None),
                    scale=float((mesh.get("scale") or "1 1 1").split()[0]),
                    rgb=colours.get(mat.get("name") if mat is not None else "", (200, 200, 200)),
                ))
            visuals[link.get("name")] = items
        joints = []
        for j in root.findall("joint"):
            origin, axis, limit, mimic = j.find("origin"), j.find("axis"), j.find("limit"), j.find("mimic")
            joints.append(Joint(
                name=j.get("name"), kind=j.get("type"),
                parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                rotation=rpy_matrix(_xyz(origin.get("rpy") if origin is not None else None)),
                position=_xyz(origin.get("xyz") if origin is not None else None),
                axis=_xyz(axis.get("xyz")) if axis is not None else np.array([0.0, 0.0, 1.0]),
                lower=float(limit.get("lower")) if limit is not None else 0.0,
                upper=float(limit.get("upper")) if limit is not None else 0.0,
                mimic=mimic.get("joint") if mimic is not None else None,
            ))
        model = cls(joints=joints, visuals=visuals)
        if calibration is not None:
            model.offsets_deg = calibration_offsets(calibration)
        return model

    def _values(self, q: np.ndarray) -> dict[str, float]:
        """Joint values in the description's units from one recorded row (5 or 6 numbers)."""
        q = np.asarray(q, dtype=np.float64)
        values = {name: float(np.radians(q[i] + self.offsets_deg[i])) for i, name in enumerate(ARM_JOINTS)}
        jaw = next(j for j in self.joints if j.name == JAW_JOINT)
        opening = float(np.clip(q[5], 0.0, 100.0)) / 100.0 if len(q) > 5 else 0.5
        values[JAW_JOINT] = jaw.lower + opening * (jaw.upper - jaw.lower)
        return values

    def link_poses(self, q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Every link's rotation and position in the base frame (metres)."""
        values = self._values(q)
        poses = {"base_link": (np.eye(3), np.zeros(3))}
        pending = list(self.joints)
        while pending:
            rest = []
            for j in pending:
                if j.parent not in poses:
                    rest.append(j)
                    continue
                rot, pos = poses[j.parent]
                rot, pos = rot @ j.rotation, pos + rot @ j.position
                value = values.get(j.mimic or j.name, 0.0)
                if j.kind == "revolute":
                    rot = rot @ axis_angle_matrix(j.axis, value)
                elif j.kind == "prismatic":
                    pos = pos + rot @ (j.axis * value)
                poses[j.child] = (rot, pos)
            if len(rest) == len(pending):
                raise ValueError(f"links not connected to the base: {[j.child for j in rest]}")
            pending = rest
        return poses

    def tip(self, q: np.ndarray) -> np.ndarray:
        return self.link_poses(q)[TIP_LINK][1]

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """3 x 5: metres the grasp point moves per radian of each arm joint."""
        poses = self.link_poses(q)
        tip = poses[TIP_LINK][1]
        cols = []
        for name in ARM_JOINTS:
            j = next(x for x in self.joints if x.name == name)
            rot_child, pos_child = poses[j.child]
            # The joint's axis is fixed in the child's frame at value 0; rotating about itself does not move it.
            axis_world = rot_child @ j.axis
            cols.append(np.cross(axis_world, tip - pos_child))
        return np.array(cols).T

    def push_direction(self, q: np.ndarray, lead_deg: np.ndarray) -> np.ndarray:
        """The push at the grasp point for a command running `lead_deg` ahead of the position.

        Each joint is a spring: its torque is proportional to its lead. A force F at the grasp point needs
        joint torques J^T F, so F is the least-squares answer to J^T F = lead. The length is in degrees of
        lead per metre of lever arm, which only means something relative to another push at a similar pose.
        """
        jt = self.jacobian(q).T
        force, *_ = np.linalg.lstsq(jt, np.radians(np.asarray(lead_deg, dtype=np.float64)[:5]), rcond=None)
        return force

    def lead_for_push(self, q: np.ndarray, direction: np.ndarray, largest_deg: float = 12.0) -> np.ndarray:
        """The joint leads that push along `direction`, scaled so the largest one is `largest_deg`."""
        lead = self.jacobian(q).T @ (np.asarray(direction, dtype=np.float64) / np.linalg.norm(direction))
        return lead / np.abs(lead).max() * largest_deg


def calibration_offsets(path: Path) -> np.ndarray:
    """Recorded degrees are measured from the middle of each joint's calibrated range; the description's
    zero is the raw middle of the encoder. This is the difference, per arm joint."""
    cal = json.loads(Path(path).read_text())
    return np.array([((cal[name]["range_min"] + cal[name]["range_max"]) / 2 - ENCODER_ZERO) * 360 / ENCODER_STEPS
                     for name in ARM_JOINTS])


def follower_calibration_path(follower_id: str = "my_follower") -> Path | None:
    """The follower's calibration file where lerobot keeps it, or None when there is none."""
    root = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots"
    found = sorted(root.glob(f"*/{follower_id}.json"))
    return found[0] if found else None


def angles_off_axis(push: np.ndarray, axis: np.ndarray) -> tuple[float, float]:
    """How far a push points away from the port's line: (up + / down -, left + / right -) in degrees.

    `axis` is level and points into the port. Up is the world's z; left is to the left when looking into
    the port."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    left = np.cross([0.0, 0.0, 1.0], axis)
    along = float(push @ axis)
    if along <= 1e-9:
        along = 1e-9
    return float(np.degrees(np.arctan2(push[2], along))), float(np.degrees(np.arctan2(push @ left, along)))
