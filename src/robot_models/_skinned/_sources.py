"""Body Models sources of the skinned robots: model files, hinge axes and ranges, tissue density."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

import numpy as np
from jaxtyping import Float

# Reflection of a left hand into the right one (and back): MANO's left model mirrors the right across x.
MIRROR = np.diag([-1.0, 1.0, 1.0])

# MANO's hinges, per joint: its bend, spread and twist hinges' signed torque bounds ``(low, high)`` in N·m
# (``low <= 0 <= high``) and enforced anatomical angle limits (degrees).
# Finger flex/ext torques follow An et al. (1985), Sutter et al. (1989), Ketchum et al. (1978), Li et al. (2000), and
# Kamper (2006); finger MCP abd/add follow Valero-Cuevas et al. (1998) (index radial 22.9 N / ulnar 14.7 N) and Pataky
# et al. (2007); thumb torques follow Holzbaur et al. (2005) (FPL/thenar) and Mathiowetz et al. (1985) adult pinch
# norms. Non-muscular hinges hold ±0.5 of their joint's peak flexion torque symmetrically, modeling collateral
# ligaments. Angle limits reflect human hand ROM with a modest physiological / Euler-conversion margin.
MANO_HINGES: dict[str, tuple[tuple[tuple[float, float], float, float], ...]] = {
    "index1": (((-0.80, 3.50), -30, 105), ((-1.00, 1.50), -20, 20), ((-1.75, 1.75), -15, 15)),
    "index2": (((-0.45, 2.20), -10, 120), ((-1.10, 1.10), -15, 15), ((-1.10, 1.10), -15, 15)),
    "index3": (((-0.15, 0.70), -10, 95), ((-0.35, 0.35), -15, 15), ((-0.35, 0.35), -15, 15)),
    "middle1": (((-0.90, 4.00), -30, 105), ((-0.65, 0.65), -20, 20), ((-2.00, 2.00), -15, 15)),
    "middle2": (((-0.50, 2.50), -10, 120), ((-1.25, 1.25), -15, 15), ((-1.25, 1.25), -15, 15)),
    "middle3": (((-0.15, 0.75), -10, 95), ((-0.38, 0.38), -15, 15), ((-0.38, 0.38), -15, 15)),
    "pinky1": (((-0.40, 1.80), -30, 105), ((-0.70, 0.50), -20, 20), ((-0.90, 0.90), -15, 15)),
    "pinky2": (((-0.25, 1.20), -10, 120), ((-0.60, 0.60), -15, 15), ((-0.60, 0.60), -15, 15)),
    "pinky3": (((-0.10, 0.40), -10, 95), ((-0.20, 0.20), -15, 15), ((-0.20, 0.20), -15, 15)),
    "ring1": (((-0.65, 2.80), -30, 105), ((-0.50, 0.50), -20, 20), ((-1.40, 1.40), -15, 15)),
    "ring2": (((-0.35, 1.70), -10, 120), ((-0.85, 0.85), -15, 15), ((-0.85, 0.85), -15, 15)),
    "ring3": (((-0.12, 0.50), -10, 95), ((-0.25, 0.25), -15, 15), ((-0.25, 0.25), -15, 15)),
    "thumb1": (((-0.90, 3.50), -35, 95), ((-1.50, 1.80), -45, 65), ((-1.20, 1.20), -65, 65)),
    "thumb2": (((-0.60, 2.50), -30, 90), ((-1.25, 1.25), -15, 15), ((-1.25, 1.25), -15, 15)),
    "thumb3": (((-0.40, 1.50), -30, 90), ((-0.75, 0.75), -15, 15), ((-0.75, 0.75), -15, 15)),
}
MANO_ROLES = (("bend", "flexion"), ("spread", "abduction"), ("twist", "rotation"))


@dataclass(frozen=True)
class Source:
    """How one skinned robot is built from a Body Models model.

    ``hinges`` gives, for the mean-shape rest joints of a variant, each joint's three hinge
    axes in rotation order (rows) and their names and enforced ranges (none: unlimited);
    ``efforts`` the hinges' signed actuator torque bounds ``(low, high)``, in N·m.
    """

    body_model: str
    pose: str  # Body Models' pose parameter of the joints below the root
    root_rotation: str  # Body Models' rotation of the root joint about itself
    variant_key: str  # Body Models' argument choosing a variant: its model's first variant is the build's base
    density: float
    concavity: Callable[[str], float]
    hinges: Callable[[str, Float[np.ndarray, "J 3"], list[int], list[str]], list[tuple[np.ndarray, list[str], Any]]]
    options: Callable[[str], Mapping[str, Any]]
    mirrored: tuple[str, ...] = ()  # variants whose pieces mirror the base's
    free: bool = False
    actuated: bool = False
    efforts: Mapping[str, tuple[float, float]] = field(default_factory=dict, compare=False)

    def create(self, variant: str, runtime: Literal["numpy", "torch", "jax"] = "numpy") -> Any:
        """The Body Models model of a variant, from its configured local file."""
        from body_models import create_model

        return create_model(self.body_model, runtime=runtime, **self.options(variant))

    def path(self, variant: str) -> Path:
        """The configured model file of a variant; FileNotFoundError when Body Models has none."""
        config = import_module("body_models._config")
        return Path(config.resolve_model_path(self.body_model, variant=variant)).resolve()


def _mano_hinges(variant: str, joints: np.ndarray, parents: list[int], names: list[str]) -> list:
    """Bend, spread and twist axes from manotorch's anatomical frames of the right template.

    Twist runs along the bone towards its parent, bend is twist x up (up is y for the fingers,
    (1, 1, 1) for the thumb) and spread completes the frame. A left hand's axes are the mirrored
    right ones, negated as a reflection maps a rotation axis, so its angles mean the same motion.
    """
    sign = MIRROR if variant == "left" else np.eye(3)
    right = joints @ sign
    out = []
    for joint, name in enumerate(names):
        parent = parents[joint]
        if parent < 0:
            continue
        twist = right[parent] - right[joint]
        up = np.array([1.0, 1.0, 1.0]) if name.startswith("thumb") else np.array([0.0, 1.0, 0.0])
        bend = np.cross(twist, up)
        spread = np.cross(bend, twist)
        axes = np.stack([bend, spread, twist]) / np.linalg.norm([bend, spread, twist], axis=1, keepdims=True)
        if variant == "left":
            axes = -axes @ MIRROR
        limits = np.radians([(low, high) for _, low, high in MANO_HINGES[name]])
        out.append((axes, [f"{name}_{role}" for role, _ in MANO_ROLES], limits))
    return out


def _smpl_hinges(variant: str, joints: np.ndarray, parents: list[int], names: list[str]) -> list:
    """Rotations about the body frame's x, y and z axes, in that order, without limits."""
    return [(np.eye(3), [f"{name}_{axis}" for axis in "xyz"], None) for name, p in zip(names, parents) if p >= 0]


SOURCES: dict[str, Source] = {
    "mano": Source(
        body_model="mano",
        pose="hand_pose",
        root_rotation="wrist_rotation",
        variant_key="side",
        density=1100.0,  # soft tissue and bone
        concavity=lambda link: 0.04 if link in ("wrist", "thumb1") else 0.06,
        hinges=_mano_hinges,
        options=lambda side: {"side": side, "flat_hand_mean": True, "flip_shapedirs": side == "left"},
        mirrored=("left",),
        actuated=True,
        efforts={
            f"{joint}_{hinge}": effort
            for joint, hinges in MANO_HINGES.items()
            for (hinge, _), (effort, _, _) in zip(MANO_ROLES, hinges, strict=True)
        },
    ),
    "smpl": Source(
        body_model="smpl",
        pose="body_pose",
        root_rotation="pelvis_rotation",
        variant_key="gender",
        density=1000.0,
        concavity=lambda link: 0.05,
        hinges=_smpl_hinges,
        options=lambda gender: {"gender": gender},
        free=True,
    ),
}


@functools.cache
def numpy_model(source: Source, variant: str) -> Any:
    """The NumPy Body Models model of a source's variant, shared."""
    return source.create(variant)
