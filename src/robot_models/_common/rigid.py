"""Shared rigid articulated mesh helpers."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np
from jaxtyping import Float, Int
from nanomanifold import SO3
from trimesh import Trimesh

from robot_models._common.kinematics import affine_transforms
from robot_models._common.ops import at_set, eye_as, zeros_as

Array = Any


@dataclass(frozen=True)
class Hinge:
    """One MJCF hinge joint: body turned, local axis, driving dof and angle polynomial.

    ``axis`` is a unit vector in ``body``'s local frame passing through ``body``'s origin (the
    origin of its entry in :meth:`~robot_models.RigidBodyModel.forward_skeleton`). Its angle is
    ``sum_k polycoef[k] * pose[driver] ** k``; independent hinges use ``(0, 1, 0, 0, 0)``.
    """

    name: str
    body: int
    axis: tuple[float, float, float]
    driver: int
    polycoef: tuple[float, float, float, float, float]


@dataclass(frozen=True)
class MeshAssets:
    """Packed meshes, each expressed in its body's frame."""

    vertices: Float[Array, "V 3"]
    faces: Int[Array, "F 3"]
    names: list[str]
    body_indices: list[int]
    vertex_offsets: list[int]
    face_offsets: list[int]


@dataclass(frozen=True)
class RigidAssets:
    """Bodies, hinges and meshes of one rigid articulated model.

    Every hinge angle is a polynomial of one pose coordinate (dof):
    ``angle[h] = sum_k hinge_polycoef[h, k] * pose[hinge_drivers[h]] ** k``.
    Independent hinges, the dofs, use the identity polynomial on their own coordinate.
    ``hinge_descendants[h, b]`` is 1 where body ``b`` is ``hinge_bodies[h]`` or a descendant of it.
    """

    body_names: list[str]
    parents: list[int]
    local_offsets: Float[Array, "B 3"]
    rest_local_rotations: Float[Array, "B 3 3"]
    hinge_names: list[str]
    hinge_bodies: list[int]
    hinge_axes: Float[Array, "H 3"]
    hinge_drivers: list[int]
    hinge_polycoef: Float[Array, "H 5"]
    hinge_descendants: Float[Array, "H B"]
    dof_names: list[str]
    dof_limits: Float[Array, "Q 2"]
    dof_efforts: Float[Array, "Q 2"]
    visual: MeshAssets
    collision: MeshAssets


class MeshSet:
    """A model's visual or collision meshes, each rigid in its body's frame (Y-up, meters).

    ``names`` are the MJCF geom names (or ``{body}_{kind}_{index}`` for unnamed geoms) and
    ``body_indices`` index :attr:`~robot_models.RigidBodyModel.body_names`. Collision meshes
    triangulate curved primitives; the MJCF and ``add_hand`` keep them analytic, and MuJoCo
    collides the convex hull of each mesh.
    """

    def __init__(self, assets: MeshAssets, runtime: Any) -> None:
        self._assets = assets
        self._runtime = runtime

    @property
    def names(self) -> list[str]:
        return list(self._assets.names)

    @property
    def body_indices(self) -> list[int]:
        return list(self._assets.body_indices)

    @property
    def meshes(self) -> list[Trimesh]:
        """One independent mesh per geom, in its body's frame."""
        return [Trimesh(vertices, faces, process=False) for vertices, faces in self.arrays]

    @property
    def arrays(self) -> list[tuple[Float[np.ndarray, "V 3"], Int[np.ndarray, "F 3"]]]:
        """Each geom's vertices and faces as NumPy arrays, in its body's frame: :attr:`meshes` without a Trimesh each,
        which takes most of the time for hundreds of collision pieces."""
        vertices = np.array(self._runtime.to_numpy(self._assets.vertices), np.float64)  # a copy: Torch shares buffers
        faces = np.array(self._runtime.to_numpy(self._assets.faces))
        v, f = self._assets.vertex_offsets, self._assets.face_offsets
        return [(vertices[v[i] : v[i + 1]], faces[f[i] : f[i + 1]] - v[i]) for i in range(len(v) - 1)]

    def pose(self, frames: Float[Array, "*batch B 4 4"]) -> list[Trimesh]:
        """One mesh per batch element of body frames (``forward_skeleton``'s): every geom posed, concatenated."""
        xp = self._runtime.xp
        assets = self._assets
        links = frames[..., assets.body_indices, :, :]
        vertices = xp.asarray(assets.vertices, dtype=links.dtype)
        chunks = []
        for index, (start, end) in enumerate(zip(assets.vertex_offsets[:-1], assets.vertex_offsets[1:], strict=True)):
            rotated = vertices[start:end] @ links[..., index, :3, :3].mT
            chunks.append(rotated + links[..., index, None, :3, 3])
        posed = xp.concat(chunks, axis=-2) if chunks else zeros_as(links, shape=(*links.shape[:-3], 0, 3), xp=xp)
        batched = self._runtime.to_numpy(posed).reshape(prod(links.shape[:-3]), len(vertices), 3)
        faces = self._runtime.to_numpy(assets.faces)
        return [Trimesh(vertices=batch, faces=faces.copy(), process=False) for batch in batched]


def hinge_angles(assets: RigidAssets, pose: Float[Array, "... Q"], *, xp: Any) -> Float[Array, "... H"]:
    """Evaluate every hinge angle from the pose coordinates."""
    coef = xp.asarray(assets.hinge_polycoef, dtype=pose.dtype)
    x = pose[..., assets.hinge_drivers]
    return coef[:, 0] + x * (coef[:, 1] + x * (coef[:, 2] + x * (coef[:, 3] + x * coef[:, 4])))


def hinge_angle_derivatives(assets: RigidAssets, pose: Float[Array, "... Q"], *, xp: Any) -> Float[Array, "... H"]:
    """Evaluate ``d(angle)/d(driver)`` for every hinge from the pose coordinates."""
    coef = xp.asarray(assets.hinge_polycoef, dtype=pose.dtype)
    x = pose[..., assets.hinge_drivers]
    return coef[:, 1] + x * (2.0 * coef[:, 2] + x * (3.0 * coef[:, 3] + x * (4.0 * coef[:, 4])))


def forward_skeleton(
    assets: RigidAssets,
    pose: Float[Array, "... Q"],
    global_rotation: Float[Array, "... 3"],
    global_translation: Float[Array, "... 3"],
    *,
    xp: Any,
) -> Float[Array, "... B 4 4"]:
    """World transforms of every body, from pose coordinates and the root's axis-angle rotation and translation.

    A body's hinges rotate in MJCF order, each about its axis after the previous ones, as in MuJoCo.
    """
    local_rot, _ = _local_rotations(assets, pose, with_axes=False, xp=xp)
    rotations, positions = _propagate(assets, local_rot, xp=xp)
    root_rot = SO3.convert(global_rotation, src="axis_angle", dst="rotmat", xp=xp)[..., None, :, :]
    translations = xp.squeeze(root_rot @ xp.stack(positions, axis=-2)[..., None], axis=-1)
    return affine_transforms(
        root_rot @ xp.stack(rotations, axis=-3), translations + global_translation[..., None, :], xp=xp
    )


def forward_twists(
    assets: RigidAssets,
    pose: Float[Array, "... Q"],
    global_rotation: Float[Array, "... 3"],
    global_translation: Float[Array, "... 3"],
    *,
    xp: Any,
) -> Float[Array, "... Q B 6"]:
    """World spatial twists ``(v, omega)`` of every body per unit velocity of each pose coordinate.

    For coordinate ``i`` and body ``b``, a point ``x`` on body ``b`` moves at ``v + omega × x``
    per unit velocity of ``pose[..., i]``. Coupled hinges are accumulated with their exact
    polynomial derivatives along the kinematic tree, so ``twist · wrench`` equals the generalized
    torque on coordinate ``i``.
    """
    driver_slots = _driver_slots(assets.hinge_drivers)
    if not driver_slots:
        batch_shape = np.broadcast_shapes(pose.shape[:-1], global_rotation.shape[:-1], global_translation.shape[:-1])
        return zeros_as(pose, shape=(*batch_shape, len(assets.dof_names), len(assets.parents), 6), xp=xp)

    local_rot, parent_axes = _local_rotations(assets, pose, with_axes=True, xp=xp)
    assert parent_axes is not None
    rotations, positions = _propagate(assets, local_rot, xp=xp)

    root_eye = eye_as(local_rot, batch_dims=tuple(pose.shape[:-1]), xp=xp)
    hinge_parent_rot = xp.stack(
        [root_eye if assets.parents[body] < 0 else rotations[assets.parents[body]] for body in assets.hinge_bodies],
        axis=-3,
    )
    hinge_pos_local = xp.stack([positions[body] for body in assets.hinge_bodies], axis=-2)
    hinge_omega_local = xp.squeeze(hinge_parent_rot @ parent_axes[..., None], axis=-1)

    root_rot = SO3.convert(global_rotation, src="axis_angle", dst="rotmat", xp=xp)[..., None, :, :]
    hinge_omega = xp.squeeze(root_rot @ hinge_omega_local[..., None], axis=-1)
    hinge_pos = xp.squeeze(root_rot @ hinge_pos_local[..., None], axis=-1) + global_translation[..., None, :]

    deriv = hinge_angle_derivatives(assets, pose, xp=xp)
    omega = deriv[..., None] * hinge_omega
    linear = _cross(hinge_pos, omega, xp=xp)
    hinge_twists = xp.concat([linear, xp.broadcast_to(omega, linear.shape)], axis=-1)

    desc = xp.asarray(assets.hinge_descendants, dtype=hinge_twists.dtype)
    first_hinges, _ = driver_slots[0]
    twists = hinge_twists[..., first_hinges, None, :] * desc[first_hinges, :, None]
    for hinges, drivers in driver_slots[1:]:
        added = twists[..., drivers, :, :] + hinge_twists[..., hinges, None, :] * desc[hinges, :, None]
        twists = at_set(twists, (..., drivers, slice(None), slice(None)), added, xp=xp)
    return twists


def _local_rotations(
    assets: RigidAssets,
    pose: Float[Array, "... Q"],
    *,
    with_axes: bool,
    xp: Any,
) -> tuple[Float[Array, "... B 3 3"], Float[Array, "... H 3"] | None]:
    """Body-local rotations, and optionally each hinge's axis in its parent body's frame."""
    batch_shape = tuple(pose.shape[:-1])
    axes = xp.asarray(assets.hinge_axes, dtype=pose.dtype)
    angles = hinge_angles(assets, pose, xp=xp)
    hinge_rot = SO3.convert(angles[..., None], src="hinge", dst="rotmat", src_kwargs={"axes": axes}, xp=xp)
    local_rot = xp.asarray(assets.rest_local_rotations, dtype=pose.dtype)
    identity = eye_as(hinge_rot, batch_dims=(*batch_shape, len(assets.parents)), xp=xp)
    parent_axes = zeros_as(hinge_rot, shape=(*batch_shape, len(assets.hinge_bodies), 3), xp=xp) if with_axes else None
    for hinges, bodies in _hinge_slots(assets.hinge_bodies):
        if parent_axes is not None:
            slot_axes = xp.squeeze(local_rot[..., bodies, :, :] @ axes[hinges, :][..., None], axis=-1)
            parent_axes = at_set(parent_axes, (..., hinges, slice(None)), slot_axes, xp=xp)
        local_rot = local_rot @ at_set(
            identity, (..., bodies, slice(None), slice(None)), hinge_rot[..., hinges, :, :], xp=xp
        )
    return local_rot, parent_axes


def _propagate(
    assets: RigidAssets,
    local_rot: Float[Array, "... B 3 3"],
    *,
    xp: Any,
) -> tuple[list[Any], list[Any]]:
    """Model-frame body rotations and positions along the kinematic tree."""
    batch_shape = tuple(local_rot.shape[:-3])
    offsets = xp.asarray(assets.local_offsets, dtype=local_rot.dtype)
    rotations: list[Any] = []
    positions: list[Any] = []
    for body, parent in enumerate(assets.parents):
        if parent < 0:
            rotations.append(local_rot[..., body, :, :])
            positions.append(zeros_as(local_rot, shape=(*batch_shape, 3), xp=xp))
            continue
        rotations.append(rotations[parent] @ local_rot[..., body, :, :])
        positions.append(positions[parent] + xp.squeeze(rotations[parent] @ offsets[body][..., None], axis=-1))
    return rotations, positions


def _cross(a: Float[Array, "... 3"], b: Float[Array, "... 3"], *, xp: Any) -> Float[Array, "... 3"]:
    """3D cross product, backend-independent with standard broadcasting."""
    return xp.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _hinge_slots(hinge_bodies: Sequence[int]) -> list[tuple[list[int], list[int]]]:
    """Group hinges by their rank within their body: the k-th group holds every body's k-th hinge."""
    ranks: dict[int, int] = {}
    slots: list[tuple[list[int], list[int]]] = []
    for hinge, body in enumerate(hinge_bodies):
        rank = ranks[body] = ranks.get(body, -1) + 1
        if rank == len(slots):
            slots.append(([], []))
        slots[rank][0].append(hinge)
        slots[rank][1].append(body)
    return slots


def _driver_slots(hinge_drivers: Sequence[int]) -> list[tuple[list[int], list[int]]]:
    """Group hinges by their rank within their driver, ordered by driver index."""
    by_driver: dict[int, list[int]] = {}
    for hinge, driver in enumerate(hinge_drivers):
        if driver not in by_driver:
            by_driver[driver] = []
        by_driver[driver].append(hinge)
    slots: list[tuple[list[int], list[int]]] = []
    for driver in sorted(by_driver):
        for rank, hinge in enumerate(by_driver[driver]):
            if rank == len(slots):
                slots.append(([], []))
            slots[rank][0].append(hinge)
            slots[rank][1].append(driver)
    return slots
