"""Batched per-DOF spatial twists against finite differences of ``forward_skeleton``."""

import model_cases
import numpy as np
import pytest

from robot_models import create_model
from robot_models._common import rigid as rigid_ops
from robot_models._common.mjcf import _hinge_descendants
from robot_models._common.rigid import MeshAssets, RigidAssets


def _skew(omega: np.ndarray) -> np.ndarray:
    zero = np.zeros_like(omega[..., 0])
    ox, oy, oz = omega[..., 0], omega[..., 1], omega[..., 2]
    return np.stack(
        [
            np.stack([zero, -oz, oy], axis=-1),
            np.stack([oz, zero, -ox], axis=-1),
            np.stack([-oy, ox, zero], axis=-1),
        ],
        axis=-2,
    )


def _assert_twists_match_finite_difference(
    forward_skeleton,
    forward_twists,
    pose: np.ndarray,
    global_rotation: np.ndarray,
    global_translation: np.ndarray,
    *,
    eps: float = 1e-6,
    atol: float = 1e-6,
) -> None:
    frames = np.asarray(forward_skeleton(pose, global_rotation, global_translation))
    twists = np.asarray(forward_twists(pose, global_rotation, global_translation))
    num_dofs = pose.shape[-1]
    num_bodies = frames.shape[-3]
    assert twists.shape == (*pose.shape[:-1], num_dofs, num_bodies, 6)

    origins = frames[..., :3, 3]
    rotations = frames[..., :3, :3]
    local_point = np.array([0.03, -0.02, 0.04], dtype=pose.dtype)
    world_points = origins + np.einsum("...bij,j->...bi", rotations, local_point)

    for dof in range(num_dofs):
        delta = np.zeros_like(pose)
        delta[..., dof] = eps
        plus = np.asarray(forward_skeleton(pose + delta, global_rotation, global_translation))
        minus = np.asarray(forward_skeleton(pose - delta, global_rotation, global_translation))
        d_frames = (plus - minus) / (2 * eps)

        v = twists[..., dof, :, :3]
        w = twists[..., dof, :, 3:]
        np.testing.assert_allclose(v + np.cross(w, origins), d_frames[..., :3, 3], atol=atol, rtol=0)
        np.testing.assert_allclose(_skew(w), d_frames[..., :3, :3] @ np.swapaxes(rotations, -1, -2), atol=atol, rtol=0)

        p_plus = plus[..., :3, 3] + np.einsum("...bij,j->...bi", plus[..., :3, :3], local_point)
        p_minus = minus[..., :3, 3] + np.einsum("...bij,j->...bi", minus[..., :3, :3], local_point)
        np.testing.assert_allclose(v + np.cross(w, world_points), (p_plus - p_minus) / (2 * eps), atol=atol, rtol=0)


@pytest.mark.parametrize(
    ("name", "kwargs"),
    model_cases.CASES,
    ids=["-".join((name, *kwargs.values())) for name, kwargs in model_cases.CASES],
)
def test_forward_twists_match_finite_difference(name: str, kwargs: dict) -> None:
    model = create_model(name, **kwargs)
    rng = np.random.default_rng(0)
    lo, hi = np.asarray(model.dof_limits, dtype=np.float64).T
    pose = np.clip(rng.uniform(-0.5, 0.5, model.num_dofs), lo + 1e-4, hi - 1e-4)
    grot = rng.normal(scale=0.6, size=3)
    gtrans = rng.normal(scale=0.4, size=3)

    _assert_twists_match_finite_difference(
        lambda p, r, t: model.forward_skeleton(p, global_rotation=r, global_translation=t),
        lambda p, r, t: model.forward_twists(p, global_rotation=r, global_translation=t),
        pose,
        grot,
        gtrans,
    )

    # Bodies with no hinges on or above them have identically zero twists.
    if all(h.body != 0 for h in model.hinges):
        twists = model.forward_twists(pose, global_rotation=grot, global_translation=gtrans)
        np.testing.assert_array_equal(twists[:, 0, :], 0.0)


@pytest.mark.fast
@pytest.mark.parametrize("name", ("ability", "brainco", "inspire", "shadow", "sharpa"))
@pytest.mark.parametrize("side", ("right", "left"))
def test_hands_default_placement_and_batch_shapes(name: str, side: str) -> None:
    model = create_model(name, side=side)
    rng = np.random.default_rng(1)
    lo, hi = np.asarray(model.dof_limits, dtype=np.float64).T

    for batch_shape in ((), (0,), (3,), (2, 3)):
        pose = np.clip(rng.uniform(-0.4, 0.4, (*batch_shape, model.num_dofs)), lo + 1e-4, hi - 1e-4)
        twists_default = model.forward_twists(pose)
        assert twists_default.shape == (*batch_shape, model.num_dofs, model.num_bodies, 6)
        zeros = np.zeros((*batch_shape, 3), dtype=pose.dtype)
        twists_explicit = model.forward_twists(pose, global_rotation=zeros, global_translation=zeros)
        np.testing.assert_allclose(twists_default, twists_explicit, atol=1e-12)

    # Broadcast global_rotation and global_translation against pose.
    pose = np.clip(rng.uniform(-0.4, 0.4, (2, 1, model.num_dofs)), lo + 1e-4, hi - 1e-4)
    grot = rng.normal(scale=0.5, size=(1, 3, 3))
    gtrans = rng.normal(scale=0.3, size=(3,))
    twists = model.forward_twists(pose, global_rotation=grot, global_translation=gtrans)
    assert twists.shape == (2, 3, model.num_dofs, model.num_bodies, 6)
    for i in range(2):
        for j in range(3):
            expected = model.forward_twists(pose[i, 0], global_rotation=grot[0, j], global_translation=gtrans)
            np.testing.assert_allclose(twists[i, j], expected, atol=1e-12)

    with pytest.raises(ValueError, match="hand_pose"):
        model.forward_twists(np.zeros((model.num_dofs + 1,)))


@pytest.mark.parametrize("backend", ("numpy", "torch", "jax"))
@pytest.mark.parametrize("name", ("ability", "inspire", "shadow", "sharpa", "mano", "g1"))
def test_forward_twists_consistent_across_backends_and_empty_batches(backend: str, name: str) -> None:
    if backend != "numpy":
        pytest.importorskip(backend)
    reference = create_model(name)
    model = create_model(name, runtime=backend)
    rng = np.random.default_rng(2)
    lo, hi = np.asarray(reference.dof_limits, dtype=np.float32).T

    for batch_shape in ((), (0,), (2, 3)):
        pose_np = np.clip(rng.uniform(-0.4, 0.4, (*batch_shape, reference.num_dofs)), lo + 1e-3, hi - 1e-3).astype(
            np.float32
        )
        grot_np = rng.normal(scale=0.5, size=(*batch_shape, 3)).astype(np.float32)
        gtrans_np = rng.normal(scale=0.3, size=(*batch_shape, 3)).astype(np.float32)

        expected = reference.forward_twists(pose_np, global_rotation=grot_np, global_translation=gtrans_np)
        like = model.dof_limits
        pose = model.runtime.asarray(pose_np, like=like)
        grot = model.runtime.asarray(grot_np, like=like)
        gtrans = model.runtime.asarray(gtrans_np, like=like)
        actual = model.forward_twists(pose, global_rotation=grot, global_translation=gtrans)
        assert type(actual) is type(pose) and actual.dtype == pose.dtype
        assert tuple(actual.shape) == (*batch_shape, reference.num_dofs, reference.num_bodies, 6)
        np.testing.assert_allclose(model.runtime.to_numpy(actual), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.fast
def test_coupled_torque_wrench_duality() -> None:
    """For coupled hands, twist · wrench equals d(f · x)/dq_i (generalized driver torque)."""
    rng = np.random.default_rng(3)
    for name in ("ability", "brainco", "inspire"):
        hand = create_model(name, side="right")
        lo, hi = np.asarray(hand.dof_limits, dtype=np.float64).T
        pose = np.clip(rng.uniform(-0.4, 0.4, hand.num_dofs), lo + 1e-4, hi - 1e-4)
        grot = rng.normal(scale=0.5, size=3)
        gtrans = rng.normal(scale=0.3, size=3)
        force = rng.normal(size=3)
        local_pt = np.array([0.02, 0.01, -0.015])
        distal = hand.num_bodies - 1

        frames = hand.forward_skeleton(pose, global_rotation=grot, global_translation=gtrans)
        x = frames[distal, :3, 3] + frames[distal, :3, :3] @ local_pt
        wrench = np.concatenate([force, np.cross(x, force)])
        twists = hand.forward_twists(pose, global_rotation=grot, global_translation=gtrans)
        torques = twists[:, distal, :] @ wrench

        eps = 1e-6
        fd_torques = np.zeros(hand.num_dofs)
        for i in range(hand.num_dofs):
            dp = np.zeros_like(pose)
            dp[i] = eps
            fp = hand.forward_skeleton(pose + dp, global_rotation=grot, global_translation=gtrans)
            fm = hand.forward_skeleton(pose - dp, global_rotation=grot, global_translation=gtrans)
            xp = fp[distal, :3, 3] + fp[distal, :3, :3] @ local_pt
            xm = fm[distal, :3, 3] + fm[distal, :3, :3] @ local_pt
            fd_torques[i] = force @ ((xp - xm) / (2 * eps))
        np.testing.assert_allclose(torques, fd_torques, atol=1e-7)


@pytest.mark.fast
def test_synthetic_nonlinear_coupling_root_hinge_and_multi_hinge_body() -> None:
    """Covers nonlinear polynomial coupling, out-of-order coupled hinges, root hinges, and multi-hinge bodies."""
    empty_mesh = MeshAssets(
        vertices=np.empty((0, 3), dtype=np.float32),
        faces=np.empty((0, 3), dtype=np.int64),
        names=[],
        body_indices=[],
        vertex_offsets=[0],
        face_offsets=[0],
    )
    parents = [-1, 0, 1, 2]
    # Hinges:
    # h0 on root body (0), coupled to driver 1 via nonlinear polynomial (appears before driver 1!)
    # h1 on body 1, driver 0 (first hinge on body 1)
    # h2 on body 1, driver 1 (second hinge on body 1)
    # h3 on body 2, coupled to driver 0 via cubic polynomial
    # h4 on body 3, coupled to driver 0 via quadratic polynomial (3 hinges total for driver 0)
    hinge_bodies = [0, 1, 1, 2, 3]
    hinge_drivers = [1, 0, 1, 0, 0]
    axes = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.3, -0.4, 0.8660254],
            [-0.5, 0.5, 0.7071068],
        ],
        dtype=np.float64,
    )
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    polycoef = np.array(
        [
            [0.1, 0.5, -0.3, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.05, 1.2, 0.4, -0.25, 0.1],
            [-0.1, -0.7, 0.2, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assets = RigidAssets(
        body_names=["b0", "b1", "b2", "b3"],
        parents=parents,
        local_offsets=np.array([[0.0, 0.0, 0.0], [0.1, 0.02, -0.03], [0.0, 0.08, 0.04], [-0.02, 0.06, 0.05]]),
        rest_local_rotations=np.broadcast_to(np.eye(3), (4, 3, 3)).copy(),
        hinge_names=["h0", "h1", "h2", "h3", "h4"],
        hinge_bodies=hinge_bodies,
        hinge_axes=axes,
        hinge_drivers=hinge_drivers,
        hinge_polycoef=polycoef,
        hinge_descendants=_hinge_descendants(parents, hinge_bodies).astype(np.float64),
        dof_names=["d0", "d1"],
        dof_limits=np.array([[-1.0, 1.0], [-1.0, 1.0]]),
        dof_efforts=np.array([1.0, 1.0]),
        visual=empty_mesh,
        collision=empty_mesh,
    )
    pose = np.array([0.37, -0.42], dtype=np.float64)
    grot = np.array([0.3, -0.5, 0.2], dtype=np.float64)
    gtrans = np.array([0.4, -0.2, 0.7], dtype=np.float64)

    _assert_twists_match_finite_difference(
        lambda p, r, t: rigid_ops.forward_skeleton(assets, p, r, t, xp=np),
        lambda p, r, t: rigid_ops.forward_twists(assets, p, r, t, xp=np),
        pose,
        grot,
        gtrans,
        atol=1e-9,
    )

    # Zero-hinge rigid body returns an empty (..., 0, B, 6) twist tensor with broadcast batch dims.
    rigid_only = RigidAssets(
        body_names=["b0", "b1"],
        parents=[-1, 0],
        local_offsets=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float32),
        rest_local_rotations=np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy(),
        hinge_names=[],
        hinge_bodies=[],
        hinge_axes=np.empty((0, 3), dtype=np.float32),
        hinge_drivers=[],
        hinge_polycoef=np.empty((0, 5), dtype=np.float32),
        hinge_descendants=_hinge_descendants([-1, 0], []),
        dof_names=[],
        dof_limits=np.empty((0, 2), dtype=np.float32),
        dof_efforts=np.empty((0,), dtype=np.float32),
        visual=empty_mesh,
        collision=empty_mesh,
    )
    empty_twists = rigid_ops.forward_twists(
        rigid_only,
        np.empty((0,), dtype=np.float32),
        np.zeros((2, 3), dtype=np.float32),
        np.zeros((3,), dtype=np.float32),
        xp=np,
    )
    assert empty_twists.shape == (2, 0, 2, 6)
