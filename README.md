# robot-models

Robot hands and humanoids for NumPy, PyTorch, and JAX.

![Unitree G1, Fourier GR1, Unitree H1, Booster T1 and PAL TALOS.](assets/humanoids.png)

![Ability, Allegro, Barrett, BrainCo, EZGripper, Inspire, LEAP, Robotiq 3F, Sharpa and Shadow.](assets/hands.png)

## Install

```bash
uv add robot-models              # NumPy
uv add "robot-models[torch]"     # PyTorch
uv add "robot-models[jax]"       # JAX
uv add "robot-models[mujoco]"    # MuJoCo mounting
uv add "robot-models[body-models]"  # local MANO / SMPL builds
```

Assets download from [Hugging Face](https://huggingface.co/abcamiletto/robot-models) on first use (`robot-models download MODEL` to prefetch).

## Usage

```python
from robot_models.hands.shadow.torch import ShadowHand
from robot_models.humanoids.g1.torch import G1

hand = ShadowHand(side="right")
humanoid = G1()
params = hand.get_rest_pose(batch_dims=(2,))

frames = hand.forward_skeleton(**params)  # (..., B, 4, 4)
twists = hand.forward_twists(**params)  # (..., Q, B, 6)
visual = hand.visual.pose(frames)
collision = hand.collision.pose(frames)
```

Select the backend with `.numpy`, `.torch` (`torch.nn.Module`), or `.jax`. Hands expose `dofs`, `dof_limits` `(Q, 2)`, signed `effort_limits` `(Q, 2)` in N·m, `closing`, and `close()`.

## Models

| Family | Model identifiers |
| --- | --- |
| `robot_models.humanoids` | `g1`, `gr1`, `h1`, `smpl`, `t1`, `talos` |
| `robot_models.hands` | `ability`, `allegro`, `barrett`, `brainco`, `ezgripper`, `inspire`, `leap`, `mano`, `robotiq-3finger`, `sharpa`, `shadow` |

Use `list_models(family="hands")` or `list_models(family="humanoids")` to query the catalog.

`mano` and `smpl` are rigid robots built locally from your own Body Models files (never redistributed; configure via `body-models set mano-right PATH` etc.) and support `shape` and `conform_to` / `conformed_to()`.

## MuJoCo

```python
import mujoco
from robot_models import add_hand, create_model

scene = mujoco.MjSpec()
mount, root = add_hand(scene, create_model("shadow", side="right"))
mount.pos = [0, 0, 0.4]
model = scene.compile()
```

`add_hand` mounts any hand with its native collisions and applies `effort_limits` as each joint's `actuatorfrcrange`.

## Development

```bash
uv run ruff format .
uv run ruff check .
uv run ty check
uv run pytest -m fast
```

Bumping `version` in `pyproject.toml` automatically tags `vX.Y.Z` and publishes a GitHub release once CI passes on `main`.

## License

Code: [Apache-2.0](LICENSE). Model assets follow their upstream licenses (bundled in each asset archive's `LICENSE.md`).
