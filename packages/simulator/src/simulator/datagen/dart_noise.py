"""DART noise injection for scripted data collection (Laskey et al., "DART: Noise Injection for Robust Imitation
Learning", CoRL 2017).

The state machine is the supervisor. At every step the robot executes the supervisor's action plus noise, but the
dataset records the supervisor's own (clean) action for the state the robot is actually in. Because the state
machine recomputes its action from the live robot state each step, the recorded labels show how to recover from
the disturbances, which is what a trained policy needs when its own errors push it off the demonstrated path.

Noise model, following the paper:
- Gaussian with covariance ``scale * Sigma`` on the 7 arm joint targets. ``Sigma`` is estimated as in DART
  (Sigma_hat = E[(pi_robot(x) - pi_sup(x)) (pi_robot(x) - pi_sup(x))^T]) from a trained policy's action error on
  held-out supervisor demonstrations. ``scale`` is the paper's alpha / (T tr(Sigma_hat)): 1 adds as much error as
  the trained policy makes on the supervisor's own states; the paper's robot experiment found 3 best.
- The gripper command is never perturbed.
- Time-correlated: the policy's error is mostly a slow drift (about 88% of its variance, lag-1 correlation about 0.975 at
  60 Hz; the rest is fast jitter of the scripted labels themselves), so the noise is
  an AR(1) process ``n_t = rho n_{t-1} + sqrt(1 - rho^2) w_t``, ``w_t ~ N(0, scale * Sigma)``, whose stationary
  covariance is ``scale * Sigma``. Independent noise at every 60 Hz step would be filtered out by the joint
  controllers and barely move the arm.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

NUM_ARM_JOINTS = 7


class DartNoise:
    """AR(1) Gaussian noise on the arm joint targets, one independent stream per env."""

    def __init__(self, noise_file: str | Path, scale: float, num_envs: int, device, seed: int | None = None):
        spec = json.loads(Path(noise_file).read_text(encoding="utf-8"))
        sigma = torch.tensor(spec["sigma_arm"], dtype=torch.float64)
        if sigma.shape != (NUM_ARM_JOINTS, NUM_ARM_JOINTS):
            raise ValueError(f"{noise_file}: sigma_arm must be {NUM_ARM_JOINTS}x{NUM_ARM_JOINTS}, got {tuple(sigma.shape)}")
        if scale < 0:
            raise ValueError(f"DART scale must be >= 0, got {scale}")
        self.scale = float(scale)
        self.rho = float(spec.get("rho", 0.95))
        if not 0.0 <= self.rho < 1.0:
            raise ValueError(f"{noise_file}: rho must be in [0, 1), got {self.rho}")
        cov = self.scale * sigma + 1e-12 * torch.eye(NUM_ARM_JOINTS, dtype=torch.float64)
        self._chol = torch.linalg.cholesky(cov).to(device=device, dtype=torch.float32)
        self.std = torch.sqrt(torch.diagonal(cov)).to(torch.float32)
        self.num_envs = num_envs
        self.device = device
        self._gen = torch.Generator(device=device)
        self._gen.manual_seed(0 if seed is None else int(seed) + 7919)
        self.state = torch.zeros(num_envs, NUM_ARM_JOINTS, device=device)
        self.reset()

    def _white(self, n: int) -> torch.Tensor:
        z = torch.randn(n, NUM_ARM_JOINTS, generator=self._gen, device=self.device)
        return z @ self._chol.T

    def reset(self, env_ids=None) -> None:
        """Start the given envs' noise from the stationary distribution."""
        if env_ids is None:
            self.state = self._white(self.num_envs)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            self.state[ids] = self._white(len(ids))

    def step(self) -> torch.Tensor:
        """Advance one control step and return the noise (num_envs, 7)."""
        self.state = self.rho * self.state + math.sqrt(1.0 - self.rho**2) * self._white(self.num_envs)
        return self.state

    def perturb(self, actions: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
        """Return a copy of ``actions`` with ``gain`` times the noise added to the arm joints (the first 7 columns).

        The noise process advances every step whatever the gain, so fading the gain does not change its statistics.
        """
        noisy = actions.clone()
        noisy[:, :NUM_ARM_JOINTS] += gain * self.step().to(actions.dtype)
        return noisy

    def describe(self) -> str:
        std = ", ".join(f"{s:.4f}" for s in self.std.tolist())
        return f"DART noise: scale {self.scale}, rho {self.rho}, per-joint std [{std}] rad"


def grasp_fade_gain(sm) -> float:
    """Noise gain for the pick-and-place state machines' per-object phase cycle, or 1 if the machine has none.

    Phases per object: 0 move above, 1 approach, 2 grasp, 3 lift, 4 move above the box, 5 lower, 6 release.
    The scripted grasp closes the gripper at a fixed time and cannot wait for the arm to line up, and the approach
    drops the open gripper to grasp height within its first ~20 frames, where drifting fingers knock the block away.
    So the gain is 1 for the first 80% of the move above the object, fades to 0 over its last 20% (the arm settles
    above the object), is 0 during the approach and the grasp, and fades back to 1 during the lift.
    """
    events_dt = getattr(sm, "_events_dt", None)
    event = getattr(sm, "_event", None)
    if not events_dt or event is None or event >= len(events_dt):
        return 1.0
    phases = getattr(sm, "_PHASES_PER_OBJECT", None) or 7
    phase = event % phases
    frac = min(getattr(sm, "_step_count", 0) / max(events_dt[event], 1), 1.0)
    if phase == 0:
        return 1.0 if frac < 0.8 else max(0.0, (1.0 - frac) / 0.2)
    if phase in (1, 2):
        return 0.0
    if phase == 3:
        return frac
    return 1.0


def grip_reduce_gain(sm, grip_gain: float, descent_gain: float = 1.0, ee_height: float | None = None) -> float:
    """Noise gain that keeps DART noise on through the descent and lowers it only around the grip.

    Phases per object: 0 move above, 1 approach (descent), 2 grasp, 3 lift, 4 move above the box, 5 lower, 6 release.
    Moving above the object, the gain is 1. During the descent it is ``descent_gain``, lowered to ``grip_gain`` as
    the gripper reaches the object: by end-effector height above the object when ``ee_height`` (m) is given (full
    above FADE_HIGH, ``grip_gain`` below FADE_LOW), otherwise by time over the last 30% of the descent. It stays at
    ``grip_gain`` while the gripper closes and fades back to 1 during the lift.

    The scripted descent moves at most 1.8 cm per step, so the gripper drops from hover to grasp height in about 16
    of the descent's 100 steps; only the height-based fade lowers the noise before the fingers reach the object.
    """
    events_dt = getattr(sm, "_events_dt", None)
    event = getattr(sm, "_event", None)
    if not events_dt or event is None or event >= len(events_dt):
        return 1.0
    phases = getattr(sm, "_PHASES_PER_OBJECT", None) or 7
    phase = event % phases
    frac = min(getattr(sm, "_step_count", 0) / max(events_dt[event], 1), 1.0)
    if phase == 1:
        if ee_height is not None:
            w = min(max((ee_height - FADE_LOW) / (FADE_HIGH - FADE_LOW), 0.0), 1.0)
        else:
            w = 1.0 if frac < 0.7 else (1.0 - frac) / 0.3
        return grip_gain + (descent_gain - grip_gain) * w
    if phase == 2:
        return grip_gain
    if phase == 3:
        return grip_gain + (1.0 - grip_gain) * frac
    return 1.0


FADE_HIGH = 0.10
"""End-effector height (m) above the object's origin above which the descent noise is at full ``descent_gain``."""
FADE_LOW = 0.04
"""End-effector height (m) above the object's origin below which the descent noise is at ``grip_gain`` (the
approach target is 0.02 above it)."""
