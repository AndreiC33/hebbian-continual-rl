"""Non-stationary continuous CartPole in pure JAX.

The physics of the world change every `segment_steps` steps. A *schedule* is a
sequence of physics parameter sets, one per segment. The same schedule is used
for every agent, so all agents face exactly the same sequence of changes.

Changes come from two families:
  * smooth physics changes: gravity, cart mass, pole mass, pole half-length,
    motor strength;
  * a "broken joint" style fault: the motor is wired backwards (motor_sign = -1),
    so pushing right moves the cart left. A fixed controller cannot survive this;
    the agent has to adapt.

Episodes end when the pole falls (|theta| > 12 deg) or the cart leaves the track
(|x| > 2.4): a *fall*. Episodes are also cut at `max_episode_steps` (a *success*).
Episodes restart automatically, so one agent lifetime contains many episodes.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

TAU = 0.02  # seconds per step (same as Gym's CartPole)
THETA_LIMIT = 12 * 2 * jnp.pi / 360
X_LIMIT = 2.4
OBS_DIM = 4
ACT_DIM = 1


class PhysParams(NamedTuple):
    gravity: jax.Array
    masscart: jax.Array
    masspole: jax.Array
    length: jax.Array  # half the pole's length, as in Gym
    force_mag: jax.Array
    motor_sign: jax.Array  # +1 normal, -1 motor wired backwards


DEFAULT_PARAMS = PhysParams(
    gravity=jnp.float32(9.8),
    masscart=jnp.float32(1.0),
    masspole=jnp.float32(0.1),
    length=jnp.float32(0.5),
    force_mag=jnp.float32(10.0),
    motor_sign=jnp.float32(1.0),
)

# (low, high) ranges of each parameter. "train" is what evolution / tuning sees;
# "ood" is a wider range used only for testing.
RANGES = {
    "train": dict(gravity=(8.0, 12.0), masscart=(0.5, 2.0), masspole=(0.05, 0.5), length=(0.25, 1.0), force_mag=(6.0, 15.0)),
    "ood": dict(gravity=(6.0, 14.0), masscart=(0.3, 3.0), masspole=(0.05, 1.0), length=(0.15, 1.5), force_mag=(4.0, 20.0)),
}


class EnvState(NamedTuple):
    x: jax.Array
    x_dot: jax.Array
    theta: jax.Array
    theta_dot: jax.Array
    t: jax.Array  # steps since the episode started


def sample_params(key: jax.Array, kind: str = "train", p_reverse: float = 0.5) -> PhysParams:
    r = RANGES[kind]
    ks = jax.random.split(key, 6)

    def u(k, name):
        lo, hi = r[name]
        return jax.random.uniform(k, minval=lo, maxval=hi)

    sign = jnp.where(jax.random.bernoulli(ks[5], p_reverse), -1.0, 1.0)
    return PhysParams(u(ks[0], "gravity"), u(ks[1], "masscart"), u(ks[2], "masspole"),
                      u(ks[3], "length"), u(ks[4], "force_mag"), sign.astype(jnp.float32))


def make_schedule(key: jax.Array, n_segments: int, kind: str = "train", p_reverse: float = 0.5,
                  first_default: bool = True) -> PhysParams:
    """Stacked PhysParams with a leading axis of length n_segments.

    With first_default=True the first segment uses the standard CartPole physics,
    so every lifetime starts from the familiar task and then starts changing.
    """
    params = jax.vmap(lambda k: sample_params(k, kind, p_reverse))(jax.random.split(key, n_segments))
    if first_default:
        params = jax.tree.map(lambda arr, d: arr.at[0].set(d), params, DEFAULT_PARAMS)
    return params


def get_obs(s: EnvState) -> jax.Array:
    return jnp.stack([s.x, s.x_dot, s.theta, s.theta_dot])


def reset(key: jax.Array) -> tuple[jax.Array, EnvState]:
    v = jax.random.uniform(key, (4,), minval=-0.05, maxval=0.05)
    s = EnvState(v[0], v[1], v[2], v[3], jnp.int32(0))
    return get_obs(s), s


def step(key: jax.Array, s: EnvState, action: jax.Array, p: PhysParams, max_episode_steps: int = 500):
    """One step with automatic reset.

    action: scalar in [-1, 1] (clipped). Returns
      obs (after an automatic reset if the episode ended), state, reward,
      fall (episode ended by failure), truncated (episode reached max length).
    reward = 1 for every step the pole stays up, 0 on the step it falls.
    """
    a = jnp.clip(jnp.squeeze(action), -1.0, 1.0)
    force = p.motor_sign * p.force_mag * a
    cos, sin = jnp.cos(s.theta), jnp.sin(s.theta)
    total_mass = p.masscart + p.masspole
    pml = p.masspole * p.length
    temp = (force + pml * s.theta_dot**2 * sin) / total_mass
    theta_acc = (p.gravity * sin - cos * temp) / (p.length * (4.0 / 3.0 - p.masspole * cos**2 / total_mass))
    x_acc = temp - pml * theta_acc * cos / total_mass

    x = s.x + TAU * s.x_dot
    x_dot = s.x_dot + TAU * x_acc
    theta = s.theta + TAU * s.theta_dot
    theta_dot = s.theta_dot + TAU * theta_acc
    t = s.t + 1

    fall = (jnp.abs(x) > X_LIMIT) | (jnp.abs(theta) > THETA_LIMIT)
    truncated = (t >= max_episode_steps) & ~fall
    done = fall | truncated
    reward = 1.0 - fall.astype(jnp.float32)

    new_s = EnvState(x, x_dot, theta, theta_dot, t)
    reset_obs, reset_s = reset(key)
    new_s = jax.tree.map(lambda r, n: jnp.where(done, r, n), reset_s, new_s)
    obs = jnp.where(done, reset_obs, get_obs(EnvState(x, x_dot, theta, theta_dot, t)))
    return obs, new_s, reward, fall, truncated


def segment_params(schedule: PhysParams, i: jax.Array) -> PhysParams:
    return jax.tree.map(lambda a: a[i], schedule)
