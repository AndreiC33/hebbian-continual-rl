"""One continual 'lifetime' of a Hebbian agent in the non-stationary CartPole.

The weights are random at the start of the lifetime and are updated by the
Hebbian rules at every step. They are NOT reset between episodes or when the
physics change: the agent has to keep re-organizing its own weights.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import envs
from .hebbian import HebbianNet


def hebbian_lifetime(net: HebbianNet, flat_rules: jax.Array, key: jax.Array, schedule: envs.PhysParams,
                     segment_steps: int, plastic: bool = True, max_episode_steps: int = 500,
                     baseline_rate: float = 0.02, stress_gain: float = 25.0):
    """Run one lifetime over every segment of `schedule`.

    Returns (falls, truncations), each an int array of shape (n_segments,):
    how many episodes ended with a fall / reached the length cap in each segment.
    With plastic=False the random initial weights stay frozen (control condition).

    If net.modulated, the reward-modulated rule is used with the stress signal
    s(t) = tanh(stress_gain * (1 - rbar(t))), where rbar is a running average of
    the reward (rate baseline_rate, about the last 50 steps). Balancing well
    (a fall every ~500 steps) gives s ~ 0.05; falling every ~25 steps gives s ~ 0.75.
    """
    rules = net.unflatten_rules(flat_rules)
    n_segments = schedule.gravity.shape[0]
    k_w, k_reset, k_run = jax.random.split(key, 3)
    weights = net.init_weights(k_w)
    obs, s = envs.reset(k_reset)

    def segment(carry, xs):
        p, k_seg = xs

        def one_step(c, k):
            obs, s, w, rbar, falls, truncs = c
            action, acts = net.forward(w, obs)
            obs, s, r, fall, trunc = envs.step(k, s, action, p, max_episode_steps)
            rbar = rbar + baseline_rate * (r - rbar)
            if plastic and net.modulated:
                stress = jnp.tanh(stress_gain * (1.0 - rbar))
                w = net.modulated_update(w, rules, acts, stress)
            elif plastic:
                w = net.hebbian_update(w, rules, acts)
            return (obs, s, w, rbar, falls + fall, truncs + trunc), None

        obs, s, w, rbar = carry
        (obs, s, w, rbar, falls, truncs), _ = jax.lax.scan(
            one_step, (obs, s, w, rbar, jnp.int32(0), jnp.int32(0)), jax.random.split(k_seg, segment_steps))
        return (obs, s, w, rbar), (falls, truncs)

    init = (obs, s, weights, jnp.float32(1.0))
    _, (falls, truncs) = jax.lax.scan(segment, init, (schedule, jax.random.split(k_run, n_segments)))
    return falls, truncs


def falls_per_1k(falls: jax.Array, segment_steps: int) -> jax.Array:
    """Falls per 1,000 steps: the main performance measure (lower is better, 0 is perfect)."""
    return 1000.0 * falls / segment_steps
