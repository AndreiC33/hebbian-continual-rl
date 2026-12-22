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
                     segment_steps: int, plastic: bool = True, max_episode_steps: int = 500):
    """Run one lifetime over every segment of `schedule`.

    Returns (falls, truncations), each an int array of shape (n_segments,):
    how many episodes ended with a fall / reached the length cap in each segment.
    With plastic=False the random initial weights stay frozen (control condition).
    """
    rules = net.unflatten_rules(flat_rules)
    n_segments = schedule.gravity.shape[0]
    k_w, k_reset, k_run = jax.random.split(key, 3)
    weights = net.init_weights(k_w)
    obs, s = envs.reset(k_reset)

    def segment(carry, xs):
        p, k_seg = xs

        def one_step(c, k):
            obs, s, w, falls, truncs = c
            action, acts = net.forward(w, obs)
            obs, s, _, fall, trunc = envs.step(k, s, action, p, max_episode_steps)
            if plastic:
                w = net.hebbian_update(w, rules, acts)
            return (obs, s, w, falls + fall, truncs + trunc), None

        obs, s, w = carry
        (obs, s, w, falls, truncs), _ = jax.lax.scan(
            one_step, (obs, s, w, jnp.int32(0), jnp.int32(0)), jax.random.split(k_seg, segment_steps))
        return (obs, s, w), (falls, truncs)

    _, (falls, truncs) = jax.lax.scan(segment, (obs, s, weights), (schedule, jax.random.split(k_run, n_segments)))
    return falls, truncs


def falls_per_1k(falls: jax.Array, segment_steps: int) -> jax.Array:
    """Falls per 1,000 steps: the main performance measure (lower is better, 0 is perfect)."""
    return 1000.0 * falls / segment_steps
