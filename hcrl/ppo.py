"""Continual PPO (gradient-based baseline) for the non-stationary CartPole.

PPO trains online, with no resets, across the whole sequence of physics changes,
exactly like the Hebbian agent lives through them. At the end of every segment
we also record the standard loss-of-plasticity measures:

  * dormant units: hidden units that are (almost) never active (Sokar et al., 2023);
  * effective rank (srank) of the last hidden layer (Kumar et al., 2021);
  * weight norm (Dohare et al., 2024 report weights growing as plasticity is lost).

Written in plain JAX (no Flax) so every line is visible.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from . import envs


class PPOConfig(NamedTuple):
    num_envs: int = 8          # parallel copies of the world, all with the same physics
    rollout_len: int = 128     # steps per env between updates
    epochs: int = 4
    minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    hidden: int = 64
    dormant_tau: float = 0.025


# ------------------------------------------------------------------ networks
def _init_mlp(key, sizes, last_scale):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for i, (k, n_in, n_out) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        scale = last_scale if i == len(sizes) - 2 else jnp.sqrt(2.0)
        w = jax.nn.initializers.orthogonal(scale)(k, (n_in, n_out))
        layers.append({"w": w, "b": jnp.zeros(n_out)})
    return layers


def init_params(key, cfg: PPOConfig):
    ka, kc = jax.random.split(key)
    sizes = [envs.OBS_DIM, cfg.hidden, cfg.hidden]
    return {
        "actor": _init_mlp(ka, sizes + [envs.ACT_DIM], 0.01),
        "critic": _init_mlp(kc, sizes + [1], 1.0),
        "log_std": jnp.zeros(envs.ACT_DIM),
    }


def mlp(layers, x, return_hidden=False):
    hidden = []
    for layer in layers[:-1]:
        x = jax.nn.relu(x @ layer["w"] + layer["b"])
        hidden.append(x)
    out = x @ layers[-1]["w"] + layers[-1]["b"]
    return (out, hidden) if return_hidden else out


def log_prob(mean, log_std, a):
    return jnp.sum(-0.5 * ((a - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


# ------------------------------------------------------------------ plasticity metrics
def dormant_fraction(h, tau):
    """h: (batch, units) ReLU activations. A unit is dormant if its mean activation,
    relative to the layer average, is <= tau."""
    score = h.mean(0) / (h.mean() + 1e-8)
    return jnp.mean(score <= tau)


def effective_rank(h, delta=0.01):
    """srank: smallest k whose top-k singular values hold (1 - delta) of the total."""
    s = jnp.linalg.svd(h, compute_uv=False)
    cum = jnp.cumsum(s) / (jnp.sum(s) + 1e-8)
    return jnp.sum(cum < 1.0 - delta) + 1


def plasticity_metrics(params, obs_batch, cfg: PPOConfig):
    _, ha = mlp(params["actor"], obs_batch, return_hidden=True)
    _, hc = mlp(params["critic"], obs_batch, return_hidden=True)
    wnorm = jnp.sqrt(sum(jnp.sum(l["w"] ** 2) for l in params["actor"] + params["critic"]))
    return {
        "dormant_actor": jnp.mean(jnp.stack([dormant_fraction(h, cfg.dormant_tau) for h in ha])),
        "dormant_critic": jnp.mean(jnp.stack([dormant_fraction(h, cfg.dormant_tau) for h in hc])),
        "srank_actor": effective_rank(ha[-1]),
        "srank_critic": effective_rank(hc[-1]),
        "weight_norm": wnorm,
    }


# ------------------------------------------------------------------ training
class Transition(NamedTuple):
    obs: jax.Array
    action: jax.Array
    logp: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array


def make_continual_ppo(cfg: PPOConfig, segment_steps: int, max_episode_steps: int = 500):
    """Returns a function run(key, schedule) -> dict of per-segment arrays."""
    assert segment_steps % cfg.rollout_len == 0, "segment_steps must be a multiple of rollout_len"
    updates_per_segment = segment_steps // cfg.rollout_len
    batch_size = cfg.num_envs * cfg.rollout_len
    mb_size = batch_size // cfg.minibatches
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))
    env_step = jax.vmap(envs.step, in_axes=(0, 0, 0, None, None))

    def loss_fn(params, b):
        mean = mlp(params["actor"], b["obs"])
        logp = log_prob(mean, params["log_std"], b["action"])
        ratio = jnp.exp(logp - b["logp"])
        adv = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-8)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv).mean()
        v = mlp(params["critic"], b["obs"]).squeeze(-1)
        v_clip = b["value"] + jnp.clip(v - b["value"], -cfg.clip_eps, cfg.clip_eps)
        vf = 0.5 * jnp.maximum((v - b["ret"]) ** 2, (v_clip - b["ret"]) ** 2).mean()
        ent = jnp.sum(params["log_std"] + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
        return pg + cfg.vf_coef * vf - cfg.ent_coef * ent

    def update(params, opt_state, traj, last_value, key):
        # GAE: a fall or a cut episode stops the bootstrap
        def gae_step(carry, t):
            gae, next_v = carry
            delta = t.reward + cfg.gamma * next_v * (1 - t.done) - t.value
            gae = delta + cfg.gamma * cfg.gae_lambda * (1 - t.done) * gae
            return (gae, t.value), gae

        _, adv = jax.lax.scan(gae_step, (jnp.zeros(cfg.num_envs), last_value), traj, reverse=True)
        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        data = {"obs": flat(traj.obs), "action": flat(traj.action), "logp": flat(traj.logp),
                "value": flat(traj.value), "adv": flat(adv), "ret": flat(adv + traj.value)}

        def epoch(carry, k):
            params, opt_state = carry
            perm = jax.random.permutation(k, batch_size)
            mbs = jax.tree.map(lambda x: x[perm].reshape((cfg.minibatches, mb_size) + x.shape[1:]), data)

            def mb_step(c, mb):
                p, o = c
                grads = jax.grad(loss_fn)(p, mb)
                upd, o = tx.update(grads, o, p)
                return (optax.apply_updates(p, upd), o), None

            (params, opt_state), _ = jax.lax.scan(mb_step, (params, opt_state), mbs)
            return (params, opt_state), None

        (params, opt_state), _ = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, cfg.epochs))
        return params, opt_state

    def run(key, schedule):
        k_init, k_reset, k_run = jax.random.split(key, 3)
        params = init_params(k_init, cfg)
        opt_state = tx.init(params)
        obs, env_s = jax.vmap(envs.reset)(jax.random.split(k_reset, cfg.num_envs))
        n_segments = schedule.gravity.shape[0]

        def segment(carry, xs):
            p, k_seg = xs

            def one_update(c, k):
                params, opt_state, obs, env_s, _ = c
                k_roll, k_upd = jax.random.split(k)

                def one_step(c2, k2):
                    obs, env_s = c2
                    k_act, k_env = jax.random.split(k2)
                    mean = mlp(params["actor"], obs)
                    a = mean + jnp.exp(params["log_std"]) * jax.random.normal(k_act, mean.shape)
                    value = mlp(params["critic"], obs).squeeze(-1)
                    obs2, env_s2, r, fall, trunc = env_step(jax.random.split(k_env, cfg.num_envs), env_s, a, p, max_episode_steps)
                    t = Transition(obs, a, log_prob(mean, params["log_std"], a), value, r, (fall | trunc).astype(jnp.float32))
                    return (obs2, env_s2), (t, fall.sum(), trunc.sum())

                (obs, env_s), (traj, falls, truncs) = jax.lax.scan(
                    one_step, (obs, env_s), jax.random.split(k_roll, cfg.rollout_len))
                last_value = mlp(params["critic"], obs).squeeze(-1)
                params, opt_state = update(params, opt_state, traj, last_value, k_upd)
                return (params, opt_state, obs, env_s, traj.obs), (falls.sum(), truncs.sum())

            params, opt_state, obs, env_s, last_obs = carry
            (params, opt_state, obs, env_s, last_obs), (falls, truncs) = jax.lax.scan(
                one_update, (params, opt_state, obs, env_s, last_obs), jax.random.split(k_seg, updates_per_segment))
            metrics = plasticity_metrics(params, last_obs.reshape(-1, envs.OBS_DIM), cfg)
            out = {"falls": falls.sum(), "truncations": truncs.sum(), **metrics}
            return (params, opt_state, obs, env_s, last_obs), out

        last_obs0 = jnp.zeros((cfg.rollout_len, cfg.num_envs, envs.OBS_DIM))
        _, per_segment = jax.lax.scan(segment, (params, opt_state, obs, env_s, last_obs0),
                                      (schedule, jax.random.split(k_run, n_segments)))
        return per_segment

    return run
