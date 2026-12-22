"""Hebbian network with evolved per-synapse ABCD plasticity rules (JAX).

Follows the idea of Najarro & Risi (NeurIPS 2020): the network's weights are
NOT optimized directly. They start random at the beginning of every episode and
change at every time step according to a local Hebbian rule

    dw_ij = eta_ij * (A_ij * o_i * o_j + B_ij * o_j + C_ij * o_i + D_ij)

where o_j is the pre-synaptic activity and o_i the post-synaptic activity.
Only the rule coefficients (A, B, C, D, eta) for every synapse are evolved.

Caution about D: it changes a weight at every step regardless of activity. With
the per-step weight normalization, a strong D drives the weights to a fixed,
evolved pattern, i.e. a hard-coded controller rather than self-organization.
Ablations showed exactly this for rules evolved WITH D (keeping only D gave the
same performance). use_d=False removes it, so every weight change depends on the
activity of the neurons the synapse connects.

Reward-modulated variant (modulated=True): a slow neuromodulatory "stress"
signal s(t) in [0, 1] rises when the agent keeps failing (it is computed from a
running average of the reward, see lifetime.py). It shifts every synapse's
correlation coefficient, so the rule itself changes under stress:

    dw_ij = eta_ij * ((A_ij + M_ij * s(t)) o_i o_j + B_ij o_j + C_ij o_i + D_ij)

M_ij is a sixth evolved coefficient per synapse. With M = 0 the rule is the plain
Hebbian rule, so evolution decides how much the reward is used.

(A first version added a reward-gated eligibility-trace term on top of the plain
rule instead. It had no effect: the plain Hebbian dynamics pull the weights back
to the same pattern within a few steps, so an additive term cannot move the
network to a different controller. Changing the rule itself can.)
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp

N_RULE_COEFFS = 5  # A, B, C, D, eta
N_RULE_COEFFS_MOD = 6  # A, B, C, D, eta, M


class HebbianNet(NamedTuple):
    """Static description of the network architecture."""

    layer_sizes: Sequence[int]  # e.g. (4, 32, 32, 2)
    modulated: bool = False  # True: reward-modulated (stress) rule
    use_d: bool = True  # False: drop the constant term D, so weights change only with neural activity
    ablate: str = ""  # coefficients to zero at run time, e.g. "ABC" (keeps only D): a control

    @property
    def n_coeffs(self) -> int:
        return N_RULE_COEFFS_MOD if self.modulated else N_RULE_COEFFS

    @property
    def weight_shapes(self) -> list[tuple[int, int]]:
        return [(n_in, n_out) for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:])]

    @property
    def num_synapses(self) -> int:
        return sum(a * b for a, b in self.weight_shapes)

    @property
    def num_rule_params(self) -> int:
        """Length of the flat vector of evolved rule coefficients."""
        return self.n_coeffs * self.num_synapses

    # ------------------------------------------------------------------ #
    def unflatten_rules(self, flat: jax.Array) -> list[jax.Array]:
        """Flat genome -> list of per-layer rule tensors of shape (n_coeffs, n_in, n_out)."""
        rules, i = [], 0
        for n_in, n_out in self.weight_shapes:
            size = self.n_coeffs * n_in * n_out
            r = flat[i : i + size].reshape(self.n_coeffs, n_in, n_out)
            zero = [3] if not self.use_d else []
            zero += ["ABCD".index(c) for c in self.ablate]
            if zero:
                r = r.at[jnp.array(sorted(set(zero)))].set(0.0)
            rules.append(r)
            i += size
        return rules

    def init_weights(self, key: jax.Array, scale: float = 0.1) -> list[jax.Array]:
        """Fresh random weights, U[-scale, scale], drawn at the start of each lifetime."""
        keys = jax.random.split(key, len(self.weight_shapes))
        return [jax.random.uniform(k, s, minval=-scale, maxval=scale) for k, s in zip(keys, self.weight_shapes)]

    def forward(self, weights: list[jax.Array], obs: jax.Array) -> tuple[jax.Array, list[jax.Array]]:
        """Returns the output and the activations of every layer (needed by the rule)."""
        acts = [jnp.tanh(obs)]
        x = acts[0]
        for w in weights:
            x = jnp.tanh(x @ w)
            acts.append(x)
        return x, acts

    def hebbian_update(
        self,
        weights: list[jax.Array],
        rules: list[jax.Array],
        acts: list[jax.Array],
        normalize: bool = True,
    ) -> list[jax.Array]:
        """Apply the ABCD rule to every synapse using only local pre/post activity."""
        new_weights = []
        for w, r, pre, post in zip(weights, rules, acts[:-1], acts[1:]):
            A, B, C, D, eta = r[:5]
            pre_ = pre[:, None]   # o_j, shape (n_in, 1)
            post_ = post[None, :]  # o_i, shape (1, n_out)
            dw = eta * (A * pre_ * post_ + B * pre_ + C * post_ + D)
            w = w + dw
            if normalize:
                # Keeps the self-organizing dynamics bounded (Hebbian learning alone can run away).
                w = w / (jnp.max(jnp.abs(w)) + 1e-8)
            new_weights.append(w)
        return new_weights

    def modulated_update(
        self,
        weights: list[jax.Array],
        rules: list[jax.Array],
        acts: list[jax.Array],
        stress: jax.Array,
        normalize: bool = True,
    ) -> list[jax.Array]:
        """Hebbian update whose correlation coefficient is shifted by the stress signal."""
        new_w = []
        for w, r, pre, post in zip(weights, rules, acts[:-1], acts[1:]):
            A, B, C, D, eta, M = r
            pre_ = pre[:, None]
            post_ = post[None, :]
            dw = eta * ((A + M * stress) * pre_ * post_ + B * pre_ + C * post_ + D)
            w = w + dw
            if normalize:
                w = w / (jnp.max(jnp.abs(w)) + 1e-8)
            new_w.append(w)
        return new_w
