"""Evolve Hebbian rules for the non-stationary CartPole.

Each generation, every member of the population lives through the SAME short
training lifetime (a few segments with randomly changing physics) starting
from the SAME random weights (common random numbers). Fitness = minus the
falls per 1,000 steps. A new training lifetime is drawn every generation, so the
rules must work for changes in general, not for one fixed sequence.

Because that training score depends on how many reversed-motor segments a
generation happened to draw, every --val-every generations the current rules are
also scored on one FIXED validation lifetime (motor direction alternating, seed
999, separate from the test seed). The rules with the best validation score are
saved as <name>_rules.npy, the final ones as <name>_rules_last.npy.

The long test (many more changes, held-out schedule) is done by run_continual.py.

Run from the repository root:
    python -m scripts.train_hebbian_ns                  # plain Hebbian rule
    python -m scripts.train_hebbian_ns --modulated      # reward-modulated (stress) rule
    python -m scripts.train_hebbian_ns --no-d           # without the constant term D
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from evosax.algorithms import Open_ES

from hcrl import HebbianNet, envs
from hcrl.lifetime import falls_per_1k, hebbian_lifetime


def validation_schedule(n_segments: int) -> envs.PhysParams:
    """Fixed schedule: standard physics first, then random physics with the motor
    alternating reversed / normal, so every validation score covers both."""
    sched = envs.make_schedule(jax.random.key(999), n_segments, "train")
    signs = jnp.where(jnp.arange(n_segments) % 2 == 1, -1.0, 1.0).astype(jnp.float32)
    return sched._replace(motor_sign=signs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modulated", action="store_true", help="evolve the reward-modulated (stress) rule")
    p.add_argument("--no-d", action="store_true", help="drop the constant term D (activity-dependent rule only)")
    p.add_argument("--generations", type=int, default=300)
    p.add_argument("--pop", type=int, default=128)
    p.add_argument("--inits", type=int, default=2, help="random weight inits (lifetimes) per fitness evaluation")
    p.add_argument("--segments", type=int, default=4, help="physics changes in one training lifetime")
    p.add_argument("--segment-steps", type=int, default=1000)
    p.add_argument("--p-reverse", type=float, default=0.5, help="probability that a segment has the motor reversed")
    p.add_argument("--baseline-rate", type=float, default=0.02, help="running-average rate of the reward (modulated rule)")
    p.add_argument("--stress-gain", type=float, default=25.0, help="scale of the stress signal (modulated rule)")
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--val-segments", type=int, default=12)
    p.add_argument("--val-inits", type=int, default=4)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--sigma", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", type=str, default=None, help="default: hebbian_ns or hebbian_mod_ns")
    p.add_argument("--out", type=str, default="results")
    args = p.parse_args()
    name = args.name or ("hebbian_mod_ns" if args.modulated else "hebbian_ns") + ("_nod" if args.no_d else "")

    net = HebbianNet((envs.OBS_DIM, args.hidden, args.hidden, envs.ACT_DIM), modulated=args.modulated, use_d=not args.no_d)
    print(f"Rule: {'reward-modulated' if args.modulated else 'plain Hebbian'}{' without D' if args.no_d else ''} "
          f"| evolved parameters: {net.num_rule_params}")

    def lifetime_falls(genome, k_life, schedule):
        falls, _ = hebbian_lifetime(net, genome, k_life, schedule, args.segment_steps,
                                    baseline_rate=args.baseline_rate, stress_gain=args.stress_gain)
        return falls_per_1k(falls, args.segment_steps)  # (n_segments,)

    def fitness_one(genome, k_lives, schedule):
        return -jnp.mean(jax.vmap(lifetime_falls, in_axes=(None, 0, None))(genome, k_lives, schedule))

    eval_pop = jax.jit(jax.vmap(fitness_one, in_axes=(0, None, None)))
    make_sched = jax.jit(lambda k: envs.make_schedule(k, args.segments, "train", args.p_reverse))

    val_sched = validation_schedule(args.val_segments)
    val_rev = np.asarray(val_sched.motor_sign) < 0  # numpy mask: fixed, known before jit
    val_keys = jax.random.split(jax.random.key(4242), args.val_inits)

    @jax.jit
    def validate(genome):
        fp = jax.vmap(lifetime_falls, in_axes=(None, 0, None))(genome, val_keys, val_sched)  # (inits, segments)
        return fp.mean(), fp[:, ~val_rev].mean(), fp[:, val_rev].mean()

    strategy = Open_ES(
        population_size=args.pop,
        solution=jnp.zeros(net.num_rule_params),
        optimizer=optax.adam(args.lr),
        std_schedule=optax.constant_schedule(args.sigma),
    )
    params = strategy.default_params
    key = jax.random.key(args.seed)
    key, k_init = jax.random.split(key)
    state = strategy.init(k_init, jnp.zeros(net.num_rule_params), params)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log, val_log = [], []
    best_val, best_gen, best_rules = float("inf"), -1, None
    t0 = time.time()
    for gen in range(args.generations):
        key, k_ask, k_sched, k_lives, k_tell = jax.random.split(key, 5)
        pop, state = strategy.ask(k_ask, state, params)
        schedule = make_sched(k_sched)
        fit = eval_pop(pop, jax.random.split(k_lives, args.inits), schedule)
        state, _ = strategy.tell(k_tell, pop, -fit, state, params)  # evosax minimises
        log.append((gen, float(-fit.mean()), float(-fit.max())))

        if gen % args.val_every == 0 or gen == args.generations - 1:
            rules = strategy.get_mean(state)
            v_all, v_norm, v_rev = (float(x) for x in validate(rules))
            val_log.append((gen, v_all, v_norm, v_rev))
            flag = ""
            if v_all < best_val:
                best_val, best_gen, best_rules = v_all, gen, rules
                flag = "  <- best"
            print(f"gen {gen:4d} | train {-fit.mean():6.2f} | validation falls/1k: all {v_all:6.2f}, "
                  f"normal {v_norm:6.2f}, reversed {v_rev:6.2f} | {time.time() - t0:6.1f}s{flag}")

    jnp.save(out / f"{name}_rules.npy", best_rules)
    jnp.save(out / f"{name}_rules_last.npy", strategy.get_mean(state))
    with open(out / f"{name}_train_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "mean_falls_per_1k", "best_falls_per_1k"])
        w.writerows(log)
    with open(out / f"{name}_val_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "val_falls_per_1k", "val_normal_motor", "val_reversed_motor"])
        w.writerows(val_log)
    print(f"Best validation score {best_val:.2f} at generation {best_gen}: saved {out / (name + '_rules.npy')}")


if __name__ == "__main__":
    main()
