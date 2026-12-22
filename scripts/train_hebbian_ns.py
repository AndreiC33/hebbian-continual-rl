"""Evolve Hebbian rules for the non-stationary CartPole.

Each generation, every member of the population lives through the SAME short
training lifetime (a few segments with randomly changing physics) starting
from the SAME random weights (common random numbers). Fitness = minus the
falls per 1,000 steps. A new training lifetime is drawn every generation, so the
rules must work for changes in general, not for one fixed sequence.

The long test (many more changes, held-out schedule) is done by run_continual.py.

Run from the repository root:
    python -m scripts.train_hebbian_ns
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
from evosax.algorithms import Open_ES

from hcrl import HebbianNet, envs
from hcrl.lifetime import falls_per_1k, hebbian_lifetime


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generations", type=int, default=300)
    p.add_argument("--pop", type=int, default=128)
    p.add_argument("--inits", type=int, default=2, help="random weight inits (lifetimes) per fitness evaluation")
    p.add_argument("--segments", type=int, default=4, help="physics changes in one training lifetime")
    p.add_argument("--segment-steps", type=int, default=1000)
    p.add_argument("--p-reverse", type=float, default=0.5, help="probability that a segment has the motor reversed")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--sigma", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", type=str, default="hebbian_ns")
    p.add_argument("--out", type=str, default="results")
    args = p.parse_args()

    net = HebbianNet((envs.OBS_DIM, args.hidden, args.hidden, envs.ACT_DIM))
    print(f"Evolved rule parameters: {net.num_rule_params}")

    def lifetime_score(genome, k_life, schedule):
        falls, _ = hebbian_lifetime(net, genome, k_life, schedule, args.segment_steps)
        return -jnp.mean(falls_per_1k(falls, args.segment_steps))

    def fitness_one(genome, k_lives, schedule):
        return jnp.mean(jax.vmap(lifetime_score, in_axes=(None, 0, None))(genome, k_lives, schedule))

    eval_pop = jax.jit(jax.vmap(fitness_one, in_axes=(0, None, None)))
    make_sched = jax.jit(lambda k: envs.make_schedule(k, args.segments, "train", args.p_reverse))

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
    log, t0 = [], time.time()
    for gen in range(args.generations):
        key, k_ask, k_sched, k_lives, k_tell = jax.random.split(key, 5)
        pop, state = strategy.ask(k_ask, state, params)
        schedule = make_sched(k_sched)
        fit = eval_pop(pop, jax.random.split(k_lives, args.inits), schedule)
        state, _ = strategy.tell(k_tell, pop, -fit, state, params)  # evosax minimises
        log.append((gen, float(-fit.mean()), float(-fit.max())))
        if gen % 10 == 0 or gen == args.generations - 1:
            print(f"gen {gen:4d} | falls/1k steps: pop mean {-fit.mean():6.2f}, best {-fit.max():6.2f} | {time.time() - t0:6.1f}s")

    rules = strategy.get_mean(state)
    jnp.save(out / f"{args.name}_rules.npy", rules)
    with open(out / f"{args.name}_train_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "mean_falls_per_1k", "best_falls_per_1k"])
        w.writerows(log)
    print(f"Saved {out / (args.name + '_rules.npy')} and the training log")


if __name__ == "__main__":
    main()
