"""Continual test: one long lifetime with many physics changes, same schedule for every agent.

Agents:
  hebbian   evolved rules (from train_hebbian_ns.py), weights random at the start, plastic all lifetime
  modulated reward-modulated evolved rules (train_hebbian_ns.py --modulated)
  static    same evolved rules and random weights, plasticity switched off (control)
  ppo       PPO learning online from scratch through the whole schedule

Writes one CSV row per (agent seed, segment) to results/continual_<agent>_<kind>[_<tag>].csv.

Examples (from the repository root):
    python -m scripts.run_continual --agent hebbian --rules results/hebbian_ns_rules.npy
    python -m scripts.run_continual --agent ppo
    python -m scripts.run_continual --agent modulated --rules results/hebbian_mod_ns_rules.npy
    python -m scripts.run_continual --agent ppo --segments 200 --tag long
    python -m scripts.run_continual --agent hebbian --rules results/hebbian_ns_rules.npy --ablate ABC   # control
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hcrl import HebbianNet, envs
from hcrl.lifetime import hebbian_lifetime
from hcrl.ppo import PPOConfig, make_continual_ppo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["hebbian", "modulated", "static", "ppo"], required=True)
    p.add_argument("--rules", type=str, default="results/hebbian_ns_rules.npy")
    p.add_argument("--hidden", type=int, default=32, help="Hebbian net hidden size (must match training)")
    p.add_argument("--no-d", action="store_true", help="rules were trained with --no-d")
    p.add_argument("--ablate", type=str, default="", help="zero these coefficients at test time, e.g. ABC (control: only D)")
    p.add_argument("--segments", type=int, default=50)
    p.add_argument("--segment-steps", type=int, default=10240, help="steps per segment (multiple of 128 for PPO)")
    p.add_argument("--kind", choices=["train", "ood"], default="train", help="range of physics changes")
    p.add_argument("--p-reverse", type=float, default=0.5)
    p.add_argument("--schedule-seed", type=int, default=1000, help="held-out: different from any training seed")
    p.add_argument("--seeds", type=int, default=5, help="independent agent seeds")
    p.add_argument("--ppo-envs", type=int, default=8)
    p.add_argument("--baseline-rate", type=float, default=0.02, help="must match training (modulated)")
    p.add_argument("--stress-gain", type=float, default=25.0, help="must match training (modulated)")
    p.add_argument("--tag", type=str, default="", help="added to the output file name, e.g. long")
    p.add_argument("--out", type=str, default="results")
    args = p.parse_args()

    schedule = envs.make_schedule(jax.random.key(args.schedule_seed), args.segments, args.kind, args.p_reverse)
    agent_keys = jax.random.split(jax.random.key(7), args.seeds)
    t0 = time.time()

    if args.agent in ("hebbian", "modulated", "static"):
        net = HebbianNet((envs.OBS_DIM, args.hidden, args.hidden, envs.ACT_DIM), modulated=args.agent == "modulated",
                         use_d=not args.no_d, ablate=args.ablate.upper())
        rules = jnp.load(args.rules)
        if rules.shape[0] != net.num_rule_params:
            raise SystemExit(f"{args.rules} has {rules.shape[0]} parameters, the {args.agent} net needs "
                             f"{net.num_rule_params}: use rules trained for this agent (and the same --hidden).")
        run = jax.jit(jax.vmap(lambda k: hebbian_lifetime(net, rules, k, schedule, args.segment_steps,
                                                          plastic=args.agent != "static",
                                                          baseline_rate=args.baseline_rate,
                                                          stress_gain=args.stress_gain)))
        falls, truncs = run(agent_keys)
        per_seg = {"falls": falls, "truncations": truncs}
        steps_per_seg = args.segment_steps
    else:
        cfg = PPOConfig(num_envs=args.ppo_envs)
        run = jax.jit(jax.vmap(make_continual_ppo(cfg, args.segment_steps), in_axes=(0, None)))
        per_seg = run(agent_keys, schedule)
        steps_per_seg = args.segment_steps * cfg.num_envs  # falls are summed over the parallel envs
    per_seg = jax.tree.map(np.asarray, per_seg)
    print(f"Done in {time.time() - t0:.1f}s")

    sched = jax.tree.map(np.asarray, schedule)
    extra = [k for k in per_seg if k not in ("falls", "truncations")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = ("_nod" if args.no_d else "") + (f"_ablate{args.ablate.upper()}" if args.ablate else "")
    suffix += f"_{args.tag}" if args.tag else ""
    path = out / f"continual_{args.agent}_{args.kind}{suffix}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "seed", "segment", *envs.PhysParams._fields, "falls_per_1k", "successes_per_1k", *extra])
        for s in range(args.seeds):
            for i in range(args.segments):
                phys = [round(float(getattr(sched, name)[i]), 4) for name in envs.PhysParams._fields]
                fp = 1000 * per_seg["falls"][s, i] / steps_per_seg
                sp = 1000 * per_seg["truncations"][s, i] / steps_per_seg
                w.writerow([args.agent, s, i, *phys, round(float(fp), 4), round(float(sp), 4),
                            *[round(float(per_seg[k][s, i]), 4) for k in extra]])

    fp_all = 1000 * per_seg["falls"] / steps_per_seg
    rev = sched.motor_sign < 0
    third = max(args.segments // 3, 1)
    print(f"Falls per 1k steps (lower is better), mean over {args.seeds} seeds:")
    print(f"  first {third} segments: {fp_all[:, :third].mean():.2f} | last {third} segments: {fp_all[:, -third:].mean():.2f}")
    print(f"  normal motor: {fp_all[:, ~rev].mean():.2f} | reversed motor: {fp_all[:, rev].mean():.2f}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
