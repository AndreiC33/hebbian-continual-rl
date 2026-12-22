# Self-Organizing Synapses for Continual RL

**Can evolved Hebbian networks avoid loss of plasticity?**
Semester project for *Self-Organizing Systems* (2026–2027), Cobzaru Mihai Andrei.

Deep RL agents trained on a changing stream of tasks gradually lose their ability to learn
(*loss of plasticity*, Dohare et al., Nature 2024). This project tests whether networks whose
weights **self-organize** through evolved, local Hebbian rules (Najarro & Risi, NeurIPS 2020)
keep adapting where gradient-trained agents (PPO, PPO + continual backprop) stall.

## How it works

- The network's weights are **not** trained. They start random and change at every step with a
  per-synapse rule: `dw_ij = eta * (A*o_i*o_j + B*o_j + C*o_i + D)`.
- An evolution strategy (OpenAI-ES via [evosax](https://github.com/RobertTLange/evosax)) searches
  the rule coefficients `A, B, C, D, eta`.
- Everything is written in [JAX](https://github.com/jax-ml/jax), so whole populations of agents
  run in parallel (`vmap` + `jit`).

## Status

| Stage | Status |
|---|---|
| Hebbian network + ES pipeline (CartPole pilot) | ✅ done |
| Non-stationary CartPole (changing physics, reversed motor) | ✅ done |
| Continual test protocol + PPO baseline with plasticity metrics | ✅ done |
| Reward-modulated Hebbian rule | ⏳ next |
| PPO + continual backprop baseline | ⏳ |
| Continual experiments on Brax tasks (Colab GPU) | ⏳ |

## Pilot result (CartPole-v1)

Rules evolved for 200 generations (population 128, ~70 s on a laptop CPU). Tested on 100 brand-new
random weight initialisations:

| Condition | Mean return (max 500) |
|---|---|
| Same random weights, plasticity off | 73.2 ± 114.1 |
| Evolved Hebbian rules on | **500.0 ± 0.0** |

![pilot](results/pilot_cartpole.png)

## Continual experiment: non-stationary CartPole

`hcrl/envs.py` is a continuous CartPole whose physics change every *segment*: gravity, cart and pole
mass, pole length and motor strength are redrawn, and with probability 0.5 the motor is **wired
backwards** (a fault that a fixed controller cannot survive). One agent lifetime runs through many
segments without any reset. The main measure is **falls per 1,000 steps** (lower is better).

Protocol:
1. **Evolve** Hebbian rules on short training lifetimes (4 segments × 1,000 steps, a new random
   schedule every generation): `scripts/train_hebbian_ns.py`.
2. **Test** every agent on the same long, held-out schedule (50 segments × 10,240 steps, seed 1000;
   `--kind ood` uses wider physics ranges than training): `scripts/run_continual.py`.
   - `hebbian`: evolved rules, random initial weights, plastic for the whole lifetime
   - `static`: same rules and weights, plasticity off (control)
   - `ppo`: PPO learning online from scratch through the schedule, 8 parallel envs per agent
     (so PPO gets 8× more experience than the Hebbian agent, which makes it a strong baseline). Also logs
     dormant units, effective rank (srank) and weight norm at the end of each segment.

Each run writes `results/continual_<agent>_<kind>.csv` with one row per seed and segment.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1   |   Linux/macOS/WSL: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows this installs CPU-only JAX (fine for development). For GPU runs use Google Colab
(it ships JAX with GPU support; just `pip install gymnax evosax six`) or WSL2 with `pip install -U "jax[cuda12]"`.

## Run

```bash
# pilot
python -m scripts.pilot_cartpole --generations 200
python -m scripts.plot_pilot

# continual experiment
python -m scripts.train_hebbian_ns --generations 300
python -m scripts.run_continual --agent hebbian --rules results/hebbian_ns_rules.npy
python -m scripts.run_continual --agent static  --rules results/hebbian_ns_rules.npy
python -m scripts.run_continual --agent ppo
```

## Repository layout

```
hcrl/hebbian.py     Hebbian network with per-synapse ABCD rules
hcrl/envs.py        non-stationary continuous CartPole + physics schedules
hcrl/lifetime.py    one continual lifetime of a Hebbian agent
hcrl/ppo.py         continual PPO + plasticity metrics (dormant units, srank, weight norm)
scripts/            experiment and plotting scripts
results/            logs, figures, evolved rules
```

## References

- Najarro, E., & Risi, S. (2020). Meta-learning through Hebbian plasticity in random networks. *NeurIPS 33*.
- Salimans, T., Ho, J., Chen, X., Sidor, S., & Sutskever, I. (2017). Evolution strategies as a scalable alternative to reinforcement learning. arXiv:1703.03864.
- Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). Loss of plasticity in deep continual learning. *Nature, 632*, 768–774.
- Abbas, Z., Zhao, R., Modayil, J., White, A., & Machado, M. C. (2023). Loss of plasticity in continual deep reinforcement learning. *CoLLAs 2023*.
- Sokar, G., Agarwal, R., Castro, P. S., & Evci, U. (2023). The dormant neuron phenomenon in deep reinforcement learning. *ICML 2023*.
- Kumar, A., Agarwal, R., Ghosh, D., & Levine, S. (2021). Implicit under-parameterization inhibits data-efficient deep reinforcement learning. *ICLR 2021*.
- Yuan, M., Wang, Q., Ma, G., et al. (2025). Plasticine: Accelerating research in plasticity-motivated deep reinforcement learning. arXiv:2504.17490.
