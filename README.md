# BombeRLe — a Bomberman RL agent, live in the browser

**Play the original 17 × 17 arena, watch a real recorded round, and read the experiment log behind a NumPy DQN.**

[**Open the live showcase →**](https://umutalperencengiz.github.io/bomberman-rl-agent/)

---

## What this is

The final project for *ML Essentials*: four agents, one classic Bomberman arena, and a reinforcement-learning agent trained to collect coins, dodge crates and survive its own bombs.

The showcase is a static site. It contains:

- **A playable arena** — you versus three ports of the original rule-based agents, same arena, same bomb timer, same one-hit rules.
- **A recorded round** — seed 19 of `irmak_umut`, replayed step by step through the same engine and verified against the saved result.
- **The real scorecard** — baseline, dueling DQN, candidate and tabular Q-learning on the final EK-2 card.
- **The training ladder** — thirteen EK-2 configurations from E15 to E19, with mean score and standard error.
- **Source and downloads** — the exact agent code, the final report, and the full training archive.

No result on the page is hand-typed. `tools/build_site_data.py` reads the repository's run artifacts and generates the data files the site renders.

## The honest result

The learned agents collect coins. They still trail the hand-coded baseline on raw score, and the candidate's main failure mode is standing next to its own blast.

Final EK-2 card — classic arena, three rule-based opponents, 100 rounds across 10 seeds:

| Agent | Mean score / round | Coins / round | Suicide rate | Survival (steps) |
| --- | ---: | ---: | ---: | ---: |
| Rule-based baseline | **5.041** | 3.10 | 20.0% | 289 |
| Dueling DQN | 4.857 | 2.83 | 29.9% | 273 |
| **DQN candidate (`irmak_umut`)** | **4.525** | 2.58 | 28.7% | 321 |
| Q-learned | 2.912 | 2.03 | 39.4% | 289 |

The recorded round is the candidate at its best, not its average: seed 19 finishes with **13 points, 3 coins, 2 eliminations, 0 suicides and all 400 steps survived**.

## Play locally

```bash
git clone https://github.com/umutalperencengiz/bomberman-rl-agent.git
cd bomberman-rl-agent
pip install -r requirements.txt
python main.py play --my-agent irmak_umut --scenario classic
```

The Python environment needs `pygame`, `numpy` and `torch`. The showcase itself has no runtime dependencies beyond a browser.

## Regenerate the site data

```bash
python tools/build_site_data.py
```

This rebuilds:

- `docs/assets/data/replay.json` and `replay.js` — the recorded seed-19 round
- `docs/assets/data/stats.js` — final scorecard and EK-2 experiment summaries
- `docs/assets/data/source.js` — the six-file source viewer bundle
- `docs/assets/files/bomberman-rl-source.zip` — the training archive

To preview the static site:

```bash
cd docs
python -m http.server 8010
```

Then open `http://127.0.0.1:8010/`.

## Repository layout

```
agent_code/        tournament agent submissions
bbrl/              training library: features, rewards, DQN, evaluation
configs/           experiment configurations
runs/              training summaries and EK-2 evaluation cards
replays/           recorded candidate rounds
tools/             showcase data generator
docs/              static GitHub Pages site
environment.py     authoritative game rules
main.py            entry point: train, evaluate and play
```

## Rules the browser port preserves

- 17 × 17 arena; walls on the border and on every even coordinate.
- Nine coins, 75% crate density, four spawn corners.
- Bomb timer 4, blast radius 3, one-hit death.
- 400-step round budget.
- +1 per coin, +5 per elimination.

## Credits

Built by **Umut Alperen Cengiz** with **Irmak** for the ML Essentials final project. The original game art and course environment belong to the course project; the browser port and the showcase are part of this repository.

The site is static HTML, CSS and Canvas — no framework, no analytics, no build step at runtime.
