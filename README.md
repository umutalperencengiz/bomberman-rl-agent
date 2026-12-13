# BombeRLe — a Bomberman RL agent, live in the browser

**Pick HOPE, Linear Q or the rule-based bot, then watch a real tournament in the classic 17 × 17 arena.**

[**Open the live showcase →**](https://umutalperencengiz.github.io/bomberman-rl-agent/)

---

## What this is

The final project for *ML Essentials*: four agents, one classic Bomberman arena, and a reinforcement-learning agent trained to collect coins, dodge crates and survive its own bombs.

There is no human play on the site. You choose which robot to back and how many rounds to run; the arena then runs a real tournament with the trained policies.

The showcase is a static site. It contains:

- **A live tournament** — back HOPE, Linear Q or the rule-based bot against three rule-based opponents. Every round is a real game played by the exported weights, not an animation of a saved result.
- **A recorded round** — seed 19 of HOPE, replayed step by step through the same engine and verified against the saved result.
- **The final scorecard** — the report's Table 8: Linear Q, HOPE, the PyTorch agent and the rule-based baseline, with 95% confidence intervals.
- **The training log** — eleven measured evaluations across rewards, duelling streams, curriculum and opponents, with the report's own effect sizes.
- **Source and downloads** — the submitted HOPE folder, the full training source, the final report and the browser data.

The report's Table 8 is transcribed once in `tools/build_site_data.py`; the replay, the ten boards and the exported HOPE and Linear Q weights are read from files in this repository.

## The honest result

HOPE was the agent submitted to the tournament. It is not the highest raw score: Linear Q edges it, and the two are statistically tied.

Final card — classic arena, three rule-based opponents, 100 rounds on each of ten boards, exploration off. The ± is a 95% t-interval over the ten board means:

| Agent | Mean score / round | Coins / round | Kills / round | Suicides / round | Margin vs best opponent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear Q | **4.995 ± 0.121** | 2.680 | 0.463 | 0.411 | 1.765 |
| **HOPE (submitted)** | **4.831 ± 0.342** | 2.746 | 0.417 | 0.290 | 1.400 |
| Duelling DQN (PyTorch) | 4.246 ± 0.268 | 2.446 | 0.360 | 0.297 | 0.886 |
| rule_based | 3.317 ± 0.247 | 2.247 | 0.214 | 0.528 | — |

HOPE was chosen for its behaviour rather than its scorecard position: roughly one-third fewer suicides than Linear Q, slightly more coins per round, and better spatial control. The score difference is −0.164 with an interval of [−0.435, +0.107], so the report keeps both agents on the same step of the podium.

The recorded round is one game, not an average: seed 19 finishes with **8 points, 3 coins, 1 elimination, 0 suicides and all 400 steps survived**.

The report also records arms that did not work. Training against a fixed three-bot lobby beat a staged curriculum; mixing the number of opponents cost 0.489 and behaved like forgetting; the two largest gains in the project came from reward realignment (+1.866 PyTorch, +1.435 linear), not from adding parameters.

## Run it locally

```bash
git clone https://github.com/umutalperencengiz/bomberman-rl-agent.git
cd bomberman-rl-agent
pip install -r requirements.txt
python main.py play --my-agent HOPE --scenario classic
```

The Python environment needs `pygame`, `numpy` and `torch`. The showcase itself has no runtime dependencies beyond a browser.

## The browser tournament

- HOPE and Linear Q run their real exported NumPy weights, ported to JavaScript with the exact `v1_handcrafted` feature stack, danger map and escape checks. The JavaScript port was checked against Python on 320 state fixtures: max Q difference 2.3 × 10⁻⁵ and zero argmax mismatches.
- All four agents play the original rules: 17 × 17 arena, nine coins, 75% crate density, bomb timer 4, blast radius 3, 400 steps, +1 coin, +5 kill, one hit.
- Each round is seeded by board and round number, so a given setup always plays out the same way.
- Boards are ten classic arenas generated with seeds 100–109; ten rounds cover each board once.
- A round stops early when the robot you backed is knocked out.
- A browser tournament is a demonstration, not the 100 × 10 benchmark. The page labels the live average separately from the report card.
- Only HOPE, Linear Q and the rule-based bot are selectable. The PyTorch weights were never exported for the browser, so that agent is shown in the scorecard only.

## Regenerate the site data

```bash
python tools/build_site_data.py
```

This rebuilds:

- `docs/assets/data/replay.json` and `replay.js` — the recorded seed-19 round
- `docs/assets/data/models.js` and `models.json` — HOPE and Linear Q weights at 8 decimals
- `docs/assets/data/boards.js` and `boards.json` — ten classic boards (seeds 100–109)
- `docs/assets/data/stats.js` — the report scorecard and the eleven measured bars
- `docs/assets/data/source.js` — the vendored source viewer bundle
- `docs/assets/files/` — the report, the HOPE submission and the training archive

To preview the static site:

```bash
cd docs
python -m http.server 8010
```

Then open `http://127.0.0.1:8010/`.

## Repository layout

```
agent_code/        tournament agent submissions, including HOPE
bbrl/              training library: features, rewards, DQN, evaluation
configs/           experiment configurations
replays/           recorded HOPE round
results/           saved result cards next to the recording
tools/             showcase data generator
docs/              static GitHub Pages site
environment.py     authoritative game rules
main.py            entry point: train, evaluate and play
```

## Rules the browser port preserves

- 17 × 17 arena; walls on the border and wherever both coordinates are even.
- Nine coins, 75% crate density, four spawn corners.
- Bomb timer 4, blast radius 3, one-hit elimination.
- 400-step round budget and the 0.5-second action limit.
- +1 per coin, +5 per elimination.

## Credits

Built by **Umut Alperen Cengiz** with **Irmak** for the ML Essentials final project. The original game art and course environment belong to the course project; the browser port and the showcase are part of this repository.

The site is static HTML, CSS and Canvas — no framework, no analytics, no build step at runtime.
