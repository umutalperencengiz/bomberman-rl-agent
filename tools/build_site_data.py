"""Build the generated data and downloads for the BombeRLe showcase.

Usage (from the repository root):

    python tools/build_site_data.py

The script reads the submitted HOPE model, the linear baseline, a real
recorded HOPE round and the final report figures, then writes:

    docs/assets/data/replay.json   a real 400-step HOPE round (seed 19)
    docs/assets/data/replay.js     the same round as a JS bundle
    docs/assets/data/models.js     HOPE and linear weights for the browser
    docs/assets/data/models.json   the same weights, for tests
    docs/assets/data/boards.js     ten real classic boards for the tournament
    docs/assets/data/boards.json   the same boards, for tests
    docs/assets/data/stats.js      the final report card and experiment bars
    docs/assets/data/source.js     the code-viewer bundle
    docs/assets/files/bomberman-rl-source.zip

Everything else under ``docs/assets`` is checked in directly so the site
works without Python.
"""

from __future__ import annotations

import json
import os
import pickle
import zipfile
from collections import OrderedDict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
DATA = os.path.join(DOCS, "assets", "data")
FILES = os.path.join(DOCS, "assets", "files")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FILES, exist_ok=True)

REPLAY = os.path.join(ROOT, "replays", "hope", "seed_19.pt")
REPLAY_STATS = os.path.join(ROOT, "results", "hope", "seed_19.json")

HOPE_MODEL = os.path.join(ROOT, "agent_code", "HOPE", "model_umut_dueling_s0.bin")
LINEAR_MODEL = os.path.join(ROOT, "agent_code", "umut_linear_agent", "model_umut_linear.bin")

COLORS = ["blue", "green", "yellow", "pink"]
DISPLAY = {
    "HOPE": "HOPE",
    "rule_based_agent_0": "Rule bot 01",
    "rule_based_agent_1": "Rule bot 02",
    "rule_based_agent_2": "Rule bot 03",
}

# Final report Table 8. Every agent: classic, three rule_based opponents,
# 100 rounds on each of ten boards, exploration off.
SCORECARD = [
    {
        "key": "linear",
        "name": "umut_linear_agent",
        "display": "Linear Q",
        "role": "Highest raw score",
        "sprite": "green",
        "kind": "linear",
        "params": 150,
        "sizeKB": 1,
        "actMs": 0.42,
        "score": 4.995,
        "ci": 0.121,
        "margin": 1.765,
        "coins": 2.680,
        "kills": 0.463,
        "suicide": 0.411,
        "note": (
            "150 parameters, pure NumPy. The best raw score in the final card, "
            "built on aggressive short-term combat and a carefully tuned reward table."
        ),
    },
    {
        "key": "hope",
        "name": "HOPE",
        "display": "HOPE",
        "role": "Submitted agent",
        "sprite": "blue",
        "kind": "duelling DQN",
        "params": 6055,
        "sizeKB": 26,
        "actMs": 1.34,
        "score": 4.831,
        "ci": 0.342,
        "margin": 1.400,
        "coins": 2.746,
        "kills": 0.417,
        "suicide": 0.290,
        "note": (
            "Duelling Double DQN, 64 × 32 streams, 25 hand-built features. "
            "Submitted for the behaviour: one-third fewer suicides, more coins, "
            "better spatial control. Score is statistically tied with Linear Q."
        ),
    },
    {
        "key": "pytorch",
        "name": "irmak_umut",
        "display": "Duelling DQN (PyTorch)",
        "role": "The deep-network sibling",
        "sprite": "yellow",
        "kind": "duelling DQN",
        "params": None,
        "sizeKB": None,
        "actMs": 3.60,
        "score": 4.246,
        "ci": 0.268,
        "margin": 0.886,
        "coins": 2.446,
        "kills": 0.360,
        "suicide": 0.297,
        "note": (
            "256 × 256 PyTorch duelling Double DQN on opponent-aware v0c "
            "features (34 values) with eight-way symmetry. Strong, but behind "
            "both NumPy agents on the final card."
        ),
    },
    {
        "key": "rule",
        "name": "rule_based_agent",
        "display": "Rule-based",
        "role": "The frozen reference",
        "sprite": "pink",
        "kind": "search",
        "params": 0,
        "sizeKB": 0,
        "actMs": 20.2,
        "score": 3.317,
        "ci": 0.247,
        "margin": None,
        "coins": 2.247,
        "kills": 0.214,
        "suicide": 0.528,
        "note": (
            "BFS to the nearest coin or crate, bomb at dead ends, run from the "
            "blast. Frozen before training began; every learned agent passed it."
        ),
    },
]

# The report's ablations, flattened for the chart renderer. Each bar is a
# measured evaluation, not an interpolated value.
EXPERIMENTS = [
    {
        "id": "r04_ratio",
        "group": "REWARD",
        "label": "r04 ratio (control)",
        "note": "Combat-shaped reward, PyTorch agent",
        "score": 2.113,
        "ci": 0.189,
        "coins": 1.49,
        "suicide": 0.330,
        "highlight": False,
    },
    {
        "id": "r07_objective",
        "group": "REWARD",
        "label": "r07 objective",
        "note": "Reward aligned to the real score",
        "score": 3.979,
        "ci": 0.377,
        "coins": 2.42,
        "suicide": 0.199,
        "highlight": True,
    },
    {
        "id": "r08_sparse",
        "group": "REWARD",
        "label": "r08 sparse",
        "note": "No shaping at all",
        "score": 1.923,
        "ci": 0.985,
        "coins": 1.70,
        "suicide": 0.181,
        "highlight": False,
    },
    {
        "id": "duel_wide",
        "group": "DUELLING",
        "label": "64 / 64 streams",
        "note": "Symmetric wide duelling streams",
        "score": 3.531,
        "ci": 0.174,
        "coins": 1.90,
        "suicide": 0.536,
        "highlight": False,
    },
    {
        "id": "duel_bottle",
        "group": "DUELLING",
        "label": "32 / 32 bottleneck",
        "note": "Narrow streams, lower learning rate",
        "score": 4.222,
        "ci": 0.209,
        "coins": 2.35,
        "suicide": 0.396,
        "highlight": False,
    },
    {
        "id": "r09_shaped",
        "group": "DUELLING",
        "label": "r09 shaped",
        "note": "Four-stage curriculum control",
        "score": 4.753,
        "ci": 0.249,
        "coins": 3.06,
        "suicide": 0.406,
        "highlight": False,
    },
    {
        "id": "r10_combat",
        "group": "DUELLING",
        "label": "r10 combat",
        "note": "HOPE's final reward table",
        "score": 4.831,
        "ci": 0.342,
        "coins": 2.75,
        "suicide": 0.290,
        "highlight": True,
    },
    {
        "id": "linear_q",
        "group": "FINAL",
        "label": "Linear Q",
        "note": "150 parameters",
        "score": 4.995,
        "ci": 0.121,
        "coins": 2.680,
        "suicide": 0.411,
        "highlight": True,
    },
    {
        "id": "hope",
        "group": "FINAL",
        "label": "HOPE",
        "note": "6,055 parameters, submitted",
        "score": 4.831,
        "ci": 0.342,
        "coins": 2.746,
        "suicide": 0.290,
        "highlight": True,
    },
    {
        "id": "pytorch",
        "group": "FINAL",
        "label": "PyTorch DQN",
        "note": "256 × 256 duelling",
        "score": 4.246,
        "ci": 0.268,
        "coins": 2.446,
        "suicide": 0.297,
        "highlight": False,
    },
    {
        "id": "rule_based",
        "group": "FINAL",
        "label": "rule_based",
        "note": "Frozen reference",
        "score": 3.317,
        "ci": 0.247,
        "coins": 2.247,
        "suicide": 0.528,
        "highlight": False,
    },
]


def load_json(path: str):
    with open(os.path.join(ROOT, path), encoding="utf-8") as handle:
        return json.load(handle)


def build_replay() -> None:
    with open(REPLAY, "rb") as handle:
        replay = pickle.load(handle)
    with open(REPLAY_STATS, encoding="utf-8") as handle:
        stats = json.load(handle)

    agents = []
    for index, (name, _, _, (x, y)) in enumerate(replay["agents"]):
        entry = {
            "name": name,
            "display": DISPLAY.get(name, name),
            "color": COLORS[index],
            "start": [int(x), int(y)],
        }
        if name in stats["by_agent"]:
            entry.update(
                {
                    "score": stats["by_agent"][name].get("score", 0),
                    "steps": stats["by_agent"][name].get("steps", 0),
                }
            )
        agents.append(entry)

    payload = {
        "seed": 19,
        "agent": "HOPE",
        "agentDisplay": "HOPE",
        "scenario": "classic",
        "steps": int(replay["n_steps"]),
        "arena": [[int(cell) for cell in row] for row in replay["arena"]],
        "coins": [[int(x), int(y)] for x, y in replay["coins"]],
        "agents": agents,
        "actions": {
            name: list(actions) for name, actions in replay["actions"].items()
        },
        "permutations": [
            [int(index) for index in permutation]
            for permutation in replay["permutations"]
        ],
        "finalScores": {
            name: int(data.get("score", 0))
            for name, data in stats["by_agent"].items()
        },
        "round": {
            "coins": stats["by_round"][next(iter(stats["by_round"]))].get("coins", 0),
            "kills": stats["by_round"][next(iter(stats["by_round"]))].get("kills", 0),
            "suicides": stats["by_round"][next(iter(stats["by_round"]))].get(
                "suicides", 0
            ),
        },
    }

    write_json(os.path.join(DATA, "replay.json"), payload)
    write_js(os.path.join(DATA, "replay.js"), "window.BOMB_REPLAY", payload)
    print(f"replay       {payload['steps']} steps, HOPE score {payload['finalScores']['HOPE']}")


def _tensor_list(array: np.ndarray) -> list:
    """Round to eight decimals: keeps the browser forward pass within 2e-6."""
    rounded = np.round(np.asarray(array, dtype=np.float64), 8)
    return rounded.tolist()


def build_models() -> None:
    hope = np.load(HOPE_MODEL)
    linear = np.load(LINEAR_MODEL)
    payload = {
        "hope": {
            "params": [_tensor_list(hope[f"p_{i}"]) for i in range(10)],
        },
        "linear": {
            "W": _tensor_list(linear["W"]),
        },
    }
    write_json(os.path.join(DATA, "models.json"), payload)
    write_js(os.path.join(DATA, "models.js"), "window.BOMB_MODELS", payload)
    print(
        "models       HOPE 25-64-32-6, linear 6x25, "
        f"{os.path.getsize(os.path.join(DATA, 'models.js')):,} B"
    )


def make_boards(seeds) -> list:
    """Reproduce environment.BombeRLeWorld.build_arena for the classic scenario."""
    cols = rows = 17
    boards = []
    start_positions = [(1, 1), (1, rows - 2), (cols - 2, 1), (cols - 2, rows - 2)]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        arena = np.zeros((cols, rows), dtype=int)
        arena[rng.random((cols, rows)) < 0.75] = 1
        arena[:1, :] = -1
        arena[-1:, :] = -1
        arena[:, :1] = -1
        arena[:, -1:] = -1
        for x in range(cols):
            for y in range(rows):
                if (x + 1) * (y + 1) % 2 == 1:
                    arena[x, y] = -1
        for (x, y) in start_positions:
            for (xx, yy) in [(x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]:
                if arena[xx, yy] == 1:
                    arena[xx, yy] = 0

        all_positions = np.stack(
            np.meshgrid(np.arange(cols), np.arange(rows), indexing="ij"), -1
        )
        crate_positions = rng.permutation(all_positions[arena == 1])
        free_positions = rng.permutation(all_positions[arena == 0])
        coin_positions = np.concatenate([crate_positions, free_positions], 0)[:9]
        coins = [
            [int(x), int(y), bool(arena[x, y] == 0)] for x, y in coin_positions
        ]
        starts = [
            [int(x), int(y)] for x, y in rng.permutation(start_positions)
        ]
        boards.append(
            {
                "seed": int(seed),
                "arena": [[int(cell) for cell in row] for row in arena],
                "coins": coins,
                "starts": starts,
            }
        )
    return boards


def build_boards() -> None:
    # Evaluation boards that no learned agent was selected on. The report used
    # ten boards; these are ten more generated by the same classic recipe.
    boards = make_boards(range(100, 110))
    write_json(os.path.join(DATA, "boards.json"), boards)
    write_js(os.path.join(DATA, "boards.js"), "window.BOMB_BOARDS", boards)
    print(f"boards       {len(boards)} classic boards (seeds 100-109)")


def build_stats() -> None:
    payload = {
        "card": {
            "scenario": "classic",
            "opponents": 3,
            "rounds": 100,
            "seeds": 10,
            "stepBudget": 400,
        },
        "scorecard": SCORECARD,
        "experiments": EXPERIMENTS,
        "protocol": [
            "100 rounds on each of ten boards",
            "three rule_based opponents",
            "exploration off",
            "boards not used to select any model",
        ],
    }
    write_js(os.path.join(DATA, "stats.js"), "window.BOMB_STATS", payload)
    print(f"stats        {len(SCORECARD)} agents, {len(EXPERIMENTS)} measured bars")


def write_json(path: str, payload) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
    print(f"{os.path.basename(path):<13}{os.path.getsize(path):,} B")


def write_js(path: str, name: str, payload) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(name + " = ")
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write(";\n")
    print(f"{os.path.basename(path):<13}{os.path.getsize(path):,} B")


SOURCE_FILES = OrderedDict(
    [
        ("HOPE/callbacks.py", "agent_code/HOPE/callbacks.py"),
        ("HOPE/train.py", "agent_code/HOPE/train.py"),
        ("HOPE/config.yaml", "agent_code/HOPE/config.yaml"),
        ("umut_linear_agent/callbacks.py", "agent_code/umut_linear_agent/callbacks.py"),
        ("rule_based_agent/callbacks.py", "agent_code/rule_based_agent/callbacks.py"),
        ("bbrl/features.py", "bbrl/features.py"),
        ("bbrl/gamelogic.py", "bbrl/gamelogic.py"),
        ("bbrl/rewards.py", "bbrl/rewards.py"),
        ("bbrl/models/umut_dueling_q.py", "bbrl/models/umut_dueling_q.py"),
        ("bbrl/models/umut_linear_q.py", "bbrl/models/umut_linear_q.py"),
        ("settings.py", "settings.py"),
        ("environment.py", "environment.py"),
    ]
)


def build_source() -> None:
    bundle = OrderedDict()
    for label, path in SOURCE_FILES.items():
        with open(os.path.join(ROOT, path), encoding="utf-8") as handle:
            bundle[label] = handle.read()

    write_js(os.path.join(DATA, "source.js"), "window.BOMB_SOURCE", bundle)
    print(f"source       {len(bundle)} files")

    include = [
        "main.py",
        "environment.py",
        "settings.py",
        "agents.py",
        "items.py",
        "events.py",
        "fallbacks.py",
        "replay.py",
        "requirements.txt",
        "README.md",
    ]
    include += [
        os.path.relpath(os.path.join(dirpath, filename), ROOT)
        for dirpath, _, filenames in os.walk(os.path.join(ROOT, "bbrl"))
        for filename in filenames
        if filename.endswith(".py")
    ]
    include += [
        os.path.relpath(os.path.join(dirpath, filename), ROOT)
        for dirpath, _, filenames in os.walk(os.path.join(ROOT, "configs"))
        for filename in filenames
        if filename.endswith(".yaml")
    ]
    include += [
        "agent_code/HOPE/callbacks.py",
        "agent_code/HOPE/config.yaml",
        "agent_code/HOPE/train.py",
        "agent_code/HOPE/model_umut_dueling_s0.bin",
        "agent_code/umut_linear_agent/callbacks.py",
        "agent_code/umut_linear_agent/model_umut_linear.bin",
        "agent_code/rule_based_agent/callbacks.py",
        "docs/GAME_MECHANICS.md",
        "docs/INTERFACE.md",
    ]

    zip_path = os.path.join(FILES, "bomberman-rl-source.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        written = 0
        for path in include:
            absolute = os.path.join(ROOT, path)
            if os.path.isfile(absolute):
                archive.write(absolute, path)
                written += 1
    print(f"source zip   {os.path.getsize(zip_path):,} B, {written} files")


if __name__ == "__main__":
    build_replay()
    build_models()
    build_boards()
    build_stats()
    build_source()
