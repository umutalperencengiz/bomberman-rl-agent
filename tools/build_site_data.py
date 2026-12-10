"""Build the generated data and downloads for the BombeRLe showcase.

Usage (from the repository root):

    python tools/build_site_data.py

The script reads the recorded round, the experiment summaries and the
evaluation cards, then writes:

    docs/assets/data/replay.json   a real 400-step candidate-agent round
    docs/assets/data/stats.js      the scorecard and the experiment ladder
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
DATA = os.path.join(DOCS, "assets", "data")
FILES = os.path.join(DOCS, "assets", "files")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FILES, exist_ok=True)

REPLAY = os.path.join(ROOT, "replays", "candidate", "seed_19.pt")
REPLAY_STATS = os.path.join(ROOT, "results", "candidate", "seed_19.json")

COLORS = ["blue", "green", "yellow", "pink"]
DISPLAY = {
    "irmak_umut": "DQN candidate",
    "rule_based_agent_0": "Rule bot 01",
    "rule_based_agent_1": "Rule bot 02",
    "rule_based_agent_2": "Rule bot 03",
}

# Final-card evaluations: classic, three rule-based opponents, 100 rounds x 10 seeds.
CARD_FILES = OrderedDict(
    [
        (
            "rule",
            "runs/eval/20260924-154410_RUEHL_BASED_AGENT_EK-2/result.json",
        ),
        (
            "dueling",
            "runs/eval/20260924-154002_dueling_final_agent_EK-2/result.json",
        ),
        (
            "irmak",
            "runs/eval/20260903-141334_irmak_umut_EK-2/result.json",
        ),
        (
            "qlearned",
            "runs/eval/20260901-111855_Qlearned_agent_EK-2/result.json",
        ),
    ]
)

AGENT_META = {
    "rule": {
        "name": "rule_based_agent",
        "display": "Rule-based",
        "role": "The baseline",
        "sprite": "green",
        "note": "BFS to the nearest coin or crate, bomb at dead ends, run from the blast. Still the one to beat.",
        "kind": "search",
    },
    "dueling": {
        "name": "dueling_final_agent",
        "display": "Dueling DQN",
        "role": "The duelist",
        "sprite": "yellow",
        "note": "NumPy dueling double DQN, 64x32, v1 handcrafted features. Best learned score on the final card.",
        "kind": "dqn",
    },
    "irmak": {
        "name": "irmak_umut",
        "display": "DQN candidate",
        "role": "The candidate",
        "sprite": "blue",
        "note": "256x256 double + dueling DQN, opponent-aware v0c planes and D4 symmetry. 3.6 ms per action.",
        "kind": "dqn",
    },
    "qlearned": {
        "name": "Qlearned_agent",
        "display": "Q-learned",
        "role": "The rival",
        "sprite": "pink",
        "note": "The low-capacity contrast: a learned policy without the deep network's representational budget.",
        "kind": "tabular",
    },
}

# EK-2 experiment ladder, e15-e19. Labels are editorial, numbers are read from disk.
EXPERIMENT_LABELS = {
    "e15a_curric_opp": "Opponent curriculum",
    "e15b_direct_opp": "Direct opponents",
    "e15c_solo_control": "Solo control",
    "e16a_v0b_base": "v0b base",
    "e16b_v0c_opp": "v0c opponent-aware",
    "e17a_r04_control": "r04 control",
    "e17b_objective": "r07 objective",
    "e17c_sparse": "Sparse reward",
    "e18a_fixed3_control": "Fixed 3-bot lobby",
    "e18b_mixed_opp": "Mixed opponent pool",
    "e19a_rb_only": "Rule-bot only",
    "e19b_types": "Three opponent types",
    "e19c_league": "League / self-play",
}

EXPERIMENT_NOTES = {
    "e15a_curric_opp": "Curriculum against opponents",
    "e15b_direct_opp": "Straight into the opponent pool",
    "e15c_solo_control": "Solo control, no opponents",
    "e16a_v0b_base": "Base feature set",
    "e16b_v0c_opp": "Opponent-aware features",
    "e17a_r04_control": "Combat-focused reward",
    "e17b_objective": "Reward aligned to the real score",
    "e17c_sparse": "Sparse reward only",
    "e18a_fixed3_control": "One fixed rule-bot lobby",
    "e18b_mixed_opp": "Mixed opponent types",
    "e19a_rb_only": "Trained only against rule bots",
    "e19b_types": "Three opponent types at once",
    "e19c_league": "League with saved policies",
}


def load_json(path: str):
    with open(os.path.join(ROOT, path), encoding="utf-8") as handle:
        return json.load(handle)


def mean(agg: dict, key: str) -> float:
    value = agg.get(key, {}).get("mean")
    return round(float(value), 4) if isinstance(value, (int, float)) else 0.0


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
        "agent": "irmak_umut",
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

    out = os.path.join(DATA, "replay.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
    print(f"replay.json  {os.path.getsize(out):,} B, {payload['steps']} steps")

    out_js = os.path.join(DATA, "replay.js")
    with open(out_js, "w", encoding="utf-8") as handle:
        handle.write("window.BOMB_REPLAY = ")
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write(";\n")
    print(f"replay.js    {os.path.getsize(out_js):,} B")


def build_stats() -> None:
    scorecard = []
    for key, path in CARD_FILES.items():
        result = load_json(path)
        agg = result["aggregate"]
        meta = AGENT_META[key]
        scorecard.append(
            {
                "key": key,
                **meta,
                "score": mean(agg, "score_per_round"),
                "margin": mean(agg, "score_margin"),
                "win": mean(agg, "win_rate"),
                "coins": mean(agg, "coins_per_round"),
                "kills": mean(agg, "kills_per_round"),
                "suicide": mean(agg, "suicide_rate"),
                "survival": mean(agg, "survival_steps"),
                "invalid": mean(agg, "invalid_action_rate"),
                "actMs": mean(agg, "mean_act_time_ms"),
                "rounds": result.get("n_rounds"),
                "seeds": len(result.get("seeds", [])),
            }
        )

    runs = []
    seen_configs = set()
    for experiment, filename in (
        ("e15", "e15.json"),
        ("e16", "e16.json"),
        ("e17", "e17.json"),
        ("e18", "e18R.json"),
        ("e19", "e19.json"),
    ):
        summary = load_json(f"runs/summaries/{filename}")
        for config in summary["configs"]:
            name = config["config"]
            if name not in EXPERIMENT_LABELS or name in seen_configs:
                continue
            seen_configs.add(name)
            agg = config["aggregate"]
            runs.append(
                {
                    "id": name,
                    "group": experiment.upper(),
                    "label": EXPERIMENT_LABELS[name],
                    "note": EXPERIMENT_NOTES[name],
                    "score": mean(agg, "score_per_round"),
                    "sem": round(float(agg["score_per_round"]["sem"]), 4),
                    "coins": mean(agg, "coins_per_round"),
                    "suicide": mean(agg, "suicide_rate"),
                    "highlight": name in ("e17b_objective", "e19b_types"),
                }
            )

    payload = {
        "card": {
            "scenario": "classic",
            "opponents": 3,
            "rounds": 100,
            "seeds": 10,
            "stepBudget": 400,
        },
        "scorecard": scorecard,
        "experiments": runs,
        "zoo": [
            {"name": "coin_collector_agent", "role": "coins only"},
            {"name": "peaceful_agent", "role": "never bombs"},
            {"name": "random_agent", "role": "uniform actions"},
            {"name": "umut_linear_agent", "role": "3.32 mean"},
            {"name": "umut_nonlinear_agent", "role": "3.67 mean"},
            {"name": "umut_dueling_agent", "role": "4.13 mean"},
        ],
    }

    out = os.path.join(DATA, "stats.js")
    with open(out, "w", encoding="utf-8") as handle:
        handle.write("window.BOMB_STATS = ")
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write(";\n")
    print(f"stats.js     {os.path.getsize(out):,} B")


SOURCE_FILES = OrderedDict(
    [
        ("rule_based_agent/callbacks.py", "agent_code/rule_based_agent/callbacks.py"),
        ("irmak_umut/callbacks.py", "agent_code/irmak_umut/callbacks.py"),
        ("bbrl/features.py", "bbrl/features.py"),
        ("bbrl/rewards.py", "bbrl/rewards.py"),
        ("bbrl/models/dqn.py", "bbrl/models/dqn.py"),
        ("settings.py", "settings.py"),
    ]
)


def build_source() -> None:
    bundle = OrderedDict()
    for label, path in SOURCE_FILES.items():
        with open(os.path.join(ROOT, path), encoding="utf-8") as handle:
            bundle[label] = handle.read()

    out = os.path.join(DATA, "source.js")
    with open(out, "w", encoding="utf-8") as handle:
        handle.write("window.BOMB_SOURCE = ")
        json.dump(bundle, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write(";\n")
    print(f"source.js    {os.path.getsize(out):,} B, {len(bundle)} files")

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
        "agent_code/irmak_umut/callbacks.py",
        "agent_code/irmak_umut/config.yaml",
        "agent_code/irmak_umut/train.py",
        "agent_code/irmak_umut/model_e19b_types_s2.bin",
        "docs/GAME_MECHANICS.md",
        "docs/INTERFACE.md",
        "docs/STATUS.md",
        "docs/EXPERIMENTS.md",
    ]

    zip_path = os.path.join(FILES, "bomberman-rl-source.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in include:
            absolute = os.path.join(ROOT, path)
            if os.path.isfile(absolute):
                archive.write(absolute, path)
    print(f"source zip   {os.path.getsize(zip_path):,} B, {len(include)} entries")


if __name__ == "__main__":
    build_replay()
    build_stats()
    build_source()
