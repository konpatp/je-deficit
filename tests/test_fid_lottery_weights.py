"""Every FID Lottery run named in the saved measurements resolves to one pinned public checkpoint."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = json.loads((ROOT / "data/fid-lottery-weights.json").read_text())
STEPS = {"500k": 500_000, "1m": 1_000_000, "1p5m": 1_500_000, "2m": 2_000_000}


def checkpoint(run: str) -> str:
    """The checkpoint file a run name refers to. Runs without a seed use seed 3279, the only seed published past 400k."""
    if m := re.fullmatch(r"lottery-sit-(s|b|l|xl)2-(500k|1m|1p5m|2m)-.+", run):
        model, step, seed = m[1], STEPS[m[2]], 3279
    elif m := re.fullmatch(r"FID Lottery SiT-(S|B|L|XL)/2 EMA(\d)M seed(\d+)", run):
        model, step, seed = m[1].lower(), int(m[2]) * 1_000_000, int(m[3])
    else:
        raise ValueError(run)
    return f"sit_{model}_2/step_{step}/seed_{seed}.safetensors"


def test_every_named_run_has_a_pinned_checkpoint():
    names = set()
    for path in [*ROOT.glob("figure_sources/data/*.json"), *ROOT.glob("data/**/*.json")]:
        names |= set(re.findall(r"lottery-sit-[a-z0-9]+-[0-9p]+[km]-[^\"]*|FID Lottery SiT-[A-Z]+/2 EMA\dM seed\d+", path.read_text(errors="ignore")))
    assert names, "the measurements name FID Lottery runs"
    for run in names:
        assert checkpoint(run) in WEIGHTS["files"], run


def test_weight_sensitivity_seeds_are_published():
    seeds = "3279 3479 3906 4166 11396 12281 13435 14593 18290 28658 29257 30496 32099 36049 55303 66238 71483 73564 77398 78908 83811 88697 97081 97197 96531"
    for seed in seeds.split():
        entry = WEIGHTS["files"][f"sit_b_2/step_400000/seed_{seed}.safetensors"]
        assert len(entry["sha256"]) == 64 and entry["bytes"] > 0
