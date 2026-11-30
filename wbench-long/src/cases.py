"""Sessions of the released dataset: <data>/cases/<tier>/<id>.json, <data>/dev.txt and <data>/images."""
import glob
import json
import os

from src.control.session import TIERS

SPLITS = ["full", "dev", "L0", *TIERS]


def load_cases(data: str, split: str) -> list:
    """Session dicts of `split`, tier by tier and sorted by id within a tier: full (L1 to H), dev (the ids in dev.txt),
    one tier (L0 to L6, H), or a text file with one session id per line."""
    tiers = [split] if split in ("L0", *TIERS) else ["L0", *TIERS] if split.endswith(".txt") else list(TIERS)
    files = [f for t in tiers for f in sorted(glob.glob(os.path.join(data, "cases", t, "*.json")))]
    if split == "dev" or split.endswith(".txt"):
        with open(os.path.join(data, "dev.txt") if split == "dev" else split) as f:
            ids = set(f.read().split())
        files = [f for f in files if os.path.basename(f)[:-5] in ids]
    cases = []
    for file in files:
        with open(file) as f:
            cases.append(json.load(f))
    return cases
