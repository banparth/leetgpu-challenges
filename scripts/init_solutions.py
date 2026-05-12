#!/usr/bin/env python3
"""
Initialize a `solution/` directory in every challenge by copying the starter files
under the naming convention used by `scripts/run_local.py`.

Mapping:
    starter.cu          -> solution.cu
    starter.mojo        -> solution.mojo
    starter.pytorch.py  -> solution.pytorch.py
    starter.triton.py   -> solution.triton.py
    starter.cute.py     -> solution.cute.py
    starter.jax.py      -> solution.jax.py

Existing solution files are NEVER overwritten — re-running this is safe and only
seeds new challenges or new languages you haven't worked on yet.

Usage:
    .venv/bin/python scripts/init_solutions.py             # all challenges
    .venv/bin/python scripts/init_solutions.py challenges/easy/1_vector_add
    .venv/bin/python scripts/init_solutions.py --languages cuda pytorch triton
    .venv/bin/python scripts/init_solutions.py --force     # overwrite existing
"""

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Iterable, List

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("init-solutions")


STARTER_TO_SOLUTION = {
    "starter.cu": "solution.cu",
    "starter.mojo": "solution.mojo",
    "starter.pytorch.py": "solution.pytorch.py",
    "starter.triton.py": "solution.triton.py",
    "starter.cute.py": "solution.cute.py",
    "starter.jax.py": "solution.jax.py",
}

STARTER_TO_LANG = {
    "starter.cu": "cuda",
    "starter.mojo": "mojo",
    "starter.pytorch.py": "pytorch",
    "starter.triton.py": "triton",
    "starter.cute.py": "cute",
    "starter.jax.py": "jax",
}


def discover_challenges(root: Path) -> List[Path]:
    """Return all challenge dirs under <root>/challenges/<difficulty>/<n>_<name>/."""
    challenges_root = root / "challenges"
    out: List[Path] = []
    for difficulty in ("easy", "medium", "hard"):
        diff_dir = challenges_root / difficulty
        if not diff_dir.is_dir():
            continue
        for d in sorted(diff_dir.iterdir()):
            if d.is_dir() and (d / "challenge.py").exists() and (d / "starter").is_dir():
                out.append(d)
    return out


def seed_one(challenge_dir: Path, languages: Iterable[str], force: bool) -> tuple[int, int, int]:
    """Copy starters into challenge_dir/solution/ — returns (copied, skipped, missing)."""
    starter_dir = challenge_dir / "starter"
    solution_dir = challenge_dir / "solution"
    solution_dir.mkdir(exist_ok=True)

    wanted = set(languages)
    copied = skipped = missing = 0

    for starter_name, solution_name in STARTER_TO_SOLUTION.items():
        if STARTER_TO_LANG[starter_name] not in wanted:
            continue
        src = starter_dir / starter_name
        if not src.exists():
            missing += 1
            continue
        dst = solution_dir / solution_name
        if dst.exists() and not force:
            skipped += 1
            continue
        shutil.copyfile(src, dst)
        copied += 1
    return copied, skipped, missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "challenge_path",
        type=Path,
        nargs="?",
        help="Specific challenge dir (default: every challenge)",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=sorted(set(STARTER_TO_LANG.values())),
        choices=sorted(set(STARTER_TO_LANG.values())),
        help="Subset of languages to seed (default: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing solution files (default: skip)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent

    if args.challenge_path is not None:
        target = args.challenge_path.resolve()
        if not (target / "starter").is_dir():
            log.error("%s has no starter/ dir", target)
            return 1
        challenges = [target]
    else:
        challenges = discover_challenges(repo_root)

    total_copied = total_skipped = total_missing = 0
    for ch in challenges:
        copied, skipped, missing = seed_one(ch, args.languages, args.force)
        total_copied += copied
        total_skipped += skipped
        total_missing += missing
        rel = ch.relative_to(repo_root)
        log.info("[%s] copied=%d skipped=%d missing=%d", rel, copied, skipped, missing)

    log.info("---")
    log.info(
        "Summary: %d challenges, %d files copied, %d skipped (already existed), %d missing starters",
        len(challenges),
        total_copied,
        total_skipped,
        total_missing,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
