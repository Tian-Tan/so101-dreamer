"""Verify the merged real-demo dataset matches the expected R-position layout.

Checks:
  * info.json totals: 35 tasks, 105 episodes, fps == 30, expected feature keys.
  * tasks.parquet contains exactly the 35 expected R-position task strings.
  * Each task is referenced by exactly 3 episodes.

Usage::

    python scripts/verify_real_dataset.py
    python scripts/verify_real_dataset.py --root /path/to/dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from so101_dreamer.positions import (  # noqa: E402
    MERGED_REAL_EPISODE_COUNT,
    MERGED_REAL_EPISODES_PER_POSITION,
    MERGED_REAL_REPO_ID,
    MERGED_REAL_TASK_COUNT,
    R_POSITIONS,
    task_string,
)

EXPECTED_FEATURES = {
    "action",
    "observation.state",
    "observation.images.top",
}


def _default_root() -> Path:
    from lerobot.utils.constants import HF_LEROBOT_HOME

    return Path(HF_LEROBOT_HOME) / MERGED_REAL_REPO_ID


def _load_info(root: Path) -> dict:
    with (root / "meta" / "info.json").open() as f:
        return json.load(f)


def _load_tasks(root: Path) -> list[str]:
    import pyarrow.parquet as pq

    table = pq.read_table(root / "meta" / "tasks.parquet")
    df = table.to_pandas().reset_index()
    return df["task"].tolist()


def _load_episode_tasks(root: Path) -> list[list[str]]:
    import pyarrow.parquet as pq

    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode metadata files found under {root / 'meta' / 'episodes'}")
    rows: list[list[str]] = []
    for f in files:
        table = pq.read_table(f, columns=["episode_index", "tasks"])
        df = table.to_pandas().sort_values("episode_index")
        rows.extend([list(t) for t in df["tasks"].tolist()])
    return rows


def verify(root: Path) -> list[str]:
    """Return a list of human-readable problems (empty if everything is fine)."""
    problems: list[str] = []

    info = _load_info(root)
    if info.get("total_tasks") != MERGED_REAL_TASK_COUNT:
        problems.append(
            f"info.json total_tasks={info.get('total_tasks')} (expected {MERGED_REAL_TASK_COUNT})"
        )
    if info.get("total_episodes") != MERGED_REAL_EPISODE_COUNT:
        problems.append(
            f"info.json total_episodes={info.get('total_episodes')} "
            f"(expected {MERGED_REAL_EPISODE_COUNT})"
        )
    if info.get("fps") != 30:
        problems.append(f"info.json fps={info.get('fps')} (expected 30)")
    feat_keys = set(info.get("features", {}).keys())
    missing_features = EXPECTED_FEATURES - feat_keys
    if missing_features:
        problems.append(f"info.json missing features: {sorted(missing_features)}")

    expected_tasks = {task_string(p) for p in R_POSITIONS}
    actual_tasks = set(_load_tasks(root))
    missing = expected_tasks - actual_tasks
    extra = actual_tasks - expected_tasks
    if missing:
        problems.append(f"tasks.parquet missing {len(missing)} task strings: {sorted(missing)[:3]}...")
    if extra:
        problems.append(f"tasks.parquet has {len(extra)} unexpected task strings: {sorted(extra)[:3]}...")

    episode_tasks = _load_episode_tasks(root)
    if len(episode_tasks) != MERGED_REAL_EPISODE_COUNT:
        problems.append(
            f"episodes parquet has {len(episode_tasks)} rows "
            f"(expected {MERGED_REAL_EPISODE_COUNT})"
        )
    flat = [t for tasks in episode_tasks for t in tasks]
    counts = Counter(flat)
    bad_counts = {
        t: c for t, c in counts.items() if c != MERGED_REAL_EPISODES_PER_POSITION
    }
    if bad_counts:
        sample = list(bad_counts.items())[:3]
        problems.append(
            f"{len(bad_counts)} task(s) do not have exactly "
            f"{MERGED_REAL_EPISODES_PER_POSITION} episodes (sample: {sample})"
        )
    multitask_eps = [i for i, ts in enumerate(episode_tasks) if len(ts) != 1]
    if multitask_eps:
        problems.append(
            f"{len(multitask_eps)} episode(s) have != 1 task label (sample idx: {multitask_eps[:3]})"
        )

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Path to the merged dataset (default: $HF_LEROBOT_HOME/<MERGED_REAL_REPO_ID>).",
    )
    args = parser.parse_args()

    root = args.root or _default_root()
    if not root.exists():
        print(f"ERROR: dataset root does not exist: {root}", file=sys.stderr)
        return 2

    info = _load_info(root)
    print(f"Dataset: {root}")
    print(
        f"  total_episodes={info.get('total_episodes')} "
        f"total_frames={info.get('total_frames')} "
        f"total_tasks={info.get('total_tasks')} "
        f"fps={info.get('fps')}"
    )

    problems = verify(root)
    if not problems:
        print("OK: all checks passed.")
        return 0
    print(f"FAIL: {len(problems)} problem(s):", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
