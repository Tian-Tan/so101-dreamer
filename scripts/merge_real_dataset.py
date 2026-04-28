"""Merge all 35 per-position real-demo datasets into one LeRobot dataset.

Run inside the lerobot conda env on the machine that holds the source data:

    conda activate lerobot
    python scripts/merge_real_dataset.py

The script reads positions from ``so101_dreamer.positions``, loads each
per-position dataset by ``repo_id`` + explicit ``root``, and writes a merged
dataset to ``$HF_LEROBOT_HOME/<MERGED_REAL_REPO_ID>``.

The output should contain:
  * 35 distinct task strings (one per R position)
  * 105 episodes (35 positions x 3 demos)
  * The union of all per-position frames

By default the source datasets are looked up under ``$HF_LEROBOT_HOME`` (which
LeRobot defaults to ``~/.cache/huggingface/lerobot``). Override the lookup root
with ``--source-root`` if your data lives elsewhere.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make ``so101_dreamer`` importable when the package isn't installed.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from so101_dreamer.positions import (  # noqa: E402  (sys.path mutation above)
    MERGED_REAL_EPISODE_COUNT,
    MERGED_REAL_REPO_ID,
    MERGED_REAL_TASK_COUNT,
    R_POSITIONS,
    dataset_root,
    repo_id,
)

logger = logging.getLogger("merge_real_dataset")


def _default_source_root() -> Path:
    """Return the default LeRobot data root (matches lerobot's HF_LEROBOT_HOME)."""
    from lerobot.utils.constants import HF_LEROBOT_HOME  # local import: heavy module

    return Path(HF_LEROBOT_HOME)


def _check_sources(source_root: Path) -> list[tuple[str, Path]]:
    """Return ``(repo_id, root)`` pairs after verifying each source exists."""
    pairs: list[tuple[str, Path]] = []
    missing: list[Path] = []
    for pos in R_POSITIONS:
        rid = repo_id(pos)
        root = dataset_root(pos, source_root)
        if not (root / "meta" / "info.json").is_file():
            missing.append(root)
        pairs.append((rid, root))
    if missing:
        listed = "\n  ".join(str(m) for m in missing)
        raise FileNotFoundError(
            f"Missing {len(missing)} source dataset(s) under {source_root}:\n  {listed}"
        )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Directory containing the per-position datasets (default: HF_LEROBOT_HOME).",
    )
    parser.add_argument(
        "--output-repo-id",
        default=MERGED_REAL_REPO_ID,
        help=f"Repo id for the merged dataset (default: {MERGED_REAL_REPO_ID}).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output directory (default: $HF_LEROBOT_HOME/<output_repo_id>).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory if it already exists.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Heavy lerobot imports happen here so --help stays fast.
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import HF_LEROBOT_HOME

    source_root = args.source_root or _default_source_root()
    output_root = args.output_root or (Path(HF_LEROBOT_HOME) / args.output_repo_id)

    logger.info("Source root: %s", source_root)
    logger.info("Output root: %s", output_root)
    logger.info("Merging %d positions -> %s", len(R_POSITIONS), args.output_repo_id)

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists at {output_root}. Pass --overwrite to replace it."
            )
        import shutil

        logger.warning("Removing existing output at %s", output_root)
        shutil.rmtree(output_root)

    pairs = _check_sources(source_root)
    logger.info("All %d source datasets present.", len(pairs))

    datasets = [LeRobotDataset(repo_id=rid, root=root) for rid, root in pairs]

    merged = merge_datasets(
        datasets,
        output_repo_id=args.output_repo_id,
        output_dir=output_root,
    )

    n_eps = merged.meta.total_episodes
    n_frames = merged.meta.total_frames
    n_tasks = merged.meta.total_tasks
    logger.info("Merged dataset written to %s", output_root)
    logger.info("Episodes=%d Frames=%d Tasks=%d", n_eps, n_frames, n_tasks)

    problems: list[str] = []
    if n_eps != MERGED_REAL_EPISODE_COUNT:
        problems.append(f"expected {MERGED_REAL_EPISODE_COUNT} episodes, got {n_eps}")
    if n_tasks != MERGED_REAL_TASK_COUNT:
        problems.append(f"expected {MERGED_REAL_TASK_COUNT} tasks, got {n_tasks}")
    if problems:
        raise RuntimeError("Merge produced unexpected counts: " + "; ".join(problems))


if __name__ == "__main__":
    main()
