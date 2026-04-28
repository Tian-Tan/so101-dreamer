"""Canonical grid-position metadata for the SO-101 pick-and-place experiment.

The 10x7 checkerboard splits into:
  - R positions: 35 cells where real demonstrations are collected (3 demos each).
  - S positions: 34 cells held out from real collection; demos are synthesized
    by interpolating between same-color R neighbors.

Color convention: (x + y) % 2 == 0 is white (includes home (0, 0)), else black.

These lists are the single source of truth for both data collection and the
synthesis pipeline. They mirror the layout documented in CLAUDE.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

Position = tuple[int, int]

R_WHITE: tuple[Position, ...] = (
    (1, 1), (3, 1), (4, 0), (7, 1), (8, 0),
    (1, 3), (2, 2), (5, 3), (6, 2), (9, 3),
    (0, 4), (3, 5), (4, 4), (7, 5), (8, 4),
    (0, 6), (4, 6), (8, 6),
)

R_BLACK: tuple[Position, ...] = (
    (1, 0), (2, 1), (5, 0), (6, 1), (9, 0),
    (0, 3), (3, 2), (4, 3), (7, 2), (8, 3),
    (1, 4), (2, 5), (5, 4), (6, 5), (9, 4),
    (3, 6), (7, 6),
)

R_POSITIONS: tuple[Position, ...] = tuple(sorted(R_BLACK + R_WHITE))

S_WHITE: tuple[Position, ...] = (
    (2, 0), (5, 1), (6, 0), (9, 1),
    (0, 2), (3, 3), (4, 2), (7, 3), (8, 2),
    (1, 5), (2, 4), (5, 5), (6, 4), (9, 5),
    (2, 6), (6, 6),
)

S_BLACK: tuple[Position, ...] = (
    (0, 1), (3, 0), (4, 1), (7, 0), (8, 1),
    (1, 2), (2, 3), (5, 2), (6, 3), (9, 2),
    (0, 5), (3, 4), (4, 5), (7, 4), (8, 5),
    (1, 6), (5, 6), (9, 6),
)

S_POSITIONS: tuple[Position, ...] = tuple(sorted(S_BLACK + S_WHITE))

# S position -> tuple of R positions to interpolate from.
# Single-source entries are edge cells that degenerate to a copy with offset.
# (9, 6) is the lone cell with no diagonal same-color neighbor.
S_SOURCES: dict[Position, tuple[Position, ...]] = {
    # Black-S
    (2, 0): ((1, 1), (3, 1)),
    (5, 1): ((4, 0), (6, 2)),
    (6, 0): ((7, 1),),
    (9, 1): ((8, 0),),
    (0, 2): ((1, 1), (1, 3)),
    (3, 3): ((2, 2), (4, 4)),
    (4, 2): ((3, 1), (5, 3)),
    (7, 3): ((6, 2), (8, 4)),
    (8, 2): ((7, 1), (9, 3)),
    (1, 5): ((0, 4), (0, 6)),
    (2, 4): ((1, 3), (3, 5)),
    (5, 5): ((4, 4), (4, 6)),
    (6, 4): ((5, 3), (7, 5)),
    (9, 5): ((8, 4), (8, 6)),
    (2, 6): ((3, 5),),
    (6, 6): ((7, 5),),
    # White-S
    (0, 1): ((1, 0),),
    (3, 0): ((2, 1),),
    (4, 1): ((5, 0), (3, 2)),
    (7, 0): ((6, 1),),
    (8, 1): ((9, 0), (7, 2)),
    (1, 2): ((2, 1), (0, 3)),
    (2, 3): ((3, 2), (1, 4)),
    (5, 2): ((6, 1), (4, 3)),
    (6, 3): ((7, 2), (5, 4)),
    (9, 2): ((8, 3),),
    (0, 5): ((1, 4),),
    (3, 4): ((4, 3), (2, 5)),
    (4, 5): ((5, 4), (3, 6)),
    (7, 4): ((8, 3), (6, 5)),
    (8, 5): ((9, 4), (7, 6)),
    (1, 6): ((2, 5),),
    (5, 6): ((6, 5),),
    (9, 6): ((9, 4),),
}

HOME: Position = (0, 0)

# Naming conventions used across data collection and the merged dataset.
REPO_NAMESPACE = "local"
PER_POSITION_REPO_PREFIX = "so101_pos"
MERGED_REAL_REPO_ID = "local/so101_real_merged"
MERGED_REAL_TASK_COUNT = 35
MERGED_REAL_EPISODES_PER_POSITION = 3
MERGED_REAL_EPISODE_COUNT = MERGED_REAL_TASK_COUNT * MERGED_REAL_EPISODES_PER_POSITION


def color(pos: Position) -> str:
    """Return 'white' or 'black' for ``pos`` per the (x + y) % 2 convention."""
    x, y = pos
    return "white" if (x + y) % 2 == 0 else "black"


def repo_id(pos: Position) -> str:
    """Return the LeRobot ``repo_id`` for the per-position dataset at ``pos``."""
    x, y = pos
    return f"{REPO_NAMESPACE}/{PER_POSITION_REPO_PREFIX}_{x}_{y}"


def task_string(pos: Position) -> str:
    """Return the canonical instruction string for picking from ``pos``."""
    x, y = pos
    hx, hy = HOME
    return f"pick up the bottle at square ({x},{y}) and place it at ({hx},{hy})"


def dataset_root(pos: Position, base: Path) -> Path:
    """Return the on-disk path of the per-position dataset under ``base``."""
    return base / repo_id(pos)


def repo_ids(positions: Iterable[Position]) -> list[str]:
    """Map an iterable of positions to their LeRobot repo_ids."""
    return [repo_id(p) for p in positions]


def _validate() -> None:
    """Sanity-check the canonical lists at import time."""
    assert len(R_POSITIONS) == 35, f"expected 35 R positions, got {len(R_POSITIONS)}"
    assert len(S_POSITIONS) == 34, f"expected 34 S positions, got {len(S_POSITIONS)}"
    assert len(set(R_POSITIONS)) == 35, "duplicate R position"
    assert len(set(S_POSITIONS)) == 34, "duplicate S position"
    assert set(R_POSITIONS).isdisjoint(S_POSITIONS), "R and S positions overlap"
    for pos in R_BLACK + S_BLACK:
        assert color(pos) == "black", f"{pos} listed as black but color() disagrees"
    for pos in R_WHITE + S_WHITE:
        assert color(pos) == "white", f"{pos} listed as white but color() disagrees"
    for s_pos, sources in S_SOURCES.items():
        assert s_pos in S_POSITIONS, f"unknown S source key {s_pos}"
        for src in sources:
            assert src in R_POSITIONS, f"S {s_pos} sourced from non-R cell {src}"
            assert color(src) == color(s_pos), (
                f"S {s_pos} ({color(s_pos)}) sourced from {src} ({color(src)}) — color mismatch"
            )
    missing = set(S_POSITIONS) - set(S_SOURCES)
    assert not missing, f"S positions without a source mapping: {sorted(missing)}"


_validate()
