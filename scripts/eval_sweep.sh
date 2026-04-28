#!/usr/bin/env bash
# eval_sweep.sh — Resume-able sweep over all R + S positions.
#
# Reads the results CSV on each run to find positions that already have
# $TARGET_EPISODES y/n trials, and skips them. So you can Ctrl-C any time
# and just re-invoke the script to pick up where you left off.
#
# Before each position it prints which one to test now and which one is
# next, so you can stage the bottle without scrolling back through logs.
#
# ---------------------------------------------------------------------------
# Usage:
#   chmod +x scripts/eval_sweep.sh
#   ./scripts/eval_sweep.sh                            # default CSV, 5 trials each
#   CSV=eval_synthetic_only.csv ./scripts/eval_sweep.sh
#   TARGET_EPISODES=3 ./scripts/eval_sweep.sh
#
# Anything after the script name is forwarded to run_eval_client.py:
#   ./scripts/eval_sweep.sh --ckpt /outputs/.../pretrained_model
#   ./scripts/eval_sweep.sh --episode-time-s 25 --robot-port /dev/ttyACM1
#
# ---------------------------------------------------------------------------
# Ctrl-C tips:
#   • Between positions   → safe. Re-run; the script resumes.
#   • Mid-episode         → safe. Only the in-flight episode is lost (the
#                            CSV is appended only after you answer y/n).
#   • To redo a position  → delete its rows from $CSV by hand, then re-run.
#
# Note: only rows with success="y" or "n" count toward TARGET_EPISODES.
# Rows logged as "skip" (e.g. from --no-prompt) do not count, so the
# sweep will loop forever if you pass --no-prompt. Use --no-prompt only
# for one-off tests with the client directly, not via this sweep.
# ---------------------------------------------------------------------------

set -euo pipefail

CSV="${CSV:-eval_real_only_baseline.csv}"
TARGET_EPISODES="${TARGET_EPISODES:-5}"

cd "$(dirname "$0")/.."

# Count y/n rows for one (x,y) in the CSV. Strips \r so CRLF-terminated
# files (Python's csv module on Windows) are handled correctly.
count_completed() {
    local x="$1" y="$2"
    [[ ! -f "$CSV" ]] && { echo 0; return; }
    tr -d '\r' < "$CSV" | awk -F, -v x="$x" -v y="$y" \
        'NR>1 && $2==x && $3==y && ($5=="y" || $5=="n") {n++} END {print n+0}'
}

# Pull the position lists from so101_dreamer.positions; R first, then S.
mapfile -t ALL_POSITIONS < <(python -c "
import sys; sys.path.insert(0, 'src')
from so101_dreamer.positions import R_POSITIONS, S_POSITIONS
for x, y in R_POSITIONS: print(f'{x},{y},R')
for x, y in S_POSITIONS: print(f'{x},{y},S')
")

PENDING=()
DONE_COUNT=0
for entry in "${ALL_POSITIONS[@]}"; do
    IFS=, read -r x y kind <<< "$entry"
    n_done=$(count_completed "$x" "$y")
    if (( n_done < TARGET_EPISODES )); then
        PENDING+=("$x,$y,$kind,$n_done")
    else
        DONE_COUNT=$((DONE_COUNT + 1))
    fi
done

TOTAL=${#ALL_POSITIONS[@]}
PENDING_COUNT=${#PENDING[@]}

cat <<EOF
=================================================================
Eval sweep status
=================================================================
  CSV file:        $CSV
  Target trials:   $TARGET_EPISODES per position (only y/n count)
  Total positions: $TOTAL  ($DONE_COUNT done, $PENDING_COUNT pending)
=================================================================
EOF

if (( PENDING_COUNT == 0 )); then
    echo "All positions complete. Nothing to do."
    exit 0
fi

for i in "${!PENDING[@]}"; do
    IFS=, read -r x y kind n_done <<< "${PENDING[$i]}"
    remaining=$(( TARGET_EPISODES - n_done ))

    if (( i + 1 < PENDING_COUNT )); then
        IFS=, read -r nx ny nkind _ <<< "${PENDING[$i+1]}"
        next_str="($nx,$ny) [$nkind]"
    else
        next_str="(this is the last position — sweep ends here)"
    fi

    cat <<EOF

-----------------------------------------------------------------
  NOW:   ($x,$y) [$kind]  — $n_done/$TARGET_EPISODES done, $remaining to go
  NEXT:  $next_str
  Progress: pending $((i + 1))/$PENDING_COUNT  (overall $((DONE_COUNT + i + 1))/$TOTAL)
-----------------------------------------------------------------
EOF

    python scripts/run_eval_client.py \
        --position "$x,$y" \
        --episodes "$remaining" \
        --results-csv "$CSV" \
        "$@"
done

echo
echo "Sweep complete: all $TOTAL positions hit $TARGET_EPISODES y/n trials."
