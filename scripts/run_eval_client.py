"""Drive the SO-101 with SmolVLA inference running on a Modal endpoint.

Companion to ``scripts/serve_modal.py``. The Modal app must be deployed first:

    modal deploy scripts/serve_modal.py

Then evaluate one position at a time:

    python scripts/run_eval_client.py --position 5,3 --episodes 3

After each trial the script prompts ``[y/n/skip]``; results append to
``--results-csv`` (default ``./eval_results.csv``) — one row per episode.

The robot is driven directly via the lerobot Python API (no CLI), so this
avoids the dataset-recording machinery ``lerobot-record`` drags along —
just a get_observation -> Modal -> send_action loop at 30 Hz.

================================================================
Eval workflow
================================================================

  # one position at a time:
  python scripts/run_eval_client.py --position 5,3
  python scripts/run_eval_client.py --position 7,3
  ...

  # or sweep all R + S positions from a bash loop:
  python -c "from so101_dreamer.positions import R_POSITIONS, S_POSITIONS; \\
             [print(f'{x},{y}') for x,y in R_POSITIONS + S_POSITIONS]" \\
    | while read pos; do
        python scripts/run_eval_client.py --position "$pos" --episodes 3 \\
          || echo "interrupted at $pos"; done
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path

import modal
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))
from so101_dreamer.positions import task_string  # noqa: E402

# Joint name order matches the SO-101 follower's motor dict declaration in
# lerobot.robots.so_follower.so_follower.SOFollower.__init__.
SO101_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
CAMERA_NAME = "top"


def parse_position(s: str) -> tuple[int, int]:
    x, y = s.split(",")
    return int(x), int(y)


def make_robot(port: str, camera_path: str):
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    cfg = SO101FollowerConfig(
        port=port,
        id="follower",
        cameras={
            CAMERA_NAME: OpenCVCameraConfig(
                index_or_path=camera_path,
                width=640,
                height=480,
                fps=30,
            ),
        },
    )
    robot = SO101Follower(cfg)
    robot.connect()
    return robot


def obs_to_payload(obs: dict) -> tuple[list[float], bytes, tuple[int, int, int]]:
    """Pack a robot observation into the args predict_chunk expects."""
    state = np.asarray(
        [obs[f"{j}.pos"] for j in SO101_JOINT_NAMES], dtype=np.float32
    )
    img = np.ascontiguousarray(obs[CAMERA_NAME], dtype=np.uint8)
    h, w, c = img.shape
    return state.tolist(), img.tobytes(), (int(h), int(w), int(c))


def relax_arm(robot) -> None:
    """Disable motor torque so the user can move the arm by hand."""
    robot.bus.disable_torque()


def engage_arm_at_current_pose(robot) -> None:
    """Re-enable torque without snapping to a stale goal position.

    Reads the present joint positions and writes them as the new goal
    *before* enabling torque, so when the servo control loop turns on
    the goal already matches the current pose and the motors just hold
    rather than commanding motion back to the last predicted action.
    """
    obs = robot.get_observation()
    action = {f"{j}.pos": float(obs[f"{j}.pos"]) for j in SO101_JOINT_NAMES}
    robot.send_action(action)
    robot.bus.enable_torque()


def run_episode(
    robot, policy, task: str, episode_time_s: float, fps: float = 30.0
) -> int:
    """Stream chunks from Modal and execute them on the robot.

    Returns the number of chunks executed.
    """
    dt_step = 1.0 / fps
    t0 = time.time()
    chunks = 0

    while time.time() - t0 < episode_time_s:
        state, img_bytes, img_shape = obs_to_payload(robot.get_observation())

        t_inf = time.time()
        chunk = policy.predict_chunk.remote(state, img_bytes, img_shape, task)
        inf_ms = (time.time() - t_inf) * 1000
        chunks += 1
        print(f"  chunk {chunks}: inference {inf_ms:.0f}ms ({len(chunk)} actions)")

        for action in chunk:
            t_step = time.time()
            action_dict = {
                f"{name}.pos": float(v)
                for name, v in zip(SO101_JOINT_NAMES, action)
            }
            robot.send_action(action_dict)
            if time.time() - t0 >= episode_time_s:
                return chunks
            sleep_for = dt_step - (time.time() - t_step)
            if sleep_for > 0:
                time.sleep(sleep_for)
    return chunks


def append_result(path: Path, row: dict) -> None:
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def prompt_success() -> str:
    while True:
        s = input("Success? [y/n/skip]: ").strip().lower()
        if s in {"y", "n"}:
            return s
        if s in {"skip", "s"}:
            return "skip"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position", required=True, help="Grid position 'x,y'")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--episode-time-s", type=float, default=20.0)
    parser.add_argument("--reset-time-s", type=float, default=10.0)
    parser.add_argument("--robot-port", default="/dev/ttyACM1")
    parser.add_argument("--camera-path", default="/dev/video6")
    parser.add_argument("--app-name", default="so101-smolvla-inference")
    parser.add_argument(
        "--ckpt",
        default=None,
        help="Override checkpoint path on the volume "
        "(default: server's DEFAULT_CKPT).",
    )
    parser.add_argument("--results-csv", type=Path, default=Path("eval_results.csv"))
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Skip pass/fail prompts; mark all rows as 'skip'.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Don't write results to the CSV (useful for one-off tests).",
    )
    args = parser.parse_args()

    pos = parse_position(args.position)
    task = task_string(pos)
    print(f"Task: {task}")

    print(f"Looking up Modal app '{args.app_name}'...")
    PolicyCls = modal.Cls.from_name(args.app_name, "Policy")
    policy = PolicyCls(ckpt_path=args.ckpt) if args.ckpt else PolicyCls()

    robot = make_robot(args.robot_port, args.camera_path)
    try:
        # Warm-up: pays cold-start cost (~30s) before the trial timer starts.
        print("Warming up Modal container (first call may take ~30s)...")
        state, img_bytes, img_shape = obs_to_payload(robot.get_observation())
        _ = policy.predict_chunk.remote(state, img_bytes, img_shape, task)
        print("Container warm.\n")

        for ep in range(args.episodes):
            print(f"=== Episode {ep + 1}/{args.episodes} for {pos} ===")
            relax_arm(robot)
            input(
                f"Place bottle on square {pos} and reposition the arm by "
                "hand if needed (motors are relaxed). Press Enter to start..."
            )
            engage_arm_at_current_pose(robot)
            t_ep = time.time()
            chunks = run_episode(robot, policy, task, args.episode_time_s)
            elapsed = time.time() - t_ep
            print(f"Episode done: {elapsed:.1f}s, {chunks} chunk(s).")

            success = "skip" if args.no_prompt else prompt_success()
            if args.no_log:
                print("(--no-log set; not writing CSV)\n")
            else:
                append_result(
                    args.results_csv,
                    {
                        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                        "x": pos[0],
                        "y": pos[1],
                        "episode": ep,
                        "success": success,
                        "elapsed_s": round(elapsed, 1),
                        "chunks": chunks,
                    },
                )
                print(f"Logged to {args.results_csv}.\n")

            if ep < args.episodes - 1:
                print(
                    f"Reset window: {args.reset_time_s}s — arm relaxed, "
                    "move it back to start by hand.\n"
                )
                relax_arm(robot)
                time.sleep(args.reset_time_s)
    finally:
        try:
            robot.disconnect()
            print("Robot disconnected.")
        except RuntimeError as e:
            if "Overload" in str(e):
                print(
                    "\n" + "=" * 64 + "\n"
                    "MOTOR OVERLOAD — one of the SO-101 servos (often the\n"
                    "gripper) tripped its hardware overload protection during\n"
                    "the last episode and is now latched in an error state.\n\n"
                    "To recover:\n"
                    "  1. Physically check the arm — is the gripper stalled\n"
                    "     against the bottle, the table, or its hard stop?\n"
                    "     Free it by hand.\n"
                    "  2. Power-cycle the SO-101 (unplug its USB / power\n"
                    "     cable, wait ~3s, plug back in). The error latch\n"
                    "     only clears on power cycle.\n"
                    "  3. Re-run ./scripts/eval_sweep.sh — the trial you just\n"
                    "     rated has already been logged, so the sweep resumes\n"
                    "     where it left off.\n"
                    + "=" * 64
                )
            else:
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
