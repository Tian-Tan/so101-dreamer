"""Modal inference endpoint for the trained SmolVLA policy.

Companion to ``scripts/run_eval_client.py``. The model loads once per
container; subsequent calls reuse it. Container stays warm for 10
minutes after the last call (``scaledown_window=600``), so cold-start
cost is paid at most once per eval session.

================================================================
Usage
================================================================

Deploy the endpoint (one command, idempotent — re-run after edits):

    modal deploy scripts/serve_modal.py

Then run the client repeatedly without re-deploying:

    python scripts/run_eval_client.py --position 5,3 --episodes 3

When fully done:

    modal app stop so101-smolvla-inference

The default checkpoint path is hard-coded below; override per-call from
the client by passing ``Policy(ckpt_path=...)`` (the client exposes
``--ckpt``).
"""

import os

import modal

OUTPUT_VOLUME_NAME = "so101-outputs"
OUTPUT_MOUNT = "/outputs"
HF_CACHE_VOLUME_NAME = "hf-cache"
HF_CACHE_MOUNT = "/root/.cache/huggingface"

GPU_TYPE = os.environ.get("MODAL_INFER_GPU", "L4")

# Default checkpoint inside the so101-outputs volume.
DEFAULT_CKPT = (
    "/outputs/smolvla_real_only_baseline/checkpoints/020000/pretrained_model"
)
# Same rename map used at training time so the policy sees the camera under
# the key it expects (`camera1`) regardless of how the dataset / robot
# names it (`top`).
RENAME_MAP = {"observation.images.top": "observation.images.camera1"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "build-essential")
    .pip_install("lerobot[smolvla]==0.5.1")
    .env({"PYTHONUNBUFFERED": "1"})
)

output_volume = modal.Volume.from_name(OUTPUT_VOLUME_NAME, create_if_missing=False)
# Persist the HuggingFace cache across cold starts so SmolVLM2-500M
# (~1 GB) only downloads once, not every time the container scales up.
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

app = modal.App("so101-smolvla-inference")


@app.cls(
    image=image,
    gpu=GPU_TYPE,
    volumes={
        OUTPUT_MOUNT: output_volume,
        HF_CACHE_MOUNT: hf_cache_volume,
    },
    secrets=[modal.Secret.from_name("huggingface")],
    scaledown_window=600,
    timeout=600,
)
class Policy:
    ckpt_path: str = modal.parameter(default=DEFAULT_CKPT)

    @modal.enter()
    def load(self) -> None:
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        if not os.path.isdir(self.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint not found at {self.ckpt_path}. Verify with "
                f"`modal volume ls so101-outputs <path>`."
            )
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_str)
        print(f"Loading policy from {self.ckpt_path} onto {device_str}")
        self.policy = (
            SmolVLAPolicy.from_pretrained(self.ckpt_path).to(self.device).eval()
        )
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=self.ckpt_path,
            preprocessor_overrides={
                "device_processor": {"device": device_str},
                "rename_observations_processor": {"rename_map": RENAME_MAP},
            },
        )
        self.n_action_steps = self.policy.config.n_action_steps
        print(f"Policy loaded; chunk size = {self.n_action_steps}")

    @modal.method()
    def predict_chunk(
        self,
        state: list[float],
        image_bytes: bytes,
        image_shape: tuple[int, int, int],
        task: str,
    ) -> list[list[float]]:
        """Run one inference and return the full action chunk.

        Args:
            state: Joint positions in the SO-101 follower's motor order
                (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
                wrist_roll, gripper).
            image_bytes: Raw HxWx3 uint8 RGB image bytes.
            image_shape: ``(H, W, 3)``.
            task: Natural-language instruction.

        Returns:
            ``n_action_steps x 6`` floats — one row per action.
        """
        import numpy as np
        import torch
        from lerobot.policies.utils import prepare_observation_for_inference

        h, w, c = image_shape
        if c != 3:
            raise ValueError(f"image must be HxWx3, got channels={c}")
        img = np.frombuffer(image_bytes, dtype=np.uint8).reshape(h, w, 3)
        state_arr = np.asarray(state, dtype=np.float32)

        # Pre-rename keys; the preprocessor pipeline maps `top` -> `camera1`
        # to match the trained policy's expected input feature names.
        obs = {
            "observation.state": state_arr,
            "observation.images.top": img,
        }
        obs = prepare_observation_for_inference(obs, self.device, task=task)
        obs = self.preprocessor(obs)

        # SmolVLA's select_action fills its action queue on the first call
        # and dequeues for subsequent calls. reset() empties the queue so
        # this chunk is fresh for the current observation.
        self.policy.reset()
        actions: list[list[float]] = []
        with torch.inference_mode():
            for _ in range(self.n_action_steps):
                a = self.policy.select_action(obs)
                a = self.postprocessor(a)
                actions.append(a.squeeze(0).detach().cpu().tolist())
        return actions
