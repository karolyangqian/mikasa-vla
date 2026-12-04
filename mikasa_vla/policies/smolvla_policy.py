"""SmolVLA Policy Wrapper supporting V-Naive, V-Naive+Integral, and V-Guided (Phi_coop).

Hooks cleanly into Hugging Face `lerobot`'s `SmolVLAPolicy` (`modeling_smolvla.py`) via a
version-agnostic `denoise_step` velocity-adjustment context manager:
    v_t_guided = v_t + delta_x_norm / dt   (where dt = -1.0 / num_steps < 0)
which yields the exact guided Euler update:
    x_{t+dt} = x_t + dt * v_t + delta_x_norm
without duplicating LeRobot's internal VLM tokenization, KV caching, or empty_cameras logic.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from mikasa_vla.guidance.phi_coop import (
    ActionNormalizer,
    PhiCoopConfig,
    PhiCoopGuidance,
)
from mikasa_vla.policies.base import BasePolicy


def guided_euler_sample(
    denoise_fn: Callable[[np.ndarray, float], np.ndarray],
    noise: np.ndarray,
    num_steps: int = 10,
    guidance: PhiCoopGuidance | None = None,
    dual_latched: bool = False,
) -> tuple[np.ndarray, float]:
    """Reference LeRobot backward Euler ODE sampler (`t: 1.0 -> 0.0`, `dt = -1/N`) with Phi_coop.

    Used both for deterministic CPU unit testing and as an exact mathematical reference
    for the `denoise_step` velocity-hook equivalence check.
    """
    x_t = np.asarray(noise, dtype=np.float64).copy()
    dt = -1.0 / float(num_steps)
    t = 1.0
    total_energy = 0.0

    if guidance is not None:
        guidance.begin_chunk()

    for _ in range(num_steps):
        v_t = np.asarray(denoise_fn(x_t, t), dtype=np.float64)
        if guidance is not None:
            x_guided, energy = guidance.guide_step(x_t, v_t, t, dual_latched=dual_latched)
            delta_x_norm = x_guided - x_t
            v_t = v_t + delta_x_norm / dt
            total_energy += energy
        x_t = x_t + dt * v_t
        t = max(0.0, t + dt)

    return x_t, total_energy


def load_action_normalizer_from_stats(stats_path: str | Path, mode: str = "MEAN_STD") -> ActionNormalizer:
    """Load `ActionNormalizer` from either LeRobot `meta/stats.json` or raw `manifest.json`."""
    with open(stats_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    stats = raw["stats"] if "stats" in raw and "action" not in raw else raw
    act = stats["action"]
    return ActionNormalizer(
        mode=mode,
        mean=np.asarray(act["mean"], dtype=np.float64),
        std=np.asarray(act["std"], dtype=np.float64),
        min_val=np.asarray(act["min"], dtype=np.float64) if "min" in act else None,
        max_val=np.asarray(act["max"], dtype=np.float64) if "max" in act else None,
        action_dim=8,
    )


@dataclass
class SmolVLAWrapperConfig:
    checkpoint_path: str = ""
    stats_path: str = ""
    device: str = "cuda"
    variant: str = "v_guided"  # "v_naive" | "v_naive_int" | "v_guided"
    n_exec: int = 10           # executed steps per 50-step chunk (5 = fallback)
    chunk_size: int = 50
    num_ode_steps: int = 10
    delay_steps: int = 0       # controlled inference latency injection d in {0, 1, 2, 4}
    phi_cfg: PhiCoopConfig = field(default_factory=PhiCoopConfig)


class SmolVLAPolicyWrapper(BasePolicy):
    """Unified wrapper for V-Naive, V-Naive+Integral, and V-Guided (Phi_coop) policies."""

    def __init__(self, cfg: SmolVLAWrapperConfig):
        self.cfg = cfg
        self.variant = cfg.variant.lower()
        self.name = {
            "v_naive": "V-Naive",
            "v_naive_int": "V-Naive+Int",
            "v_guided": "V-Guided",
        }.get(self.variant, self.variant)
        self.uses_integral_compensator = self.variant == "v_naive_int"
        self.uses_privileged_info = False

        self.normalizer = (
            load_action_normalizer_from_stats(cfg.stats_path)
            if cfg.stats_path
            else ActionNormalizer(
                mode="MEAN_STD",
                mean=np.zeros(8, dtype=np.float64),
                std=np.ones(8, dtype=np.float64),
                action_dim=8,
            )
        )
        self.guidance: PhiCoopGuidance | None = (
            PhiCoopGuidance(cfg.phi_cfg, self.normalizer) if self.variant == "v_guided" else None
        )

        # Lazy-loaded PyTorch / LeRobot policy objects
        self._policy = None
        self._preprocessor = None
        self._postprocessor = None

        # Chunk & latency execution state
        self._chunk_queue: list[np.ndarray] = []
        self._pending_chunk: np.ndarray | None = None
        self._pending_countdown: int = 0
        self._last_action: np.ndarray = np.array([-1.15, -0.45, 0.85, -1.15, 0.45, 0.85, 0.0, 0.0], dtype=np.float32)

        # Timing diagnostics (M7 & guidance overhead)
        self.decision_times_ms: list[float] = []
        self.guidance_times_ms: list[float] = []
        self.last_hook_hits: int = 0

    def _ensure_loaded(self) -> None:
        if self._policy is not None:
            return
        if not self.cfg.checkpoint_path:
            raise RuntimeError("SmolVLAWrapperConfig.checkpoint_path is empty.")

        import torch

        try:
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        except ImportError:
            from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        ckpt = Path(self.cfg.checkpoint_path)
        self._policy = SmolVLAPolicy.from_pretrained(str(ckpt))
        self._policy.to(self.cfg.device)
        self._policy.eval()

        # Load LeRobot v0.4 pre/post processors if available
        try:
            from lerobot.policies.factory import make_pre_post_processors

            try:
                self._preprocessor, self._postprocessor = make_pre_post_processors(
                    self._policy.config,
                    pretrained_path=str(ckpt),
                    preprocessor_overrides={"device_processor": {"device": str(self.cfg.device)}},
                )
            except TypeError:
                self._preprocessor, self._postprocessor = make_pre_post_processors(
                    self._policy.config,
                    pretrained_path=str(ckpt),
                )
        except Exception:
            self._preprocessor = None
            self._postprocessor = None

        # Auto-sync action normalizer from LeRobot preprocessor or nearby stats.json if not explicitly set
        if not self.cfg.stats_path:
            for candidate in (ckpt / "dataset_stats.json", ckpt.parent / "dataset_stats.json"):
                if candidate.exists():
                    self.normalizer = load_action_normalizer_from_stats(candidate)
                    if self.guidance is not None:
                        self.guidance.normalizer = self.normalizer
                    break

    def reconfigure(self, variant: str, phi_cfg: PhiCoopConfig | None = None, n_exec: int | None = None) -> None:
        """Switch variant/Phi_coop hyperparams in-place while keeping GPU model weights resident."""
        self.variant = variant.lower()
        self.cfg.variant = self.variant
        if n_exec is not None:
            self.cfg.n_exec = int(n_exec)
        if phi_cfg is not None:
            self.cfg.phi_cfg = phi_cfg
        self.name = {
            "v_naive": "V-Naive",
            "v_naive_int": "V-Naive+Int",
            "v_guided": "V-Guided",
        }.get(self.variant, self.variant)
        self.uses_integral_compensator = self.variant == "v_naive_int"
        self.guidance = (
            PhiCoopGuidance(self.cfg.phi_cfg, self.normalizer) if self.variant == "v_guided" else None
        )
        self.reset()

    def reset(self, scenario_info: dict[str, Any] | None = None) -> None:
        self._chunk_queue.clear()
        self._pending_chunk = None
        self._pending_countdown = 0
        self._last_action = np.array([-1.15, -0.45, 0.85, -1.15, 0.45, 0.85, 0.0, 0.0], dtype=np.float32)
        self.decision_times_ms.clear()
        self.guidance_times_ms.clear()
        if self.guidance is not None:
            self.guidance.reset_episode()
        if self._policy is not None and hasattr(self._policy, "reset"):
            self._policy.reset()

    @contextmanager
    def _guidance_hook(self, dual_latched: bool):
        """Context manager injecting Phi_coop velocity adjustment into `model.denoise_step`."""
        if self.guidance is None or self._policy is None:
            yield
            return

        import torch

        model = self._policy.model
        orig_denoise = model.denoise_step
        dt = -1.0 / float(getattr(self._policy.config, "num_steps", self.cfg.num_ode_steps))
        self.guidance.begin_chunk()
        step_overhead_ms = [0.0]
        hook_hits = [0]

        def wrapped_denoise_step(*args, **kwargs):
            v_t = orig_denoise(*args, **kwargs)
            t0 = time.perf_counter()

            # Locate x_t (3D tensor: B, H, D) and timestep (scalar float or 0D/1D/2D tensor)
            x_tensor = kwargs.get("x_t", None)
            t_tensor = kwargs.get("timestep", kwargs.get("t", kwargs.get("time", None)))
            if x_tensor is None or t_tensor is None:
                for arg in args:
                    if isinstance(arg, torch.Tensor):
                        if (
                            x_tensor is None
                            and arg.ndim == 3
                            and arg.shape[1] == v_t.shape[1]
                            and arg.shape[2] == v_t.shape[2]
                        ):
                            x_tensor = arg
                        elif (
                            t_tensor is None
                            and arg.ndim <= 2
                            and arg.numel() <= max(1, v_t.shape[0])
                        ):
                            t_tensor = arg
                    elif t_tensor is None and isinstance(arg, (int, float)):
                        t_tensor = arg

            if x_tensor is not None and t_tensor is not None:
                hook_hits[0] += 1
                if isinstance(t_tensor, torch.Tensor):
                    t_val = float(t_tensor.reshape(-1)[0].detach().cpu().item())
                else:
                    t_val = float(t_tensor)
                x_np = x_tensor[0].detach().float().cpu().numpy()
                v_np = v_t[0].detach().float().cpu().numpy()

                x_guided, _ = self.guidance.guide_step(x_np, v_np, t_val, dual_latched=dual_latched)
                delta_x = x_guided - x_np
                v_adj_np = delta_x / dt
                v_adj = torch.from_numpy(v_adj_np).to(device=v_t.device, dtype=v_t.dtype).unsqueeze(0)
                v_t = v_t + v_adj

            step_overhead_ms[0] += (time.perf_counter() - t0) * 1000.0
            return v_t

        model.denoise_step = wrapped_denoise_step
        try:
            yield
        finally:
            model.denoise_step = orig_denoise
            self.guidance_times_ms.append(step_overhead_ms[0])
            self.last_hook_hits = hook_hits[0]
            if hook_hits[0] == 0:
                raise RuntimeError(
                    "Phi_coop denoise_step hook fired 0 times during SmolVLA inference — "
                    "check installed LeRobot modeling_smolvla.py signature!"
                )

    def _infer_chunk(self, obs: dict[str, Any], dual_latched: bool) -> np.ndarray:
        """Run one SmolVLA chunk prediction (H, 8) in physical units and record compute time."""
        self._ensure_loaded()
        import torch

        t0 = time.perf_counter()
        cam1 = torch.from_numpy(obs["cam_top_oblique"]).permute(2, 0, 1).float() / 255.0
        cam2 = torch.from_numpy(obs["cam_side_oblique"]).permute(2, 0, 1).float() / 255.0
        state = torch.from_numpy(obs["state"]).float()
        prompt_str = str(obs["prompt"])

        if self._preprocessor is not None:
            # LeRobot v0.4 PolicyProcessorPipeline expects unbatched raw obs + scalar task string
            raw_obs: dict[str, Any] = {
                "observation.images.camera1": cam1,
                "observation.images.camera2": cam2,
                "observation.state": state,
                "task": prompt_str,
            }
            try:
                batch = self._preprocessor(raw_obs)
            except Exception:
                # Fallback for batched preprocessor expectations
                batch = self._preprocessor(
                    {
                        "observation.images.camera1": cam1.unsqueeze(0).to(self.cfg.device),
                        "observation.images.camera2": cam2.unsqueeze(0).to(self.cfg.device),
                        "observation.state": state.unsqueeze(0).to(self.cfg.device),
                        "task": [prompt_str],
                    }
                )
        else:
            batch = {
                "observation.images.camera1": cam1.unsqueeze(0).to(self.cfg.device),
                "observation.images.camera2": cam2.unsqueeze(0).to(self.cfg.device),
                "observation.state": state.unsqueeze(0).to(self.cfg.device),
                "task": [prompt_str],
            }

        with torch.inference_mode(), self._guidance_hook(dual_latched=dual_latched):
            if hasattr(self._policy, "predict_action_chunk"):
                chunk_t = self._policy.predict_action_chunk(batch)
            else:
                chunk_t = self._policy.select_action(batch).unsqueeze(1)

        if self._postprocessor is not None:
            try:
                chunk_t = self._postprocessor(chunk_t)
            except Exception:
                try:
                    post = self._postprocessor({"action": chunk_t})
                    chunk_t = post["action"] if isinstance(post, dict) else post
                except Exception:
                    # Stepwise fallback if postprocessor strictly expects 2-D (B, D) actions
                    steps_out = [self._postprocessor(chunk_t[:, i, :]) for i in range(chunk_t.shape[1])]
                    chunk_t = torch.stack(steps_out, dim=1)

        if isinstance(chunk_t, dict):
            chunk_t = chunk_t["action"]
        chunk_arr = chunk_t.detach().float().cpu().numpy()
        if chunk_arr.ndim == 3:
            chunk_arr = chunk_arr[0]
        elif chunk_arr.ndim == 1:
            chunk_arr = chunk_arr[None, :]
        chunk_np = chunk_arr[:, :8]

        if torch.cuda.is_available() and "cuda" in str(self.cfg.device):
            torch.cuda.synchronize()
        self.decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return chunk_np.astype(np.float32)

    def act(self, obs: dict[str, Any], info: dict[str, Any] | None = None) -> np.ndarray:
        state = obs["state"]
        dual_latched = bool(state[18] > 0.5 and state[19] > 0.5)

        # Update closed-loop Delta-z estimator on every 10 Hz proprioception step
        if self.guidance is not None:
            telem = obs.get("telemetry", {})
            z_actual_mean = 0.5 * (float(state[2]) + float(state[11]))
            vz_actual_mean = 0.5 * (float(state[5]) + float(state[14]))
            z_cmd_arr = telem.get("last_cmd_z", None)
            z_cmd_mean = float(np.mean(z_cmd_arr)) if z_cmd_arr is not None else float(
                0.5 * (self._last_action[2] + self._last_action[5])
            )
            self.guidance.update_delta_z(
                dual_latched=dual_latched,
                thrust_z_n=telem.get("thrust_z_n", None),
                acc_z_mps2=telem.get("acc_z_mps2", None),
                z_cmd_mean=z_cmd_mean,
                z_actual_mean=z_actual_mean,
                vz_actual_mean=vz_actual_mean,
            )

        # Deliver delayed chunk if latency countdown completes
        if self._pending_chunk is not None:
            self._pending_countdown -= 1
            if self._pending_countdown <= 0:
                d = int(self.cfg.delay_steps)
                n = int(self.cfg.n_exec)
                self._chunk_queue = [a.copy() for a in self._pending_chunk[d : d + n]]
                self._pending_chunk = None

        # Trigger new chunk inference when queue is empty (or needs prefetch for delay_steps)
        if not self._chunk_queue and self._pending_chunk is None:
            chunk = self._infer_chunk(obs, dual_latched=dual_latched)
            d = int(self.cfg.delay_steps)
            n = int(self.cfg.n_exec)
            if d == 0:
                self._chunk_queue = [a.copy() for a in chunk[:n]]
            else:
                self._pending_chunk = chunk
                self._pending_countdown = d

        if self._chunk_queue:
            act = self._chunk_queue.pop(0)
        else:
            # During initial d delay steps before first chunk returns, hold last setpoint
            act = self._last_action.copy()

        self._last_action = act.astype(np.float32).copy()
        return self._last_action
