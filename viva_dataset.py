# Viva Dataset
# 7-frame structure: condition frames + future_state + value (no future camera images)
# [0] blank, [1] state, [2] cam_left, [3] cam_right, [4] cam_high,
# [5] future_state, [6] value

import os
import bisect
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class VivaDataset(Dataset):
    """
    Viva Dataset: predicts future state vector + value only .
    Future state is loaded from frame_index + future_offset.
    """

    def __init__(
        self,
        data_paths: Optional[List[str]] = None,
        video_height: int = 384,
        video_width: int = 320,
        state_stats: Optional[Dict] = None,
        skip_video_decoding: bool = False,
        max_samples: Optional[int] = None,
        future_offset: int = 75,
        task_configs: Optional[List[Dict]] = None,
        value_design: Optional[Dict] = None,
        milestones_jsonl: Optional[str] = None,
        num_neg_states: int = 4,
        subdataset_ep_offsets: Optional[List[int]] = None,
        subgoals_cache_path: Optional[str] = None,
    ):
        self.video_height = video_height
        self.video_width = video_width
        self.max_samples = max_samples
        self.future_offset = future_offset
        self.num_neg_states = int(num_neg_states)

        # Optional cosmos-predicted sub-goal latents produced by
        # pipeline/stages/sub_goal_predictor.py. dict[(ep, frame_idx)] → tensor
        # of shape (48, T', H', W') (VAE-encoded predicted milestone window).
        # When present, __getitem__ surfaces a 'subgoal_latent' key per sample
        # that viva_model.py can use to supervise the future_state slot.
        self._subgoals_cache = None
        self._subgoals_cache_path = subgoals_cache_path
        if subgoals_cache_path:
            import torch as _torch
            logger.info(f"  loading sub-goals cache: {subgoals_cache_path}")
            self._subgoals_cache = _torch.load(subgoals_cache_path,
                                               map_location="cpu",
                                               weights_only=False)
            logger.info(f"  loaded {len(self._subgoals_cache)} sub-goal latents "
                        f"(stride coverage; missing keys fall back to 14-D state)")

        # V-time / V-sim staged supervision (idea.md). If unset → legacy linear value.
        if value_design is not None:
            self.num_stages = int(value_design.get('num_stages', 1))
            self.t1 = int(value_design.get('ordinary_steps', 1))
            self.t2 = int(value_design.get('critical_steps', 1))
            self.v_stage = float(value_design.get('v_stage', 1.0))
            # future_state head target rule:
            #   'current'           — future = frame + critical_phase_length (sliding, both phases) [default]
            #   'milestone_fixed'   — Setting A: future = stage_end - 1 for all frames in stage
            #   'sliding_then_hold' — Setting B: ordinary slides; critical pinned to stage_end - 1
            self.future_state_rule = str(
                value_design.get('future_state_rule', 'current')).strip()
            _ALLOWED_RULES = (
                "current", "milestone_fixed", "sliding_then_hold",
                # multi-critical extensions:
                "milestone_during_critical",       # V2: ord→t+offset, crit→stage milestone
                "fragment_end_during_critical",    # V3: ord→t+offset, crit→end-of-current-fragment
            )
            if self.future_state_rule not in _ALLOWED_RULES:
                raise ValueError(
                    f"value_design.future_state_rule must be one of "
                    f"{_ALLOWED_RULES}, got {self.future_state_rule!r}")
            if self.t1 < 1 or self.t2 < 1 or self.num_stages < 1:
                raise ValueError(
                    "value_design requires num_stages>=1, ordinary_steps>=1, critical_steps>=1")
            self.use_staged_value = True
            # multi-critical value signal: when true, value(t) interpolates linearly
            # between critical-event-ends across the WHOLE episode (Σ events as anchors)
            # rather than ramping per-stage. Anchored to critical_windows in the
            # milestones JSONL (each milestone entry has "critical_windows": [[s,e]...]).
            self.use_multi_critical_value = bool(value_design.get('multi_critical', False))
            # value formulation switch: 'multi_critical_flat' (default, existing
            # behaviour), 'staged_equal_split' (per-stage equal split, bounded
            # by 1, see _compute_value Mode 0), or 'dual_slope' (strictly
            # increasing per-frame, Δ_crit = r·Δ_ord, see docs/dual_slope.md).
            self.value_formulation = str(
                value_design.get('formulation', 'multi_critical_flat')).strip()
            _ALLOWED_FORMS = ("multi_critical_flat", "staged_equal_split", "dual_slope")
            if self.value_formulation not in _ALLOWED_FORMS:
                raise ValueError(
                    f"value_design.formulation must be one of {_ALLOWED_FORMS}, "
                    f"got {self.value_formulation!r}")
            # dual_slope: ratio r = Δ_crit / Δ_ord (default 3 per dual_value_assign.md)
            self.dual_slope_r = float(value_design.get('dual_slope_r', 3.0))
            if self.value_formulation == 'dual_slope' and self.dual_slope_r <= 0:
                raise ValueError(f"dual_slope_r must be > 0, got {self.dual_slope_r}")
            # dual_slope event definition:
            #   'window' (default, M = #critical_windows; one event-frame at ce-1
            #             per window — matches the original dual_value_assign.md
            #             example M=24 for ep0)
            #   'frame'  (M = #critical_frames = sum(ce-cs); every frame inside
            #             any critical_window gets Δ_crit. Larger M → critical
            #             phases contribute a larger share of value, makes the
            #             curve visibly stepped instead of effectively-linear.)
            self.dual_slope_event_def = str(
                value_design.get('dual_slope_event_def', 'window')).strip()
            if self.dual_slope_event_def not in ('window', 'frame'):
                raise ValueError(
                    f"dual_slope_event_def must be 'window' or 'frame', "
                    f"got {self.dual_slope_event_def!r}")
            # cache of per-episode pre-computed value curves for dual_slope
            self._dual_slope_curves: Dict[int, "np.ndarray"] = {}
            logger.info(
                f"  Value design: N={self.num_stages}, T1={self.t1}, "
                f"T2={self.t2}, V_stage={self.v_stage}, "
                f"future_state_rule={self.future_state_rule}, "
                f"multi_critical={self.use_multi_critical_value}, "
                f"formulation={self.value_formulation}"
                + (f", dual_slope_r={self.dual_slope_r}, "
                   f"dual_slope_event_def={self.dual_slope_event_def}"
                   if self.value_formulation == 'dual_slope' else ''))
        else:
            self.num_stages = 0
            self.t1 = 0
            self.t2 = 0
            self.v_stage = 1.0
            self.future_state_rule = "current"
            self.use_staged_value = False
            self.use_multi_critical_value = False

        # Per-subdataset episode-index offsets for multi-task milestones (e.g.
        # [0, 100, 200] so towel ep 0 / candy ep 0 / coffee ep 0 map to JSONL
        # rows 0 / 100 / 200 respectively).  Optional; falls back to no offset.
        self._subdataset_ep_offsets = subdataset_ep_offsets

        # Optional per-episode milestone boundaries (extracted by Qwen-VL).
        # Maps episode_idx → list of (start_frame, critical_frame) tuples.
        # critical_frame is where the VLM marked the "final approach" of that
        # milestone begins. If the JSONL only has "start_frame" (older format),
        # we fall back to deriving critical_frame from future_offset.
        self._episode_milestones: Dict[int, List[tuple]] = {}
        # Per-episode flat sorted list of critical-window (start, end_excl) tuples.
        # Populated when milestones JSONL entries include "critical_windows" arrays.
        self._episode_critical_windows: Dict[int, List[tuple]] = {}
        if milestones_jsonl is not None:
            import json as _json
            with open(milestones_jsonl) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = _json.loads(line)
                    pairs = []
                    all_cws = []
                    for m in row["milestones"]:
                        s = int(m["start_frame"])
                        c = int(m.get("critical_frame", s))   # fallback for old format
                        if c < s:
                            c = s
                        pairs.append((s, c))
                        for cw in m.get("critical_windows", []):
                            all_cws.append((int(cw[0]), int(cw[1])))
                    pairs.sort(key=lambda x: x[0])
                    all_cws.sort()
                    # Force first stage to begin at frame 0; keep its critical_frame.
                    if pairs and pairs[0][0] != 0:
                        pairs[0] = (0, pairs[0][1])
                    ep = int(row["episode_idx"])
                    self._episode_milestones[ep] = pairs
                    if all_cws:
                        self._episode_critical_windows[ep] = all_cws
            logger.info(f"  Loaded milestones for {len(self._episode_milestones)} "
                        f"episodes from {milestones_jsonl}")
            if self._episode_critical_windows:
                logger.info(f"  Loaded critical_windows for {len(self._episode_critical_windows)} "
                            f"episodes (avg {sum(len(v) for v in self._episode_critical_windows.values())/len(self._episode_critical_windows):.1f} per ep)")

        self._subdataset_to_task_id = None
        self.task_configs = task_configs

        if task_configs is not None:
            all_data_paths = []
            self._subdataset_to_task_id = {}
            sub_ds_counter = 0
            for task_idx, tc in enumerate(task_configs):
                for dp in tc['data_paths']:
                    all_data_paths.append(dp)
                    self._subdataset_to_task_id[sub_ds_counter] = task_idx
                    sub_ds_counter += 1
            data_paths = all_data_paths
            logger.info(f"Multi-task mode: {len(task_configs)} tasks, "
                        f"{len(data_paths)} sub-datasets")
        else:
            if data_paths is None:
                raise ValueError("Either data_paths or task_configs must be provided")

        if state_stats is not None:
            self.state_min = torch.tensor(state_stats['state_min'], dtype=torch.float32)
            self.state_max = torch.tensor(state_stats['state_max'], dtype=torch.float32)
        else:
            self.state_min = torch.tensor([-3.0] * 14, dtype=torch.float32)
            self.state_max = torch.tensor([3.0] * 14, dtype=torch.float32)

        from giga_datasets.datasets.dataset import load_dataset

        logger.info("=" * 60)
        logger.info("Loading LeRobot datasets (Viva)...")
        logger.info(f"  Future offset: {future_offset} frames")
        logger.info("=" * 60)

        configs = []
        for input_dir in data_paths:
            configs.append({
                "_class_name": "LeRobotDataset",
                "data_path": str(input_dir),
                "skip_video_decoding": skip_video_decoding,
                # Public ALOHA datasets here have inter-episode timestamp
                # discontinuities (~22 s jumps) that LeRobot's boundary-mask
                # fails to skip on this revision, so the within-episode check
                # trips. We don't depend on the absolute timestamps anyway —
                # only on frame_index ordering. Set the tolerance well above
                # any realistic episode length to disable the check in practice.
                "tolerance_s": 100.0,
            })

        self.lerobot_dataset = load_dataset(configs)
        logger.info(f"  Total samples: {len(self.lerobot_dataset)}")

        if not hasattr(self.lerobot_dataset, 'cumulative_sizes'):
            cumsum = []
            total = 0
            for ds in self.lerobot_dataset.datasets:
                total += len(ds)
                cumsum.append(total)
            self.lerobot_dataset.cumulative_sizes = cumsum

        self._subdataset_episode_lengths = []
        max_episode_length = 0
        for dataset in self.lerobot_dataset.datasets:
            sub_lengths = []
            meta = dataset.dataset.meta
            total_episodes = meta.info["total_episodes"]
            for episode_idx in range(total_episodes):
                length = int(meta.episodes[episode_idx]['length'])
                sub_lengths.append(length)
                max_episode_length = max(max_episode_length, length)
            self._subdataset_episode_lengths.append(sub_lengths)

        self.max_episode_length = max_episode_length
        logger.info(f"  Max episode length: {max_episode_length}")
        logger.info(f"  Video size: {video_height}x{video_width}")
        logger.info(f"  State range: [{self.state_min.min():.2f}, {self.state_max.max():.2f}]")

        self._total_samples = len(self.lerobot_dataset)
        self._sample_indices = None
        if self.max_samples is not None and self.max_samples > 0:
            self._effective_length = min(self.max_samples, self._total_samples)
            if self._effective_length < self._total_samples:
                rng = np.random.RandomState(42)
                self._sample_indices = rng.choice(
                    self._total_samples, size=self._effective_length, replace=False)
        else:
            self._effective_length = self._total_samples

    def _get_subdataset_index(self, global_idx: int) -> int:
        return bisect.bisect_right(self.lerobot_dataset.cumulative_sizes, global_idx)

    def __len__(self) -> int:
        return self._effective_length

    def _process_image(self, img) -> torch.Tensor:
        import torch.nn.functional as F
        if isinstance(img, torch.Tensor):
            if img.dim() == 3:
                image = img.float() if img.shape[0] == 3 else img.permute(2, 0, 1).float()
            else:
                image = img.float()
            if image.max() > 1.0:
                image = image / 255.0
        elif hasattr(img, 'convert'):
            img_np = np.array(img.convert('RGB')).astype(np.float32) / 255.0
            image = torch.from_numpy(img_np).permute(2, 0, 1)
        else:
            raise ValueError(f"Unsupported image type: {type(img)}")

        c, h, w = image.shape
        target_h, target_w = self.video_height, self.video_width
        scale = min(target_h / h, target_w / w)
        new_h, new_w = int(h * scale), int(w * scale)
        image = F.interpolate(image.unsqueeze(0), size=(new_h, new_w),
                              mode='bilinear', align_corners=False).squeeze(0)
        pad_h, pad_w = target_h - new_h, target_w - new_w
        image = F.pad(image, (pad_w // 2, pad_w - pad_w // 2,
                              pad_h // 2, pad_h - pad_h // 2), value=0)
        return image

    def _compute_value(self, frame_idx: int, episode_length: int,
                       episode_idx: Optional[int] = None):
        """
        Returns (value_in_0_1, is_critical).

        Three modes (in priority order):
          1. Real milestones: if `episode_idx` matches a row in the loaded
             milestones JSONL, use the *actual* per-frame stage labels
             (start_frames list) to determine stage_idx and within-stage
             position. Stage count N = len(start_frames).
          2. Synthetic stages from frame_idx (when `value_design` is set
             but no milestones are loaded).
          3. Legacy linear decreasing value.

        Within each stage, the ordinary→critical split inside the stage is
        T1 / (T1+T2) of the stage length (top of stage = critical region).
        """
        # Mode 3: legacy
        if not self.use_staged_value:
            if episode_length <= 1:
                return 0.5, False
            return (episode_length - frame_idx - 1) / (episode_length - 1), False

        # Mode -1: dual_slope formulation (see docs/dual_slope.md).
        # Per-frame increment: Δ_crit at critical-event frames, Δ_ord elsewhere.
        # M = number of VLM-labeled critical_windows for this episode (one
        # event-frame per window: ce-1, matching the SES cw_end convention).
        # Normalized so v[T-1] = 1 exactly. Strictly non-decreasing, no plateaus.
        if (getattr(self, 'value_formulation', None) == 'dual_slope'
                and episode_idx is not None
                and episode_idx in self._episode_critical_windows):
            import numpy as _np
            T_ep = int(episode_length)
            curve = self._dual_slope_curves.get(episode_idx)
            if curve is None or len(curve) != T_ep:
                cws = self._episode_critical_windows[episode_idx]
                if self.dual_slope_event_def == 'frame':
                    # every frame inside any critical_window gets Δ_crit
                    event_frames = sorted({f for cs, ce in cws
                                           for f in range(max(0, cs),
                                                          min(T_ep, ce))})
                else:  # 'window'
                    event_frames = sorted({max(0, min(T_ep - 1, ce - 1))
                                           for _, ce in cws})
                M = len(event_frames)
                r = self.dual_slope_r
                denom = (r - 1.0) * M + T_ep
                d_ord = 1.0 / denom
                d_crit = r / denom
                inc = _np.full(T_ep, d_ord, dtype=_np.float64)
                for ef in event_frames:
                    inc[ef] = d_crit
                # v[0] = 0; v[t] = sum_{k=1..t} inc[k]   (paper convention)
                curve = _np.zeros(T_ep, dtype=_np.float64)
                if T_ep > 1:
                    curve[1:] = _np.cumsum(inc[1:])
                    if curve[-1] > 0:
                        curve = curve / curve[-1]   # ensure v[T-1] = 1 exactly
                self._dual_slope_curves[episode_idx] = curve
            v = float(curve[max(0, min(T_ep - 1, int(frame_idx)))])
            in_crit = any(cs <= frame_idx < ce
                          for cs, ce in self._episode_critical_windows[episode_idx])
            return v, in_crit

        # Mode 0: staged_equal_split formulation.
        # Each stage owns 1/N of [0,1]. Within stage i: ordinary phase ⊕ critical
        # phase, each owning 1/(2N). The K_i critical events of stage i partition
        # the critical-phase share equally (1/(2N*K_i) per event).
        # Anchor values inside stage i:
        #   φ_i(s_i)              = 0
        #   φ_i(o_i)              = 1/(2N)        where o_i = start of first cw in stage i
        #   φ_i(e^(i)_k)          = 1/(2N) + k/(2N K_i)   for k = 1..K_i
        #   φ_i(t >= e^(i)_{K_i}) = 1/N           (plateau until next stage)
        # v(t) = (i-1)/N + φ_i(t).  Always in [0, 1].
        if (getattr(self, 'value_formulation', None) == 'staged_equal_split'
                and episode_idx is not None
                and episode_idx in self._episode_milestones):
            pairs = self._episode_milestones[episode_idx]
            cws_flat = self._episode_critical_windows.get(episode_idx, [])
            N = len(pairs)
            # locate stage
            stage_idx0 = 0
            for k in range(N):
                if frame_idx >= pairs[k][0]:
                    stage_idx0 = k
                else:
                    break
            i = stage_idx0 + 1
            stage_start = pairs[stage_idx0][0]
            stage_end = pairs[stage_idx0 + 1][0] if stage_idx0 + 1 < N else episode_length
            stage_base = (i - 1) / N

            # critical windows assigned to this stage (by their START frame)
            stage_cws = [(cs, ce) for (cs, ce) in cws_flat
                         if stage_start <= cs < stage_end]
            stage_cws.sort(key=lambda x: x[1])
            # clip event-end frames into [stage_start+1, stage_end-1] so the
            # within-stage formula stays well-defined when cws extend past the
            # next stage start (annotation quirk on aloha-coffee ep 1, etc.).
            K = len(stage_cws)
            in_crit = any(cs <= frame_idx < ce for cs, ce in stage_cws)
            if K == 0:
                # no critical events in this stage → linear ramp across the stage
                ord_len = max(stage_end - stage_start, 1)
                f = max(0.0, min((frame_idx - stage_start) / ord_len, 1.0))
                v = stage_base + (1.0 / N) * f
                return min(v, 1.0), in_crit

            ord_end = max(stage_start + 1, min(stage_cws[0][0], stage_end - 1))
            cw_ends = [max(stage_start + 1,
                           min(ce - 1, stage_end - 1)) for _, ce in stage_cws]

            if frame_idx <= stage_start:
                return stage_base, in_crit
            if frame_idx < ord_end:
                f = max(0.0, min((frame_idx - stage_start) / max(ord_end - stage_start, 1), 1.0))
                v = stage_base + (1.0 / (2 * N)) * f
                return min(v, 1.0), in_crit
            completed = sum(1 for ee in cw_ends if ee <= frame_idx)
            if completed >= K:
                return min(i / N, 1.0), in_crit
            if completed == 0:
                prev_anchor, next_anchor = ord_end, cw_ends[0]
                v_prev = stage_base + 1.0 / (2 * N)
                v_next = stage_base + 1.0 / (2 * N) + 1.0 / (2 * N * K)
            else:
                prev_anchor = cw_ends[completed - 1]
                next_anchor = cw_ends[completed]
                v_prev = stage_base + 1.0 / (2 * N) + completed       * (1.0 / (2 * N * K))
                v_next = stage_base + 1.0 / (2 * N) + (completed + 1) * (1.0 / (2 * N * K))
            span = max(next_anchor - prev_anchor, 1)
            f = max(0.0, min((frame_idx - prev_anchor) / span, 1.0))
            v = v_prev + f * (v_next - v_prev)
            return min(v, 1.0), in_crit

        # Multi-critical value: piecewise-linear interpolation over the sorted
        # critical-event-ends across the whole episode. Each critical event
        # contributes 1/M to the total value. Anchored: value(e_i - 1) = i/M.
        # Between events, value linearly interpolates.
        if (self.use_multi_critical_value
                and episode_idx is not None
                and episode_idx in self._episode_critical_windows):
            cws = self._episode_critical_windows[episode_idx]
            M = len(cws)
            if M > 0:
                event_ends = [ce - 1 for _, ce in cws]   # last-frame-in-window
                # count of events whose end is <= frame_idx
                completed = 0
                for ee in event_ends:
                    if ee <= frame_idx:
                        completed += 1
                    else:
                        break
                prev_anchor = event_ends[completed - 1] if completed > 0 else 0
                next_anchor = event_ends[completed] if completed < M else episode_length - 1
                span = max(next_anchor - prev_anchor, 1)
                progress = max(0.0, min(1.0, (frame_idx - prev_anchor) / span))
                v = (completed + progress) / M
                # is_critical: is the frame inside any critical-window
                in_crit = any(cs <= frame_idx < ce for cs, ce in cws)
                return v, in_crit

        T1, T2 = self.t1, self.t2

        # Mode 1: real milestones for this episode (with VLM-provided
        # critical_frame). Each entry in self._episode_milestones is a list of
        # (start_frame, critical_frame) tuples. The ordinary phase of stage i
        # runs [start_i, critical_i); the critical phase runs [critical_i, start_{i+1}).
        if episode_idx is not None and episode_idx in self._episode_milestones:
            pairs = self._episode_milestones[episode_idx]
            N = len(pairs)
            # Find which stage this frame belongs to (last start ≤ frame_idx)
            stage_idx0 = 0
            for k in range(N):
                if frame_idx >= pairs[k][0]:
                    stage_idx0 = k
                else:
                    break
            i = stage_idx0 + 1
            stage_start, crit_start = pairs[stage_idx0]
            stage_end = pairs[stage_idx0 + 1][0] if stage_idx0 + 1 < N else episode_length
            # Guard against degenerate boundaries
            if crit_start <= stage_start:
                crit_start = stage_start + 1
            if crit_start >= stage_end:
                crit_start = stage_end - 1
            ord_len_real = max(crit_start - stage_start, 1)
            crit_len_real = max(stage_end - crit_start, 1)

            v_total = N * self.v_stage
            if frame_idx < crit_start:
                # Ordinary: rises (i-1)V → (i-1)V + V/2 over ord_len_real frames
                f_in_ord = frame_idx - stage_start
                v_global = (i - 1) * self.v_stage + 0.5 * self.v_stage * (f_in_ord + 1) / ord_len_real
                is_critical = False
            else:
                # Critical: rises (i-1)V + V/2 → i·V over crit_len_real frames
                f_in_crit = frame_idx - crit_start
                v_global = (i - 1) * self.v_stage + self.v_stage / 2 + \
                           0.5 * self.v_stage * (f_in_crit + 1) / crit_len_real
                is_critical = True
            return v_global / v_total, is_critical

        # Mode 2: synthetic stages from frame_idx
        N = self.num_stages
        period = T1 + T2
        denom = max(episode_length - 1, 1)
        p = frame_idx * (N * period) / denom
        p = min(max(p, 0.0), N * period)

        i_zero = min(int(p // period), N - 1)
        i = i_zero + 1
        intra = p - i_zero * period

        v_total = N * self.v_stage
        if intra <= T1:
            t = intra
            r1 = self.v_stage / (2 * T1)
            v_global = (i - 1) * self.v_stage + r1 * t
            is_critical = False
        else:
            k = intra - T1
            r2 = self.v_stage / (2 * T2)
            v_global = (i - 1) * self.v_stage + self.v_stage / 2 + r2 * k
            is_critical = True

        return v_global / v_total, is_critical

    def _normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        state = torch.clamp(state, self.state_min, self.state_max)
        state_normalized = (state - self.state_min) / (self.state_max - self.state_min + 1e-8)
        return state_normalized * 2 - 1

    def _load_state(self, sample) -> torch.Tensor:
        state_raw = sample.get('observation.state', None)
        if state_raw is not None:
            if isinstance(state_raw, torch.Tensor):
                return self._normalize_state(state_raw.float())
            return self._normalize_state(torch.tensor(state_raw, dtype=torch.float32))
        return torch.zeros(14)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        try:
            actual_idx = idx
            if self._sample_indices is not None:
                actual_idx = int(self._sample_indices[idx])

            sample = self.lerobot_dataset[actual_idx]

            sub_ds_idx = self._get_subdataset_index(actual_idx)
            frame_index = sample['frame_index'].item() if isinstance(sample['frame_index'], torch.Tensor) else sample['frame_index']
            episode_index_local = sample['episode_index'].item() if isinstance(sample['episode_index'], torch.Tensor) else sample['episode_index']
            episode_length = self._subdataset_episode_lengths[sub_ds_idx][episode_index_local]
            # Multi-task milestones disambiguation: add the per-subdataset offset
            # so milestones for towel ep 0 and coffee ep 0 don't collide.
            if getattr(self, '_subdataset_ep_offsets', None):
                episode_index = self._subdataset_ep_offsets[sub_ds_idx] + episode_index_local
            else:
                episode_index = episode_index_local

            state_normalized = self._load_state(sample)

            cam_high_raw = sample.get('observation.images.cam_high', None)
            cam_left_raw = sample.get('observation.images.cam_left_wrist', None)
            cam_right_raw = sample.get('observation.images.cam_right_wrist', None)

            cam_high = self._process_image(cam_high_raw) if cam_high_raw is not None else torch.zeros(3, self.video_height, self.video_width)
            cam_left_wrist = self._process_image(cam_left_raw) if cam_left_raw is not None else torch.zeros(3, self.video_height, self.video_width)
            cam_right_wrist = self._process_image(cam_right_raw) if cam_right_raw is not None else torch.zeros(3, self.video_height, self.video_width)

            # future_state head target: switchable per value_design.future_state_rule
            #   'current'           — future = frame + critical_phase_length (sliding everywhere)
            #   'milestone_fixed'   — future = stage_end - 1 (Setting A)
            #   'sliding_then_hold' — ordinary slides; critical pinned to stage_end - 1 (Setting B)
            # All rules fall back to the fixed `future_offset` when no milestones
            # are loaded for this episode.
            future_frame_idx = min(frame_index + self.future_offset,
                                   episode_length - 1)
            if episode_index in self._episode_milestones:
                pairs = self._episode_milestones[episode_index]
                stage_idx = 0
                for k in range(len(pairs)):
                    if pairs[k][0] <= frame_index:
                        stage_idx = k
                _start, crit_start = pairs[stage_idx]
                stage_end = pairs[stage_idx + 1][0] if stage_idx + 1 < len(pairs) else episode_length
                milestone_frame = max(stage_end - 1, 0)
                if self.future_state_rule in ("milestone_during_critical",
                                              "fragment_end_during_critical"):
                    # Multi-critical rules: ordinary uses fixed future_offset.
                    # Critical is "is frame inside any critical-window for this episode".
                    cws = self._episode_critical_windows.get(episode_index, [])
                    in_cw = None  # tuple (start, end_excl) if inside
                    for cs, ce in cws:
                        if cs <= frame_index < ce:
                            in_cw = (cs, ce)
                            break
                    if in_cw is not None:
                        if self.future_state_rule == "milestone_during_critical":
                            # V2: predict the stage-end milestone state
                            future_frame_idx = min(milestone_frame, episode_length - 1)
                        else:
                            # V3: predict the end of the CURRENT critical fragment
                            future_frame_idx = min(in_cw[1] - 1, episode_length - 1)
                    else:
                        # Ordinary: simple sliding by self.future_offset
                        future_frame_idx = min(frame_index + self.future_offset,
                                               episode_length - 1)
                elif self.future_state_rule == "milestone_fixed":
                    future_frame_idx = min(milestone_frame, episode_length - 1)
                elif self.future_state_rule == "sliding_then_hold":
                    if frame_index < crit_start:                   # ordinary phase
                        per_stage_offset = max(stage_end - crit_start, 1)
                        future_frame_idx = min(frame_index + per_stage_offset,
                                               episode_length - 1)
                    else:                                          # critical phase
                        future_frame_idx = min(milestone_frame, episode_length - 1)
                else:                                              # 'current' (default)
                    per_stage_offset = max(stage_end - crit_start, 1)
                    future_frame_idx = min(frame_index + per_stage_offset,
                                           episode_length - 1)
            delta = future_frame_idx - frame_index

            if delta > 0:
                future_actual_idx = actual_idx + delta
                future_sample = self.lerobot_dataset[future_actual_idx]
                future_state_normalized = self._load_state(future_sample)
            else:
                future_state_normalized = state_normalized.clone()

            # Milestone-completion image + state: cam_high and proprio state at
            # the last frame of the current stage. Adjacency = how close
            # future_frame_idx is to milestone_frame within the stage, in [0, 1]:
            #   1.0 when future_frame_idx == milestone_frame, 0 when distance
            #   exceeds the stage length. Used to ranked-supervise the
            #   (milestone_image, future_state) pair.
            # neg_states: K proprio states sampled from frames OUTSIDE the
            #   current stage in the SAME episode. Used as hinge negatives.
            milestone_image = torch.zeros(3, self.video_height, self.video_width)
            milestone_state = torch.zeros(14)
            adjacency = 0.0
            neg_states = torch.zeros(self.num_neg_states, 14)
            has_milestone = False
            if episode_index in self._episode_milestones:
                pairs = self._episode_milestones[episode_index]
                stage_idx = 0
                for k in range(len(pairs)):
                    if pairs[k][0] <= frame_index:
                        stage_idx = k
                stage_start = pairs[stage_idx][0]
                stage_end = pairs[stage_idx + 1][0] if stage_idx + 1 < len(pairs) else episode_length
                stage_length = max(stage_end - stage_start, 1)
                milestone_frame = max(stage_end - 1, 0)
                milestone_frame = min(milestone_frame, episode_length - 1)
                ms_delta = milestone_frame - frame_index
                ms_actual_idx = actual_idx + ms_delta
                try:
                    ms_sample = self.lerobot_dataset[ms_actual_idx]
                    ms_raw = ms_sample.get('observation.images.cam_high', None)
                    if ms_raw is not None:
                        milestone_image = self._process_image(ms_raw)
                        milestone_state = self._load_state(ms_sample)
                        # Adjacency is measured against the CURRENT frame's
                        # distance to milestone_frame (not future_frame's).
                        # This makes sim(image, current_state) peak at the
                        # milestone frame and rise monotonically through the
                        # critical phase.
                        adjacency = max(
                            0.0,
                            1.0 - abs(frame_index - milestone_frame) / stage_length,
                        )
                        has_milestone = True

                        # Sample K out-of-stage frames in the same episode.
                        valid_neg = [f for f in range(episode_length)
                                     if f < stage_start or f >= stage_end]
                        if self.num_neg_states > 0 and len(valid_neg) > 0:
                            replace = len(valid_neg) < self.num_neg_states
                            neg_frames = np.random.choice(
                                valid_neg, size=self.num_neg_states, replace=replace)
                            for k, nf in enumerate(neg_frames):
                                try:
                                    neg_sample = self.lerobot_dataset[actual_idx + (int(nf) - frame_index)]
                                    neg_states[k] = self._load_state(neg_sample)
                                except Exception:
                                    pass
                except Exception as e:
                    logger.warning(f"Milestone image load failed (ep={episode_index} "
                                   f"frame={milestone_frame}): {e}")

            value, is_critical = self._compute_value(frame_index, episode_length, episode_index)
            # Direct y_t supervision (no [0,1] → [-1,1] normalization). Keeps the
            # dict key "value_normalized" for backward-compat with the trainer,
            # but the actual value is the raw target in [0, 1].
            value_normalized = float(value)
            task_id = self._subdataset_to_task_id[sub_ds_idx] if self._subdataset_to_task_id else 0

            # Optional cosmos-predicted sub-goal latent for this (ep, frame).
            # Shape (48, T', H', W') as written by pipeline/stages/sub_goal_predictor.py
            # → encoded by the same Wan VAE used at training time. May be missing
            # for frames not covered by the pre-compute stride; viva_model.py
            # treats absent (zero-magnitude) entries as "no subgoal supervision."
            subgoal_latent = None
            has_subgoal = False
            if self._subgoals_cache is not None:
                k = (int(episode_index), int(frame_index))
                if k in self._subgoals_cache:
                    subgoal_latent = self._subgoals_cache[k].to(torch.float32)
                    has_subgoal = True

            out = {
                'cam_high': cam_high,
                'cam_left_wrist': cam_left_wrist,
                'cam_right_wrist': cam_right_wrist,
                'state': state_normalized,
                'future_state': future_state_normalized,
                'milestone_image': milestone_image,
                'milestone_state': milestone_state,
                'neg_states': neg_states,
                'adjacency': torch.tensor(adjacency, dtype=torch.float32),
                'has_milestone': torch.tensor(has_milestone, dtype=torch.bool),
                'value': torch.tensor(value, dtype=torch.float32),
                'value_normalized': torch.tensor(value_normalized, dtype=torch.float32),
                'is_critical': torch.tensor(is_critical, dtype=torch.bool),
                'frame_idx': frame_index,
                'episode_length': episode_length,
                'future_frame_idx': future_frame_idx,
                'task_id': task_id,
                'has_subgoal': torch.tensor(has_subgoal, dtype=torch.bool),
            }
            if subgoal_latent is not None:
                out['subgoal_latent'] = subgoal_latent
            return out

        except Exception as e:
            logger.warning(f"Error loading sample idx={idx}: {e}")
            dummy_img = torch.zeros(3, self.video_height, self.video_width)
            return {
                'cam_high': dummy_img.clone(), 'cam_left_wrist': dummy_img.clone(),
                'cam_right_wrist': dummy_img.clone(), 'state': torch.zeros(14),
                'future_state': torch.zeros(14),
                'milestone_image': dummy_img.clone(),
                'milestone_state': torch.zeros(14),
                'neg_states': torch.zeros(self.num_neg_states, 14),
                'adjacency': torch.tensor(0.0, dtype=torch.float32),
                'has_milestone': torch.tensor(False, dtype=torch.bool),
                'value': torch.tensor(0.5), 'value_normalized': torch.tensor(0.0),
                'is_critical': torch.tensor(False, dtype=torch.bool),
                'frame_idx': 0, 'episode_length': 1, 'future_frame_idx': 0, 'task_id': 0,
            }


def viva_collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    out = {
        'cam_high': torch.stack([b['cam_high'] for b in batch]),
        'cam_left_wrist': torch.stack([b['cam_left_wrist'] for b in batch]),
        'cam_right_wrist': torch.stack([b['cam_right_wrist'] for b in batch]),
        'state': torch.stack([b['state'] for b in batch]),
        'future_state': torch.stack([b['future_state'] for b in batch]),
        'milestone_image': torch.stack([b['milestone_image'] for b in batch]),
        'milestone_state': torch.stack([b['milestone_state'] for b in batch]),
        'neg_states': torch.stack([b['neg_states'] for b in batch]),
        'adjacency': torch.stack([b['adjacency'] for b in batch]),
        'has_milestone': torch.stack([b['has_milestone'] for b in batch]),
        'value': torch.stack([b['value'] for b in batch]),
        'value_normalized': torch.stack([b['value_normalized'] for b in batch]),
        'is_critical': torch.stack([b['is_critical'] for b in batch]),
        'frame_idx': torch.tensor([b['frame_idx'] for b in batch]),
        'episode_length': torch.tensor([b['episode_length'] for b in batch]),
        'future_frame_idx': torch.tensor([b['future_frame_idx'] for b in batch]),
        'task_id': torch.tensor([b['task_id'] for b in batch], dtype=torch.long),
        'has_subgoal': torch.stack([b['has_subgoal'] for b in batch]),
    }
    # Only stack subgoal_latent if every item has it AND all shapes agree.
    if all('subgoal_latent' in b for b in batch):
        shapes = {tuple(b['subgoal_latent'].shape) for b in batch}
        if len(shapes) == 1:
            out['subgoal_latent'] = torch.stack([b['subgoal_latent'] for b in batch])
    return out


def compute_dataset_state_stats(data_paths):
    """Compute state min/max statistics across all datasets."""
    from giga_datasets.datasets.dataset import load_dataset

    configs = [{"_class_name": "LeRobotDataset", "data_path": str(p),
                "skip_video_decoding": True, "tolerance_s": 100.0}
               for p in data_paths]
    dataset = load_dataset(configs)

    all_states = []
    for i in range(len(dataset)):
        sample = dataset[i]
        state = sample.get('observation.state', None)
        if state is not None:
            if isinstance(state, torch.Tensor):
                all_states.append(state.float().numpy())
            else:
                all_states.append(np.array(state, dtype=np.float32))

    if not all_states:
        return {'state_min': [-3.0] * 14, 'state_max': [3.0] * 14}

    all_states = np.stack(all_states, axis=0)
    return {
        'state_min': all_states.min(axis=0).tolist(),
        'state_max': all_states.max(axis=0).tolist(),
    }
