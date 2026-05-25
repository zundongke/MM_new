# RoboReward adapter for the ViVa pipeline.
#
# Each row in RoboReward's training/{train,val}.jsonl is a whole episode:
#   {video: <mp4>, task: <instruction>, reward: 1..5, source_split: ...}
#
# ViVa expects per-frame samples with state + 3 cameras + future_state + value.
# RoboReward has none of those except the video, so this adapter:
#   - decodes a single frame from the mp4 on demand (decord)
#   - broadcasts it into all three camera slots
#   - zeros the 14-d state and future_state vectors
#   - turns the per-episode reward into a per-frame value via the staged
#     V-time/V-sim formulas, scaled by V_total = (reward - 1) / 4 ∈ [0, 1]
#
# Future-state supervision is meaningless here; set loss_weight_future_state=0.

import json
import logging
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

_MILESTONE_PAT = re.compile(r"^(.+)_m(\d+)\.mp4$")


def _probe_frames(path: str) -> int:
    import decord
    try:
        vr = decord.VideoReader(path, num_threads=1)
        return len(vr)
    except Exception as e:
        logger.warning(f"Probe failed for {path}: {e}")
        return 0


class RoboRewardDataset(Dataset):
    """
    Per-frame Dataset over RoboReward episodes. Returns the same keys as
    VivaDataset so viva_collate_fn works unchanged.
    """

    STATE_DIM = 14

    def __init__(
        self,
        jsonl_path: str,
        video_height: int = 384,
        video_width: int = 320,
        value_design: Optional[Dict] = None,
        frame_stride: int = 4,
        max_videos: Optional[int] = None,
        num_probe_workers: int = 16,
    ):
        self.video_height = video_height
        self.video_width = video_width
        self.frame_stride = max(1, int(frame_stride))

        # Staged supervision params (idea.md). Required for RoboReward — the
        # legacy linear value would ignore the reward label entirely.
        if value_design is None:
            value_design = {'num_stages': 1, 'ordinary_steps': 1,
                            'critical_steps': 1, 'v_stage': 1.0}
        self.num_stages = int(value_design.get('num_stages', 1))
        self.t1 = int(value_design.get('ordinary_steps', 1))
        self.t2 = int(value_design.get('critical_steps', 1))
        self.v_stage = float(value_design.get('v_stage', 1.0))
        if self.t1 < 1 or self.t2 < 1 or self.num_stages < 1:
            raise ValueError("value_design needs N>=1, T1>=1, T2>=1")

        # Load jsonl
        records = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if 'video' not in r or 'reward' not in r:
                    continue
                records.append(r)
        if max_videos is not None:
            records = records[:max_videos]
        logger.info(f"RoboReward {jsonl_path}: {len(records)} episodes")

        # Probe frame counts in parallel — required to build the flat index.
        logger.info(f"Probing frame counts ({num_probe_workers} workers)...")
        n_frames = [0] * len(records)
        with ThreadPoolExecutor(max_workers=num_probe_workers) as ex:
            fut_to_idx = {ex.submit(_probe_frames, r['video']): i
                          for i, r in enumerate(records)}
            for fut in as_completed(fut_to_idx):
                n_frames[fut_to_idx[fut]] = fut.result()

        # Drop empties; build (video_idx, frame_idx) flat index.
        self.records: List[Dict] = []
        flat_index: List[tuple] = []
        for r, n in zip(records, n_frames):
            if n < 2:
                continue
            new_idx = len(self.records)
            r = dict(r)
            r['n_frames'] = n
            self.records.append(r)
            for fi in range(0, n, self.frame_stride):
                flat_index.append((new_idx, fi))
        self.flat_index = flat_index

        n_dropped = len(records) - len(self.records)
        logger.info(f"Usable episodes: {len(self.records)} ({n_dropped} dropped); "
                    f"flat samples: {len(self.flat_index)} (stride={self.frame_stride})")
        logger.info(f"Value design: N={self.num_stages}, T1={self.t1}, "
                    f"T2={self.t2}, V_stage={self.v_stage}")

    def __len__(self) -> int:
        return len(self.flat_index)

    def _process_frame(self, frame_np: np.ndarray) -> torch.Tensor:
        # frame_np: (H, W, 3) uint8 → (3, target_h, target_w) float32 in [0, 1]
        img = torch.from_numpy(frame_np).permute(2, 0, 1).float() / 255.0
        c, h, w = img.shape
        target_h, target_w = self.video_height, self.video_width
        scale = min(target_h / h, target_w / w)
        new_h, new_w = int(h * scale), int(w * scale)
        img = F.interpolate(img.unsqueeze(0), size=(new_h, new_w),
                            mode='bilinear', align_corners=False).squeeze(0)
        pad_h, pad_w = target_h - new_h, target_w - new_w
        img = F.pad(img, (pad_w // 2, pad_w - pad_w // 2,
                          pad_h // 2, pad_h - pad_h // 2), value=0)
        return img

    def _staged_value(self, frame_idx: int, n_frames: int):
        """V-time / V-sim from idea.md, normalized to [0, 1]."""
        N, T1, T2 = self.num_stages, self.t1, self.t2
        period = T1 + T2
        denom = max(n_frames - 1, 1)
        p = frame_idx * (N * period) / denom
        p = min(max(p, 0.0), N * period)

        i_zero = min(int(p // period), N - 1)
        i = i_zero + 1
        intra = p - i_zero * period
        v_total = N * self.v_stage

        if intra <= T1:
            t = intra
            r1 = self.v_stage / (2 * T1)
            v_global = (i - 1) * self.v_stage + r1 * (t / T2)
            is_critical = False
        else:
            k = intra - T1
            r2 = self.v_stage / (2 * T2)
            v_global = (i - 1) * self.v_stage + self.v_stage / 2 + r2 * (k / T1)
            is_critical = True
        return v_global / v_total, is_critical

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        try:
            video_idx, frame_idx = self.flat_index[idx]
            rec = self.records[video_idx]

            import decord
            vr = decord.VideoReader(rec['video'], num_threads=1)
            frame_np = vr[frame_idx].asnumpy()
            img = self._process_frame(frame_np)

            staged, is_critical = self._staged_value(frame_idx, rec['n_frames'])
            # Reward 1..5 → V_total scale ∈ [0, 1]. Low-reward episodes stay near 0.
            v_scale = (float(rec['reward']) - 1.0) / 4.0
            value = staged * v_scale
            value_normalized = value * 2 - 1

            return {
                'cam_high': img,
                'cam_left_wrist': img.clone(),
                'cam_right_wrist': img.clone(),
                'state': torch.zeros(self.STATE_DIM),
                'future_state': torch.zeros(self.STATE_DIM),
                'value': torch.tensor(value, dtype=torch.float32),
                'value_normalized': torch.tensor(value_normalized, dtype=torch.float32),
                'is_critical': torch.tensor(is_critical, dtype=torch.bool),
                'frame_idx': frame_idx,
                'episode_length': rec['n_frames'],
                'future_frame_idx': frame_idx,
                'task_id': 0,
            }
        except Exception as e:
            logger.warning(f"RoboReward sample idx={idx} failed: {e}")
            dummy = torch.zeros(3, self.video_height, self.video_width)
            return {
                'cam_high': dummy, 'cam_left_wrist': dummy.clone(),
                'cam_right_wrist': dummy.clone(),
                'state': torch.zeros(self.STATE_DIM),
                'future_state': torch.zeros(self.STATE_DIM),
                'value': torch.tensor(0.0), 'value_normalized': torch.tensor(-1.0),
                'is_critical': torch.tensor(False, dtype=torch.bool),
                'frame_idx': 0, 'episode_length': 1, 'future_frame_idx': 0,
                'task_id': 0,
            }


class MilestonesDataset(Dataset):
    """
    Stage-labeled RoboReward training set: each `<orig>_m<i>.mp4` is one stage
    of length n_frames_per_clip (13 by default, see manifest.json). Stages of
    the same `<orig>` form one full episode of N stages.

    Per the manifest, only reward=5 episodes are present, so V_total is always
    achieved. The model sees a real cumulative-value curve segmented by the
    actual milestone boundaries, not a synthetic ramp.
    """

    STATE_DIM = 14

    def __init__(
        self,
        videos_root: str,
        video_height: int = 384,
        video_width: int = 320,
        ordinary_frames: int = 9,
        critical_frames: int = 4,
        v_stage: float = 1.0,
        frame_stride: int = 1,
        max_episodes: Optional[int] = None,
        num_probe_workers: int = 16,
    ):
        self.video_height = video_height
        self.video_width = video_width
        self.t1 = int(ordinary_frames)
        self.t2 = int(critical_frames)
        self.v_stage = float(v_stage)
        self.frame_stride = max(1, int(frame_stride))
        if self.t1 < 1 or self.t2 < 1:
            raise ValueError("ordinary_frames and critical_frames must be >= 1")

        # Group clip files by source-episode prefix; collect contiguous m0..m(N-1).
        files = sorted(os.listdir(videos_root))
        groups: Dict[str, List[int]] = defaultdict(list)
        for f in files:
            m = _MILESTONE_PAT.match(f)
            if not m:
                continue
            groups[m.group(1)].append(int(m.group(2)))

        episodes = []
        for base, idxs in groups.items():
            idxs = sorted(idxs)
            if idxs != list(range(len(idxs))):
                logger.warning(f"Skipping {base}: non-contiguous stages {idxs}")
                continue
            episodes.append((base, len(idxs)))
        if max_episodes is not None:
            episodes = episodes[:max_episodes]
        logger.info(f"Milestones {videos_root}: {len(episodes)} episodes, "
                    f"{sum(n for _, n in episodes)} clips")

        # Probe each clip's frame count in parallel.
        probe_paths = []
        for base, n_stages in episodes:
            for i in range(n_stages):
                probe_paths.append(os.path.join(videos_root, f"{base}_m{i}.mp4"))
        logger.info(f"Probing {len(probe_paths)} clips ({num_probe_workers} workers)...")
        n_frames_map: Dict[str, int] = {}
        with ThreadPoolExecutor(max_workers=num_probe_workers) as ex:
            fut_to_p = {ex.submit(_probe_frames, p): p for p in probe_paths}
            for fut in as_completed(fut_to_p):
                n_frames_map[fut_to_p[fut]] = fut.result()

        # Build flat (episode_idx, stage_idx, frame_in_clip) index.
        self.episodes: List[Dict] = []
        flat: List[tuple] = []
        for base, n_stages in episodes:
            stage_paths = []
            stage_n_frames = []
            ok = True
            for i in range(n_stages):
                p = os.path.join(videos_root, f"{base}_m{i}.mp4")
                nf = n_frames_map.get(p, 0)
                if nf < 2:
                    ok = False
                    break
                stage_paths.append(p)
                stage_n_frames.append(nf)
            if not ok:
                continue
            ep_idx = len(self.episodes)
            self.episodes.append({
                'base': base,
                'n_stages': n_stages,
                'stage_paths': stage_paths,
                'stage_n_frames': stage_n_frames,
            })
            for stage_idx in range(n_stages):
                for fi in range(0, stage_n_frames[stage_idx], self.frame_stride):
                    flat.append((ep_idx, stage_idx, fi))
        self.flat_index = flat

        logger.info(f"Usable episodes: {len(self.episodes)}; flat samples: {len(self.flat_index)}")
        logger.info(f"Stage shape: T1={self.t1} ordinary + T2={self.t2} critical "
                    f"per clip (V_stage={self.v_stage})")

    def __len__(self) -> int:
        return len(self.flat_index)

    def _process_frame(self, frame_np: np.ndarray) -> torch.Tensor:
        img = torch.from_numpy(frame_np).permute(2, 0, 1).float() / 255.0
        c, h, w = img.shape
        target_h, target_w = self.video_height, self.video_width
        scale = min(target_h / h, target_w / w)
        new_h, new_w = int(h * scale), int(w * scale)
        img = F.interpolate(img.unsqueeze(0), size=(new_h, new_w),
                            mode='bilinear', align_corners=False).squeeze(0)
        pad_h, pad_w = target_h - new_h, target_w - new_w
        img = F.pad(img, (pad_w // 2, pad_w - pad_w // 2,
                          pad_h // 2, pad_h - pad_h // 2), value=0)
        return img

    def _staged_value(self, stage_idx0: int, frame_in_clip: int,
                      clip_n_frames: int, n_stages: int):
        """
        idea.md V-time / V-sim using the *real* stage label.

        - stage i (1-indexed) = stage_idx0 + 1
        - within the clip, the first ratio T1/(T1+T2) of frames are ordinary,
          the rest are critical (the milestone-completion phase).
        - normalized by V_total = N_stages_in_episode * V_stage.
        """
        i = stage_idx0 + 1
        T1, T2 = self.t1, self.t2
        ordinary_len = max(1, round(clip_n_frames * T1 / (T1 + T2)))
        ordinary_len = min(ordinary_len, clip_n_frames - 1)  # leave at least 1 critical frame

        v_total = n_stages * self.v_stage
        if frame_in_clip < ordinary_len:
            # Map frame_in_clip ∈ [0, ordinary_len) → t ∈ (0, T1]
            t = (frame_in_clip + 1) * T1 / ordinary_len
            r1 = self.v_stage / (2 * T1)
            v_global = (i - 1) * self.v_stage + r1 * (t / T2)
            is_critical = False
        else:
            critical_len = clip_n_frames - ordinary_len
            # Map (frame_in_clip - ordinary_len) ∈ [0, critical_len) → k ∈ (0, T2]
            k = (frame_in_clip - ordinary_len + 1) * T2 / critical_len
            r2 = self.v_stage / (2 * T2)
            v_global = (i - 1) * self.v_stage + self.v_stage / 2 + r2 * (k / T1)
            is_critical = True
        return v_global / v_total, is_critical

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        try:
            ep_idx, stage_idx, frame_in_clip = self.flat_index[idx]
            ep = self.episodes[ep_idx]
            clip_path = ep['stage_paths'][stage_idx]
            clip_nf = ep['stage_n_frames'][stage_idx]

            import decord
            vr = decord.VideoReader(clip_path, num_threads=1)
            frame_np = vr[frame_in_clip].asnumpy()
            img = self._process_frame(frame_np)

            value, is_critical = self._staged_value(
                stage_idx, frame_in_clip, clip_nf, ep['n_stages'])
            value_normalized = value * 2 - 1

            return {
                'cam_high': img,
                'cam_left_wrist': img.clone(),
                'cam_right_wrist': img.clone(),
                'state': torch.zeros(self.STATE_DIM),
                'future_state': torch.zeros(self.STATE_DIM),
                'value': torch.tensor(value, dtype=torch.float32),
                'value_normalized': torch.tensor(value_normalized, dtype=torch.float32),
                'is_critical': torch.tensor(is_critical, dtype=torch.bool),
                'frame_idx': frame_in_clip,
                'episode_length': clip_nf,
                'future_frame_idx': frame_in_clip,
                'task_id': 0,
            }
        except Exception as e:
            logger.warning(f"Milestones sample idx={idx} failed: {e}")
            dummy = torch.zeros(3, self.video_height, self.video_width)
            return {
                'cam_high': dummy, 'cam_left_wrist': dummy.clone(),
                'cam_right_wrist': dummy.clone(),
                'state': torch.zeros(self.STATE_DIM),
                'future_state': torch.zeros(self.STATE_DIM),
                'value': torch.tensor(0.0), 'value_normalized': torch.tensor(-1.0),
                'is_critical': torch.tensor(False, dtype=torch.bool),
                'frame_idx': 0, 'episode_length': 1, 'future_frame_idx': 0,
                'task_id': 0,
            }
