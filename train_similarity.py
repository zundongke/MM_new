"""Standalone trainer for the SimilarityModule.

Usage:
    python train_similarity.py --config config/train_similarity.yaml

Reads the same dataset as the main ViVa pipeline (VivaDataset), but only
consumes the similarity-relevant fields:
    milestone_image, milestone_state, future_state, neg_states,
    adjacency, is_critical, has_milestone

Active mask per batch: (is_critical & has_milestone). Samples failing the
mask are skipped (they contribute zero to the contrastive loss).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Optional

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from similarity_model import SimilarityModule
from viva_dataset import VivaDataset, viva_collate_fn, compute_dataset_state_stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def build_dataset(cfg) -> VivaDataset:
    ds = cfg.dataset
    task_configs = None
    data_paths = None
    if hasattr(ds, 'tasks') and ds.tasks is not None:
        task_configs = [OmegaConf.to_container(t, resolve=True) for t in ds.tasks]
    elif hasattr(ds, 'data_paths') and ds.data_paths is not None:
        data_paths = list(ds.data_paths)
    else:
        raise ValueError("config.dataset must define either 'tasks' or 'data_paths'")

    state_stats = None
    if getattr(ds, 'compute_state_stats', False):
        paths = (
            [dp for t in task_configs for dp in t['data_paths']]
            if task_configs is not None else data_paths
        )
        state_stats = compute_dataset_state_stats(paths)

    value_design_cfg = None
    if hasattr(ds, 'value_design') and ds.value_design is not None:
        value_design_cfg = OmegaConf.to_container(ds.value_design, resolve=True)

    return VivaDataset(
        data_paths=data_paths,
        video_height=cfg.common.video_height,
        video_width=cfg.common.video_width,
        state_stats=state_stats,
        max_samples=getattr(ds, 'max_samples', None),
        future_offset=getattr(ds, 'future_offset', 75),
        task_configs=task_configs,
        value_design=value_design_cfg,
        milestones_jsonl=getattr(ds, 'milestones_jsonl', None),
        num_neg_states=int(getattr(ds, 'num_neg_states', 4)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None,
                    help="Path to a checkpoint to resume from.")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ----- Data -----
    train_dataset = build_dataset(cfg)
    logger.info(f"Train dataset: {len(train_dataset)} samples")

    loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.system.num_workers,
        collate_fn=viva_collate_fn,
        pin_memory=cfg.system.pin_memory,
        drop_last=True,
    )

    # ----- Model -----
    model = SimilarityModule(
        embed_dim=int(cfg.training.embed_dim),
        state_dim=int(getattr(cfg.training, 'state_dim', 14)),
        base_ch=int(getattr(cfg.training, 'base_ch', 32)),
        neg_margin=float(cfg.training.neg_margin),
        image_encoder_kind=str(getattr(cfg.training, 'image_encoder_kind', 'cnn')),
        resnet_name=str(getattr(cfg.training, 'resnet_name', 'resnet18')),
        resnet_pretrained=bool(getattr(cfg.training, 'resnet_pretrained', True)),
        weight_pos=float(getattr(cfg.training, 'weight_pos', 1.0)),
        weight_adj=float(getattr(cfg.training, 'weight_adj', 1.0)),
        weight_neg=float(getattr(cfg.training, 'weight_neg', 1.0)),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"SimilarityModule: {n_params/1e6:.2f}M params, "
                f"embed_dim={cfg.training.embed_dim}, "
                f"neg_margin={cfg.training.neg_margin}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
    )

    # ----- Optional resume -----
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_step = int(ckpt.get('step', 0))
        logger.info(f"Resumed from {args.resume} at step {start_step}")

    # ----- TB -----
    tb_writer = None
    if cfg.system.tensorboard_log_dir:
        from torch.utils.tensorboard import SummaryWriter
        os.makedirs(cfg.system.tensorboard_log_dir, exist_ok=True)
        tb_writer = SummaryWriter(log_dir=cfg.system.tensorboard_log_dir)

    os.makedirs(cfg.system.checkpoint_dir, exist_ok=True)

    # ----- Train -----
    step = start_step
    max_steps = int(cfg.training.max_steps) if cfg.training.max_steps else None
    max_epochs = int(cfg.training.max_epochs) if cfg.training.max_epochs else 1
    log_interval = int(cfg.system.log_interval)
    save_interval = int(cfg.system.save_interval)

    model.train()
    start = time.time()
    for epoch in range(max_epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch}", dynamic_ncols=True)
        for batch in pbar:
            if batch is None:
                continue

            ms_img = batch['milestone_image'].to(device, dtype=torch.float32)
            ms_st = batch['milestone_state'].to(device, dtype=torch.float32)
            # target_state is the CURRENT frame's state. Adjacency = 1 at the
            # milestone_frame, decreasing with temporal distance within the stage.
            ts = batch['state'].to(device, dtype=torch.float32)
            ns = batch['neg_states'].to(device, dtype=torch.float32)
            adj = batch['adjacency'].to(device, dtype=torch.float32)
            ic = batch['is_critical'].to(device)
            mask = batch['has_milestone'].to(device)             # drop is_critical from the mask

            if int(mask.sum().item()) < 1:
                continue

            out = model.compute_loss(ms_img, ms_st, ts, ns, adj, ic, mask)

            optimizer.zero_grad()
            out['loss'].backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(getattr(cfg.training, 'grad_clip_norm', 1.0)),
            )
            optimizer.step()

            step += 1
            pbar.set_postfix({
                'loss': f"{out['loss'].item():.4f}",
                'pos': f"{out['pos_loss'].item():.4f}",
                'adj': f"{out['adj_loss'].item():.4f}",
                'neg': f"{out['neg_loss'].item():.4f}",
                'M': out['M'],
            })

            if tb_writer and step % log_interval == 0:
                for k, v in out.items():
                    if torch.is_tensor(v):
                        tb_writer.add_scalar(f"train/{k}", v.item(), step)
                tb_writer.add_scalar("train/epoch", epoch, step)

            if step % save_interval == 0:
                ckpt_path = os.path.join(
                    cfg.system.checkpoint_dir, f"sim_step_{step}.pt")
                torch.save({'model': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'step': step}, ckpt_path)
                logger.info(f"Saved {ckpt_path}")

            if max_steps is not None and step >= max_steps:
                break
        if max_steps is not None and step >= max_steps:
            break

    final = os.path.join(cfg.system.checkpoint_dir, "sim_final.pt")
    torch.save({'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'step': step}, final)
    logger.info(f"Done. step={step}, elapsed={time.time()-start:.1f}s, ckpt={final}")


if __name__ == "__main__":
    main()
