"""V1ms (K=10) vs MS5A (K=10) — matched-inference-compute re-render.

Both predictions taken at num_inference_steps=10 to match the original
MS5A vs MSv4 compare video pipeline.
"""
import sys, os, argparse
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
try:
    import imageio_ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass
import matplotlib.pyplot as plt
import matplotlib.animation as animation

MM = "/vePFS-East/comp_robot/zundong/MM/ViVa"
COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--out_fps", type=int, default=15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    EP = args.episode

    # V1ms K=10 — newly computed
    V1 = np.load(f"{MM}/data/exps/eval_three_versions/v1ms_step2500_K10_ep{EP}.npz")
    frame_idxs_v1 = V1["frame_idxs"].astype(int)
    pred_V1 = V1["preds"].astype(float)
    ep_len = int(V1["ep_len"])

    # MS5A K=10 (cached)
    MS5A_npz = f"{MM}/data/exps/viva-AlohaCofMS5A-N3T9C4-0519.0326/compare_video_5A_vs_v4_ep{EP}.npz"
    M = np.load(MS5A_npz, allow_pickle=True)
    frame_idxs_5A = M["frame_idxs"].astype(int)
    pred_5A = M["preds_ours"].astype(float)
    gt_staged_full = M["gt_staged"].astype(float)
    print(f"ep {EP}: V1ms K=10 frames={len(frame_idxs_v1)}  MS5A K=10 frames={len(frame_idxs_5A)}")

    # V1ms GT (multi_critical)
    from omegaconf import OmegaConf
    from viva_dataset import VivaDataset
    cfg = OmegaConf.load(f"{MM}/config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml")
    vd = cfg.dataset.value_design
    ds = VivaDataset(data_paths=[COFFEE], video_height=cfg.common.video_height,
                     video_width=cfg.common.video_width,
                     future_offset=int(cfg.dataset.future_offset),
                     value_design=dict(num_stages=int(vd.num_stages),
                                       ordinary_steps=int(vd.ordinary_steps),
                                       critical_steps=int(vd.critical_steps),
                                       v_stage=float(vd.v_stage),
                                       future_state_rule=str(vd.future_state_rule),
                                       multi_critical=bool(vd.get('multi_critical', False))),
                     milestones_jsonl=cfg.dataset.milestones_jsonl)
    gt_v1_full = np.array([ds._compute_value(t, ep_len, EP)[0] for t in range(ep_len)])
    cws_v1 = ds._episode_critical_windows.get(EP, [])

    # Interpolate to dense
    dense_V1 = np.interp(np.arange(ep_len), frame_idxs_v1, pred_V1)
    dense_5A = np.interp(np.arange(ep_len), frame_idxs_5A, pred_5A)

    # Source video
    video_path = f"{COFFEE}/videos/chunk-000/observation.images.cam_high/episode_{EP:06d}.mp4"
    import torchvision
    frames_t, _, info = torchvision.io.read_video(video_path, pts_unit="sec")
    frames_np = frames_t.numpy()
    src_fps = float(info.get("video_fps", 50.0))
    n_total_src = len(frames_np)
    out_fps = args.out_fps
    src_idxs_used = np.linspace(0, n_total_src - 1,
                                 num=int(round(n_total_src / src_fps * out_fps))).astype(int)
    print(f"output: {len(src_idxs_used)} frames @ {out_fps} fps")

    # Layout
    fig = plt.figure(figsize=(14, 5), dpi=110)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.45, wspace=0.15)
    ax_video = fig.add_subplot(gs[:, 0]); ax_video.axis("off")
    ax_v1 = fig.add_subplot(gs[0, 1])
    ax_5a = fig.add_subplot(gs[1, 1])

    img_handle = ax_video.imshow(frames_np[0])
    ax_video.set_title(f"aloha-coffee ep {EP}  (frame 0/{ep_len-1})  [K=10 for both models]", fontsize=10)
    title_h = ax_video.title

    ax_v1.plot(np.arange(ep_len), gt_v1_full, "--", color="gray", lw=1.0, alpha=0.6, label="V1ms GT (multi-critical)")
    ax_v1.plot(np.arange(ep_len), dense_V1, "-", color="tab:blue", lw=1.5, label=f"V1ms pred K=10 (μ={dense_V1.mean():.2f})")
    for (s, e) in cws_v1: ax_v1.axvspan(s, e, color="orange", alpha=0.12)
    ax_v1.set_xlim(0, ep_len - 1); ax_v1.set_ylim(-0.05, 1.25); ax_v1.grid(alpha=0.3)
    ax_v1.set_title("V1ms (ours, step 2500, K=10)  ·  milestone_fixed + multi_critical", fontsize=9)
    ax_v1.legend(loc="upper left", fontsize=7)
    ln_v1 = ax_v1.axvline(0, color="red", lw=1.2)
    dot_v1 = ax_v1.plot([0], [dense_V1[0]], "o", color="red", ms=7, mec="white", mew=1.0)[0]

    ax_5a.plot(np.arange(ep_len), gt_staged_full, "--", color="gray", lw=1.0, alpha=0.6, label="MS5A GT (legacy staged)")
    ax_5a.plot(np.arange(ep_len), dense_5A, "-", color="tab:orange", lw=1.5, label=f"MS5A pred K=10 (μ={dense_5A.mean():.2f})")
    ax_5a.set_xlim(0, ep_len - 1); ax_5a.set_ylim(-0.05, 1.25); ax_5a.grid(alpha=0.3)
    ax_5a.set_title("MS5A (May 19, step 8000, K=10)  ·  milestone_fixed (no multi_critical)", fontsize=9)
    ax_5a.set_xlabel("frame index t")
    ax_5a.legend(loc="upper left", fontsize=7)
    ln_5a = ax_5a.axvline(0, color="red", lw=1.2)
    dot_5a = ax_5a.plot([0], [dense_5A[0]], "o", color="red", ms=7, mec="white", mew=1.0)[0]

    def update(i):
        src_t = src_idxs_used[i]
        ep_frame = int(round(src_t * (ep_len - 1) / max(n_total_src - 1, 1)))
        ep_frame = max(0, min(ep_len - 1, ep_frame))
        img_handle.set_data(frames_np[src_t])
        title_h.set_text(f"aloha-coffee ep {EP}  (frame {ep_frame}/{ep_len-1})  [K=10 for both models]")
        ln_v1.set_xdata([ep_frame, ep_frame]); dot_v1.set_data([ep_frame], [dense_V1[ep_frame]])
        ln_5a.set_xdata([ep_frame, ep_frame]); dot_5a.set_data([ep_frame], [dense_5A[ep_frame]])
        return [img_handle, title_h, ln_v1, dot_v1, ln_5a, dot_5a]

    anim = animation.FuncAnimation(fig, update, frames=len(src_idxs_used),
                                   interval=1000 / out_fps, blit=False)
    out_path = args.out or f"{MM}/data/exps/eval_three_versions/value_video_v1ms_vs_ms5a_K10_ep{EP}.mp4"
    print(f"encoding → {out_path}")
    writer = animation.FFMpegWriter(fps=out_fps, codec="libx264", bitrate=2400,
                                    extra_args=["-pix_fmt", "yuv420p"])
    anim.save(out_path, writer=writer)
    print(f"saved → {out_path}")


if __name__ == "__main__":
    main()
