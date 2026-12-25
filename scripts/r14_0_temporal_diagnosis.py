"""R14-0: EEG temporal information retention / decay diagnosis (no SDXL, no retrain).

Experiments
  E1  After spatial filter: 250-step response + temporal similarity
  E2  6-window similarity (post spatial / post local-conv)
  E3  Window keep / leave-one-out contribution vs image embeds (VAL only)
  E4  Stage A→B→C temporal distinctiveness (C optional if R10/R12 local ckpt)

Does NOT modify R12/R13/SDXL code paths. Writes only under --out_dir.

Usage:
  python scripts/r14_0_temporal_diagnosis.py \\
    --ckpt_root logs/main_eeg.py/rgb_disk_lf10_hf6_dyn_ctx_ld1p0_eeg_win6_uneq_conv_k10_s21/<ts> \\
    --subject 1 --out_dir logs/r14_0/run_sub1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

import models  # noqa: E402
from models.Encoder import EEG_TEMPORAL_WINDOWS  # noqa: E402
from recon_cache_features import ALL_CHS, SELECT_CHS, latest_run_dir, load_eeg_split  # noqa: E402
from recon_common import normalize_image_id  # noqa: E402


WINDOWS_MS = EEG_TEMPORAL_WINDOWS["win6_unequal_overlap"]


def ms_to_idx(ms, temporal_len=250, duration_ms=1000):
    return int(round(float(ms) * temporal_len / duration_ms))


def window_slices(temporal_len=250):
    out = []
    for s_ms, e_ms in WINDOWS_MS:
        s = ms_to_idx(s_ms, temporal_len)
        e = ms_to_idx(e_ms, temporal_len)
        out.append((max(0, s), min(temporal_len, e)))
    return out


def build_eeg_model(device, fusion_mode="dyn_ctx", lambda_dyn=1.0):
    return models.Brain_Visual_Encoder_EEG(
        len(SELECT_CHS),
        1024,
        250,
        fusion_mode=fusion_mode,
        lambda_dyn=lambda_dyn,
        eeg_temporal="win6_uneq_conv",
        eeg_pool_len=10,
    ).to(device)


def load_subject_ckpt(model, ckpt_root, subject, device):
    run_dir = latest_run_dir(ckpt_root)
    ckpt = os.path.join(
        run_dir, "Brain_Visual_Encoder_EEG_subject{}_select.pth".format(subject)
    )
    if not os.path.isfile(ckpt):
        import glob

        hits = glob.glob(os.path.join(run_dir, "*subject{}_select.pth".format(subject)))
        if not hits:
            raise FileNotFoundError(ckpt)
        ckpt = hits[0]
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state, strict=False)
    model.eval()
    return ckpt, run_dir


@torch.no_grad()
def spatial_features(model, x):
    """x: (B,C,T) → Fs (B,25,T) after spatial_conv+BN."""
    h = model.spatial_conv(x[:, None])
    h = model.bn(h).squeeze(2)
    return h


@torch.no_grad()
def window_features_ab(model, x, slices):
    """Return:
      A_win: (B,6,D) pooled spatial features per window (no local conv)
      B_win: (B,6,D) after win_temp_conv + pool, flattened 25*k
      F_e:   (B,6,25,k) raw spatiotemporal for adapter
    """
    h = spatial_features(model, x)  # B,25,T
    k = model.eeg_pool_len
    a_list, b_list, f_list = [], [], []
    for i, (s, e) in enumerate(slices):
        seg = h[:, :, s:e]
        a_pool = F.adaptive_avg_pool1d(seg, k)  # B,25,k
        a_list.append(a_pool.flatten(1))
        if model.win_temp_conv is not None:
            y = model.win_temp_conv(seg)
            b_pool = F.adaptive_avg_pool1d(y, k)
        else:
            b_pool = a_pool
        b_list.append(b_pool.flatten(1))
        f_list.append(b_pool)
    a_win = torch.stack(a_list, dim=1)  # B,6,D
    b_win = torch.stack(b_list, dim=1)
    f_e = torch.stack(f_list, dim=1)  # B,6,25,k
    return a_win, b_win, f_e, h


def pairwise_cos_matrix(tokens):
    """tokens: (B,N,D) → mean NxN cosine over batch."""
    t = F.normalize(tokens.float(), dim=-1)
    # B,N,N
    sim = torch.einsum("bnd,bmd->bnm", t, t)
    return sim.mean(0).cpu().numpy()


def mean_offdiag(mat):
    n = mat.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return float(mat[mask].mean()) if n > 1 else 0.0


def save_heatmap(mat, path, title, labels=None):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(mat, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title)
    if labels is not None:
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_csv_matrix(mat, path, labels):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + list(labels))
        for i, lab in enumerate(labels):
            w.writerow([lab] + ["{:.6f}".format(float(x)) for x in mat[i]])


# ---------- E1 ----------
@torch.no_grad()
def exp1_temporal_response(h_spatial, out_dir, max_plot_batch=256):
    """h_spatial: (N,25,250)"""
    h = h_spatial[:max_plot_batch].float()
    # amplitude over time (mean |feat| over spatial & batch)
    amp = h.abs().mean(dim=(0, 1)).cpu().numpy()  # 250
    # adjacent cos
    t = F.normalize(h.permute(0, 2, 1), dim=-1)  # N,250,25
    adj = (t[:, 1:] * t[:, :-1]).sum(-1).mean(0).cpu().numpy()  # 249
    # subsampled similarity heatmap (every 5 steps → 50x50)
    step = 5
    ts = t[:, ::step]  # N,50,25
    sim = torch.einsum("bnd,bmd->bnm", ts, ts).mean(0).cpu().numpy()

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(amp, lw=1.2)
    ax.set_xlabel("time index (0–249 ≈ 0–1000 ms)")
    ax.set_ylabel("mean |Fs|")
    ax.set_title("E1: temporal response after spatial filter")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "temporal_response.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(np.arange(1, len(adj) + 1), adj, lw=1.0)
    ax.set_ylim(0.5, 1.01)
    ax.set_xlabel("time index t (vs t-1)")
    ax.set_ylabel("mean cos(Fs_t, Fs_{t-1})")
    ax.set_title("E1: adjacent-time cosine")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "temporal_adjacent_cos.png"), dpi=140)
    plt.close(fig)

    save_heatmap(
        sim,
        os.path.join(out_dir, "temporal_similarity.png"),
        "E1: time-point cos (subsample step={})".format(step),
    )
    np.save(os.path.join(out_dir, "e1_amp.npy"), amp)
    np.save(os.path.join(out_dir, "e1_adj_cos.npy"), adj)
    np.save(os.path.join(out_dir, "e1_time_sim.npy"), sim)

    # per-filter energy over time
    per_f = h.abs().mean(0).cpu().numpy()  # 25,250
    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(per_f, aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, fraction=0.02)
    ax.set_xlabel("time")
    ax.set_ylabel("spatial filter")
    ax.set_title("E1: |Fs| per spatial filter × time")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "temporal_filter_response.png"), dpi=140)
    plt.close(fig)

    return {
        "e1_amp_std": float(amp.std()),
        "e1_amp_range": float(amp.max() - amp.min()),
        "e1_adj_cos_mean": float(adj.mean()),
        "e1_adj_cos_min": float(adj.min()),
        "e1_time_sim_offdiag": mean_offdiag(sim),
    }


# ---------- E2 ----------
def exp2_window_similarity(a_win, b_win, out_dir):
    labels = ["W{}".format(i + 1) for i in range(a_win.shape[1])]
    sim_a = pairwise_cos_matrix(a_win)
    sim_b = pairwise_cos_matrix(b_win)
    save_heatmap(sim_a, os.path.join(out_dir, "window_similarity_A.png"), "E2: window cos (stage A pool)", labels)
    save_heatmap(sim_b, os.path.join(out_dir, "window_similarity.png"), "E2: window cos (stage B local-conv)", labels)
    save_csv_matrix(sim_a, os.path.join(out_dir, "window_similarity_A.csv"), labels)
    save_csv_matrix(sim_b, os.path.join(out_dir, "window_similarity.csv"), labels)
    return {
        "e2_A_offdiag_cos": mean_offdiag(sim_a),
        "e2_B_offdiag_cos": mean_offdiag(sim_b),
        "e2_A_diag": float(np.diag(sim_a).mean()),
        "e2_B_diag": float(np.diag(sim_b).mean()),
    }


# ---------- E3 ----------
@torch.no_grad()
def embed_with_window_mask(model, x, mode, win_idx=None):
    """mode: all | keep | drop"""
    feat = model.encode_spatiotemporal(x)  # B,6,25,k
    if mode == "all":
        masked = feat
    elif mode == "keep":
        masked = torch.zeros_like(feat)
        masked[:, win_idx] = feat[:, win_idx]
    elif mode == "drop":
        masked = feat.clone()
        masked[:, win_idx] = 0
    else:
        raise ValueError(mode)
    z = model.eeg_adapter(masked.reshape(masked.shape[0], -1))
    return F.normalize(z, dim=-1)


@torch.no_grad()
def retrieval_metrics(z_e, z_img):
    z_e = F.normalize(z_e.float(), dim=-1)
    z_img = F.normalize(z_img.float(), dim=-1)
    sim = z_e @ z_img.T
    B = z_e.shape[0]
    label = torch.arange(B, device=sim.device)
    top1 = (sim.argmax(dim=-1) == label).float().mean().item()
    top5 = (sim.topk(min(5, B), dim=-1).indices == label[:, None]).any(1).float().mean().item()
    neg = (torch.arange(B, device=sim.device) + 1) % B
    two_way = (sim.diag() > sim[torch.arange(B, device=sim.device), neg]).float().mean().item()
    cos = F.cosine_similarity(z_e, z_img, dim=-1).mean().item()
    return {"cos": cos, "top1": top1, "top5": top5, "two_way": two_way}


def load_image_targets(keys, image_space, data_path, clip_pt, multifreq_tag, device):
    keys = [normalize_image_id(k) for k in keys]
    if image_space == "clip":
        blob = torch.load(clip_pt, weights_only=False, map_location="cpu")
        blob = {normalize_image_id(k): v for k, v in blob.items() if torch.is_tensor(v)}
        vecs = []
        for k in keys:
            if k not in blob:
                raise KeyError("CLIP missing {}".format(k))
            vecs.append(blob[k].float())
        return F.normalize(torch.stack(vecs, 0).to(device), dim=-1)

    # multifreq: mean of all view features as cheap proxy (no D2 fusion needed for ranking proxy)
    # Better: load MultiFreq and average views — comparable across windows
    train_pt = os.path.join(data_path, "Image_feature", "{}_train.pt".format(multifreq_tag))
    test_pt = os.path.join(data_path, "Image_feature", "{}_test.pt".format(multifreq_tag))
    feats = {}
    for pt in (train_pt, test_pt):
        if not os.path.isfile(pt):
            continue
        blob = torch.load(pt, weights_only=False, map_location="cpu")
        # blob[level][key] or nested
        if isinstance(blob, dict):
            levels = [k for k in blob.keys() if not str(k).startswith("_")]
            # detect structure: level -> {path: tensor}
            sample_lv = levels[0]
            if isinstance(blob[sample_lv], dict):
                for k in keys:
                    if k in feats:
                        continue
                    acc = []
                    for lv in levels:
                        d = blob[lv]
                        kk = k if k in d else k.replace("/", "\\")
                        if kk in d:
                            acc.append(d[kk].float().flatten())
                    if acc:
                        feats[k] = torch.stack(acc, 0).mean(0)
    vecs = []
    for k in keys:
        if k not in feats:
            raise KeyError("MultiFreq missing {} (tag={})".format(k, multifreq_tag))
        vecs.append(feats[k])
    z = torch.stack(vecs, 0).to(device)
    return F.normalize(z, dim=-1)


@torch.no_grad()
def exp3_window_ablation(model, eeg, keys, image_space, data_path, clip_pt, multifreq_tag, device, out_dir, batch=64):
    z_img = load_image_targets(keys, image_space, data_path, clip_pt, multifreq_tag, device)
    rows = []

    def run_mode(name, mode, win_idx=None):
        zs = []
        for i in tqdm.tqdm(range(0, len(eeg), batch), desc="E3 {}".format(name)):
            xb = eeg[i : i + batch].to(device)
            zs.append(embed_with_window_mask(model, xb, mode, win_idx))
        z = torch.cat(zs, 0)
        m = retrieval_metrics(z, z_img)
        row = {"setting": name, **m}
        rows.append(row)
        return row

    run_mode("all_windows", "all")
    for w in range(6):
        run_mode("keep_W{}".format(w + 1), "keep", w)
    for w in range(6):
        run_mode("drop_W{}".format(w + 1), "drop", w)

    csv_path = os.path.join(out_dir, "window_ablation.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "cos", "top1", "top5", "two_way"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # bar plot keep-*
    keep = [r for r in rows if r["setting"].startswith("keep_")]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar([r["setting"] for r in keep], [r["cos"] for r in keep], color="#3b6ea5")
    base = next(r for r in rows if r["setting"] == "all_windows")
    ax.axhline(base["cos"], color="crimson", ls="--", label="all={:.3f}".format(base["cos"]))
    ax.set_ylabel("cos(EEG, image)")
    ax.set_title("E3: single-window keep (image_space={})".format(image_space))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "window_ablation_keep.png"), dpi=140)
    plt.close(fig)
    return rows


# ---------- E4 ----------
@torch.no_grad()
def exp4_stage_decay(a_win, b_win, c_win, out_dir):
    """c_win optional (B,6,512)."""
    labels = ["W{}".format(i + 1) for i in range(6)]
    sims = {}
    stats = {}
    for name, tok in (("A", a_win), ("B", b_win), ("C", c_win)):
        if tok is None:
            continue
        mat = pairwise_cos_matrix(tok)
        sims[name] = mat
        # variance of window means
        v = tok.float().var(dim=1).mean().item()  # mean over batch of per-dim var across windows... use token var
        # clearer: pairwise distance mean
        t = F.normalize(tok.float(), dim=-1)
        # B,6,6
        dist = (2 - 2 * torch.einsum("bnd,bmd->bnm", t, t)).clamp_min(0).sqrt()
        off = []
        for i in range(6):
            for j in range(i + 1, 6):
                off.append(dist[:, i, j].mean().item())
        stats[name] = {
            "offdiag_cos": mean_offdiag(mat),
            "mean_pairwise_dist": float(np.mean(off)),
            "token_std": float(tok.float().std()),
        }
        save_heatmap(
            mat,
            os.path.join(out_dir, "stage_similarity_{}.png".format(name)),
            "E4 stage {} window cos".format(name),
            labels,
        )

    # combined bar
    fig, ax = plt.subplots(figsize=(6, 3.5))
    names = list(stats.keys())
    ax.bar(names, [stats[n]["offdiag_cos"] for n in names], color="#5a7d4e")
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean off-diag window cos")
    ax.set_title("E4: temporal distinctiveness (lower cos ⇒ more distinct)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "stage_similarity.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(out_dir, "stage_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


@torch.no_grad()
def maybe_stage_c(f_e, r10_ckpt, device):
    if not r10_ckpt or not os.path.isfile(r10_ckpt):
        return None
    from models.recon_temporal import GlobalLocalTemporalTransformer

    bb = GlobalLocalTemporalTransformer(fuse_mode="global", l2_out=False).to(device)
    blob = torch.load(r10_ckpt, map_location="cpu", weights_only=False)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    # strip prefixes
    local_sd = {}
    for k, v in sd.items():
        if k.startswith("local_backbone."):
            local_sd[k[len("local_backbone.") :]] = v
        elif k.startswith("encoder.") or k.startswith("transformer.") or k.startswith("fuse."):
            local_sd[k] = v
    if not local_sd:
        # try full load strict=False
        bb.load_state_dict(sd, strict=False)
    else:
        bb.load_state_dict(local_sd, strict=False)
    bb.eval()
    _cls, f_prime = bb.encode(f_e.to(device))
    return f_prime.cpu()


def main():
    p = argparse.ArgumentParser(description="R14-0 temporal diagnosis")
    p.add_argument("--ckpt_root", required=True, help="Stage1 EEG ckpt folder (select.pth)")
    p.add_argument("--subject", type=int, default=1)
    p.add_argument(
        "--out_dir",
        default=None,
        help="default logs/r14_0/<stamp>_subXX",
    )
    p.add_argument("--max_samples", type=int, default=1024, help="train subset for E1/E2/E4")
    p.add_argument("--val_samples", type=int, default=0, help="0=full train 5% holdout as val")
    p.add_argument("--seed", type=int, default=21)
    p.add_argument(
        "--image_space",
        choices=["multifreq", "clip"],
        default="multifreq",
        help="E3 target space (primary=multifreq RN50 views)",
    )
    p.add_argument(
        "--multifreq_tag",
        default="MultiFreq_rgb_disk_lf10_hf6_RN50",
        help="Image_feature tag under data/things-eeg",
    )
    p.add_argument(
        "--clip_pt",
        default=os.path.join(ROOT, "logs", "recon_cache", "features", "image_clip_vit_h.pt"),
    )
    p.add_argument(
        "--r10_ckpt",
        default="",
        help="optional GlobalLocalTemporalTransformer ckpt for stage C",
    )
    p.add_argument("--fusion_mode", default="dyn_ctx")
    p.add_argument("--lambda_dyn", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    stamp = __import__("time").strftime("%Y-%m-%d-%H-%M")
    out_dir = args.out_dir or os.path.join(
        ROOT, "logs", "r14_0", "{}_sub{:02d}".format(stamp, args.subject)
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    data_path = os.path.join(os.path.dirname(ROOT), "data", "things-eeg")
    eeg, keys = load_eeg_split(data_path, args.subject, "train")
    # 95/5 split for val (do NOT use test set)
    n = len(eeg)
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * 0.05)) if args.val_samples <= 0 else min(args.val_samples, n // 5)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    # subsample train for heavy stats
    if len(train_idx) > args.max_samples:
        train_idx = train_idx[: args.max_samples]

    eeg_tr = eeg[train_idx]
    keys_tr = [keys[i] for i in train_idx]
    eeg_va = eeg[val_idx]
    keys_va = [keys[i] for i in val_idx]
    print("subject={} train_diag={} val={} device={}".format(
        args.subject, len(eeg_tr), len(eeg_va), device
    ))

    model = build_eeg_model(device, args.fusion_mode, args.lambda_dyn)
    ckpt, run_dir = load_subject_ckpt(model, args.ckpt_root, args.subject, device)
    print("loaded", ckpt)
    slices = window_slices(250)

    # collect spatial + window features on train_diag
    h_list, a_list, b_list, f_list = [], [], [], []
    for i in tqdm.tqdm(range(0, len(eeg_tr), args.batch_size), desc="encode train"):
        xb = eeg_tr[i : i + args.batch_size].to(device)
        a_win, b_win, f_e, h = window_features_ab(model, xb, slices)
        h_list.append(h.cpu())
        a_list.append(a_win.cpu())
        b_list.append(b_win.cpu())
        f_list.append(f_e.cpu())
    h_all = torch.cat(h_list, 0)
    a_all = torch.cat(a_list, 0)
    b_all = torch.cat(b_list, 0)
    f_all = torch.cat(f_list, 0)

    summary = {
        "subject": args.subject,
        "ckpt": ckpt,
        "run_dir": run_dir,
        "n_train_diag": len(eeg_tr),
        "n_val": len(eeg_va),
        "image_space": args.image_space,
        "windows_ms": [list(w) for w in WINDOWS_MS],
    }

    print("=== E1 temporal response ===")
    summary.update(exp1_temporal_response(h_all, out_dir))

    print("=== E2 window similarity ===")
    summary.update(exp2_window_similarity(a_all, b_all, out_dir))

    print("=== E3 window ablation (VAL) ===")
    try:
        rows = exp3_window_ablation(
            model,
            eeg_va,
            keys_va,
            args.image_space,
            data_path,
            args.clip_pt,
            args.multifreq_tag,
            device,
            out_dir,
            batch=args.batch_size,
        )
        summary["e3_all_cos"] = rows[0]["cos"]
        summary["e3_all_top1"] = rows[0]["top1"]
        keep_cos = [r["cos"] for r in rows if r["setting"].startswith("keep_")]
        summary["e3_keep_cos_max"] = float(max(keep_cos))
        summary["e3_keep_cos_min"] = float(min(keep_cos))
        summary["e3_keep_cos_range"] = float(max(keep_cos) - min(keep_cos))
    except Exception as e:
        print("E3 FAILED:", e)
        summary["e3_error"] = str(e)

    print("=== E4 stage A/B/C ===")
    c_all = maybe_stage_c(f_all, args.r10_ckpt, device)
    if c_all is None:
        print("stage C skipped (no --r10_ckpt)")
    stage_stats = exp4_stage_decay(a_all, b_all, c_all, out_dir)
    for k, v in stage_stats.items():
        for kk, vv in v.items():
            summary["e4_{}_{}".format(k, kk)] = vv

    # diagnosis_summary.csv
    csv_path = os.path.join(out_dir, "diagnosis_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in summary.items():
            if isinstance(v, (list, dict)):
                v = json.dumps(v)
            w.writerow([k, v])
    with open(os.path.join(out_dir, "diagnosis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("DONE ->", out_dir)
    print("Key:", {k: summary[k] for k in summary if k.startswith("e1_") or k.startswith("e2_") or k.startswith("e4_") or k.startswith("e3_")})


if __name__ == "__main__":
    main()
