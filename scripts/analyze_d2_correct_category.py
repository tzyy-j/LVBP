#!/usr/bin/env python3
"""Follow-up analyses for D2 exp9 (post-hoc test only; do not tune on this).

Exp2 (priority): correct vs incorrect retrieval — LF/HF/ratio distributions
Exp1: concept / coarse-category vs LF/HF weights

Usage (server):
  python scripts/analyze_d2_correct_category.py \\
    --run_dir logs/main_eeg.py/rgb_disk_lf6_hf6_dyn_ctx/2026-12-12-12-42 \\
    --data_path /workspace/jwy/data/things-eeg \\
    --out_dir weights_d2_analysis/correct_category
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Coarse keyword buckets for THINGS concepts (heuristic; report as such).
COARSE = {
    "animal": [
        "antelope", "bat", "bear", "beaver", "bee", "beetle", "bird", "buffalo",
        "butterfly", "camel", "cat", "cheetah", "chicken", "chimpanzee", "chipmunk",
        "cow", "crab", "crocodile", "deer", "dog", "dolphin", "duck", "eagle",
        "elephant", "fish", "flamingo", "fly", "fox", "frog", "giraffe", "goat",
        "goose", "gorilla", "hamster", "hedgehog", "hippopotamus", "horse",
        "hummingbird", "kangaroo", "koala", "ladybug", "leopard", "lion", "lizard",
        "lobster", "monkey", "moose", "mosquito", "mouse", "octopus", "ostrich",
        "otter", "owl", "panda", "parrot", "peacock", "pelican", "penguin", "pig",
        "pigeon", "porcupine", "rabbit", "raccoon", "rat", "rhinoceros", "salamander",
        "seahorse", "seal", "shark", "sheep", "skunk", "snail", "snake", "spider",
        "squirrel", "starfish", "swan", "tiger", "toad", "turtle", "whale", "wolf",
        "worm", "zebra", "alligator", "ant", "ape",
    ],
    "vehicle": [
        "aircraft", "airplane", "ambulance", "bicycle", "bike", "boat", "bus",
        "car", "carriage", "helicopter", "jeep", "motorcycle", "scooter", "ship",
        "subway", "taxi", "train", "tram", "truck", "van", "wagon", "yacht",
        "carrier", "canoe", "kayak", "sled", "snowmobile", "tractor", "trailer",
    ],
    "fruit_food": [
        "apple", "banana", "berry", "bread", "broccoli", "cabbage", "cake",
        "carrot", "cheese", "cherry", "corn", "cucumber", "donut", "egg",
        "garlic", "grape", "hamburger", "lemon", "lettuce", "lime", "mango",
        "melon", "mushroom", "onion", "orange", "peach", "pear", "pepper",
        "pineapple", "pizza", "potato", "pumpkin", "radish", "rice", "salad",
        "sandwich", "strawberry", "tomato", "watermelon", "zucchini", "fruit",
    ],
}


def concept_from_key(key: str) -> str:
    # test_images/00001_aircraft_carrier/aircraft_carrier_06s.jpg
    parts = key.replace("\\", "/").split("/")
    folder = parts[-2] if len(parts) >= 2 else parts[-1]
    m = re.match(r"^\d+_(.+)$", folder)
    return m.group(1) if m else folder


def coarse_of(concept: str) -> str:
    c = concept.lower().replace("-", "_")
    tokens = set(c.split("_"))
    for cat, words in COARSE.items():
        for w in words:
            if w in c or w in tokens:
                return cat
    return "everyday_other"


def load_fusion_by_subject(run_dir: Path):
    out = {}
    for p in sorted(run_dir.glob("*_fusion_weights.pt")):
        sub = int(p.name.split("subject")[1].split("_")[0])
        out[sub] = torch.load(p, map_location="cpu", weights_only=False)
    return out


def unique_image_rates(fusions):
    by_key = defaultdict(list)
    view_keys = None
    for d in fusions.values():
        view_keys = list(d["blur_level"])
        for i, k in enumerate(d["keys"]):
            by_key[str(k).replace("\\", "/")].append(d["rates_mean_over_dim"][i])
    keys = sorted(by_key.keys())
    R = torch.stack([torch.stack(by_key[k], 0).mean(0) for k in keys], 0)
    return keys, R, view_keys


def load_test_batch(data_path: Path, sub: int, select_chs, blur_level, feature_tag):
    channels = [
        "Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3",
        "F1", "F2", "F4", "F6", "F8", "FT9", "FT7", "FC5", "FC3", "FC1",
        "FCz", "FC2", "FC4", "FC6", "FT8", "FT10", "T7", "C5", "C3", "C1",
        "Cz", "C2", "C4", "C6", "T8", "TP9", "TP7", "CP5", "CP3", "CP1",
        "CPz", "CP2", "CP4", "CP6", "TP8", "TP10", "P7", "P5", "P3", "P1",
        "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8",
        "O1", "Oz", "O2",
    ]
    selected_idx = [channels.index(ch) for ch in select_chs]
    feat_path = data_path / "Image_feature" / f"{feature_tag}_test.pt"
    eeg_path = data_path / "preprocess_data" / f"sub-{sub:02d}" / "test.pt"
    test_feat = torch.load(str(feat_path), map_location="cpu", weights_only=False)
    loaded = torch.load(str(eeg_path), map_location="cpu", weights_only=False)
    eeg_raw = loaded["eeg"]
    if not torch.is_tensor(eeg_raw):
        eeg_raw = torch.from_numpy(eeg_raw)
    eeg = eeg_raw[:, :, selected_idx].mean(axis=1)[:, :, 0:250].float()
    keys = [str(k).replace("\\", "/") for k in loaded["img"][:, 0]]
    imgs = []
    for k in keys:
        views = [test_feat[v][k].float() for v in blur_level]
        imgs.append(torch.stack(views, 0))
    return eeg, torch.stack(imgs, 0), keys


def exp1_category(keys, R, out_dir: Path):
    lf = R[:, :6].sum(1)
    hf = R[:, 6:12].sum(1)
    de = R[:, 12:].sum(1)
    ratio = lf / (lf + hf + 1e-12)

    by_coarse = defaultdict(list)
    rows = []
    for i, k in enumerate(keys):
        concept = concept_from_key(k)
        coarse = coarse_of(concept)
        row = {
            "key": k,
            "concept": concept,
            "coarse": coarse,
            "lf": float(lf[i]),
            "hf": float(hf[i]),
            "def": float(de[i]),
            "ratio": float(ratio[i]),
        }
        rows.append(row)
        by_coarse[coarse].append(row)

    summary = {}
    for cat, items in sorted(by_coarse.items(), key=lambda x: -len(x[1])):
        rs = np.array([x["ratio"] for x in items])
        summary[cat] = {
            "n_images": len(items),
            "ratio_mean": float(rs.mean()),
            "ratio_std": float(rs.std(ddof=0)),
            "lf_mean": float(np.mean([x["lf"] for x in items])),
            "hf_mean": float(np.mean([x["hf"] for x in items])),
            "def_mean": float(np.mean([x["def"] for x in items])),
        }

    # bar plot
    cats = list(summary.keys())
    fig, ax = plt.subplots(figsize=(7, 3.8))
    means = [summary[c]["ratio_mean"] for c in cats]
    stds = [summary[c]["ratio_std"] for c in cats]
    ns = [summary[c]["n_images"] for c in cats]
    ax.bar(range(len(cats)), means, yerr=stds, color="#4c78a8", edgecolor="white", capsize=3)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(cats, ns)], fontsize=8)
    ax.set_ylabel("LF/(LF+HF)")
    ax.set_title("Exp1: coarse category vs LF ratio (heuristic labels)")
    ax.set_ylim(0.55, 0.8)
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_category_ratio.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # scatter colored by coarse
    colors = {
        "animal": "#e45756",
        "vehicle": "#4c78a8",
        "fruit_food": "#54a24b",
        "everyday_other": "#b279a2",
    }
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for cat in cats:
        idx = [i for i, r in enumerate(rows) if r["coarse"] == cat]
        ax.scatter(
            [rows[i]["lf"] for i in idx],
            [rows[i]["hf"] for i in idx],
            s=22,
            alpha=0.7,
            c=colors.get(cat, "#333"),
            label=f"{cat} (n={len(idx)})",
            linewidths=0,
        )
    ax.set_xlabel("LF sum")
    ax.set_ylabel("HF sum")
    ax.set_title("Exp1: LF vs HF by coarse category")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_category_scatter.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {"coarse_summary": summary, "n_concepts": len(rows), "labeling": "keyword heuristic"}


def exp2_correct_incorrect(run_dir: Path, data_path: Path, keys, R, fusions, out_dir: Path):
    import models

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    blur_level = cfg["blur_level"]
    feature_tag = cfg["feature_tag"]
    select_chs = cfg["select_chs"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lf = R[:, :6].sum(1)
    hf = R[:, 6:12].sum(1)
    ratio = lf / (lf + hf + 1e-12)
    key_to_idx = {k: i for i, k in enumerate(keys)}

    correct_ratio, wrong_ratio = [], []
    correct_lf, wrong_lf = [], []
    correct_hf, wrong_hf = [], []
    # also subject-pooled hit rate by image for optional plot
    per_image_hits = defaultdict(list)

    for sub in sorted(fusions.keys()):
        eeg, img_list, batch_keys = load_test_batch(
            data_path, sub, select_chs, blur_level, feature_tag
        )
        model = models.Brain_Visual_Encoder_EEG(
            len(select_chs), 1024, 250, fusion_mode="dyn_ctx", lambda_dyn=1.0
        ).to(device)
        sd = torch.load(
            run_dir / f"Brain_Visual_Encoder_EEG_subject{sub}_select.pth",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(sd)
        model.eval()
        with torch.no_grad():
            tfea = model(eeg.to(device))
            tfea = tfea / tfea.norm(dim=-1, keepdim=True)
            embed = model.get_image_feature(img_list.to(device))
            embed = embed / embed.norm(dim=-1, keepdim=True)
            pred = (tfea @ embed.transpose(-1, -2)).argmax(-1).cpu()
            label = torch.arange(eeg.shape[0])
            hit = pred == label

        for i, k in enumerate(batch_keys):
            k2 = k.replace("\\", "/")
            j = key_to_idx[k2]
            per_image_hits[k2].append(int(hit[i]))
            if bool(hit[i]):
                correct_ratio.append(float(ratio[j]))
                correct_lf.append(float(lf[j]))
                correct_hf.append(float(hf[j]))
            else:
                wrong_ratio.append(float(ratio[j]))
                wrong_lf.append(float(lf[j]))
                wrong_hf.append(float(hf[j]))
        print(f"  exp2 subject {sub}: top1={float(hit.float().mean()):.3f}")

    def stats(xs):
        a = np.asarray(xs, dtype=np.float64)
        return {
            "n": int(a.size),
            "mean": float(a.mean()) if a.size else None,
            "std": float(a.std(ddof=0)) if a.size else None,
        }

    out = {
        "correct": {
            "ratio": stats(correct_ratio),
            "lf": stats(correct_lf),
            "hf": stats(correct_hf),
        },
        "incorrect": {
            "ratio": stats(wrong_ratio),
            "lf": stats(wrong_lf),
            "hf": stats(wrong_hf),
        },
        "delta_ratio_correct_minus_incorrect": float(
            np.mean(correct_ratio) - np.mean(wrong_ratio)
        ),
        "note": (
            "Post-hoc; pooled 10 subjects x 200 images. "
            "Weights are subject-averaged image rates; hit is per subject-trial."
        ),
    }

    # histograms
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, name, cvals, wvals in [
        (axes[0], "LF/(LF+HF)", correct_ratio, wrong_ratio),
        (axes[1], "LF sum", correct_lf, wrong_lf),
        (axes[2], "HF sum", correct_hf, wrong_hf),
    ]:
        ax.hist(cvals, bins=20, alpha=0.55, color="#54a24b", label="correct", density=True)
        ax.hist(wvals, bins=20, alpha=0.55, color="#e45756", label="incorrect", density=True)
        ax.set_title(name)
        ax.legend(fontsize=8)
    fig.suptitle("Exp2: weight distributions — correct vs incorrect Top-1", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "exp2_correct_vs_incorrect_hist.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # boxplot ratio
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.boxplot(
        [correct_ratio, wrong_ratio],
        labels=["correct", "incorrect"],
        showfliers=False,
    )
    ax.scatter(
        np.ones(len(correct_ratio)) + np.random.default_rng(0).normal(0, 0.04, len(correct_ratio)),
        correct_ratio,
        s=6,
        alpha=0.15,
        c="#54a24b",
    )
    ax.scatter(
        2 * np.ones(len(wrong_ratio)) + np.random.default_rng(1).normal(0, 0.04, len(wrong_ratio)),
        wrong_ratio,
        s=6,
        alpha=0.15,
        c="#e45756",
    )
    ax.set_ylabel("LF/(LF+HF)")
    ax.set_title(
        f"Exp2: ratio  correct={np.mean(correct_ratio):.3f}  "
        f"incorrect={np.mean(wrong_ratio):.3f}"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "exp2_ratio_boxplot.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--data_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="weights_d2_analysis/correct_category")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fusions = load_fusion_by_subject(run_dir)
    keys, R, _ = unique_image_rates(fusions)

    print("==== Exp1 category ====")
    e1 = exp1_category(keys, R, out_dir)
    print(json.dumps(e1["coarse_summary"], indent=2))

    print("==== Exp2 correct vs incorrect ====")
    e2 = exp2_correct_incorrect(run_dir, data_path, keys, R, fusions, out_dir)
    print(json.dumps(e2, indent=2))

    summary = {"exp1_category": e1, "exp2_correct_incorrect": e2}
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Wrote", out_dir)


if __name__ == "__main__":
    main()
