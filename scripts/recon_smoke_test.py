"""Offline smoke tests for Exp-R4 protocol (CPU-friendly)."""

from __future__ import annotations

import json
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)

from models.recon_prior import PriorWithEEGCondition
from recon_common import (
    build_group_split,
    concept_from_image_id,
    data_fingerprint,
    get_scheduler,
    make_generator,
    prior_seed,
    save_split_manifest,
    sdxl_seed,
    semantic_report_per_subject,
    stable_u32,
    validate_split_manifest,
)


def test_ids_and_seeds():
    c = concept_from_image_id("test_images/00001_aircraft_carrier/aircraft_carrier_06s.jpg")
    assert c == "aircraft_carrier", c
    assert prior_seed(42, 1, "a/b.jpg") == prior_seed(42, 1, "a/b.jpg")
    assert prior_seed(42, 1, "a/b.jpg") != sdxl_seed(42, 1, "a/b.jpg")
    assert stable_u32("x") == stable_u32("x")
    print("OK ids/seeds")


def test_split_no_overlap():
    concepts = ["dog"] * 20 + ["cat"] * 20 + ["car"] * 20 + ["tree"] * 20
    tr, va, meta = build_group_split(concepts, val_ratio=0.05, seed=21)
    assert not (set(concepts[i] for i in tr) & set(concepts[i] for i in va))
    print("OK split overlap", meta)


def test_param_counts():
    m_dyn = PriorWithEEGCondition(mode="r2")
    m_stat = PriorWithEEGCondition(mode="r2_static")
    assert sum(p.numel() for p in m_dyn.parameters()) == sum(
        p.numel() for p in m_stat.parameters()
    )
    print("OK r2 vs r2_static params")


def test_static_vs_dynamic_nonzero_gamma():
    """Non-zero gamma: static C independent of t; dynamic Z_T changes with t."""
    m = PriorWithEEGCondition(mode="r2_static").eval()
    with torch.no_grad():
        m.gamma.fill_(0.3)
    B = 4
    z = F.normalize(torch.randn(B, 1024), dim=-1)
    f = torch.randn(B, 6, 25, 10)
    t0 = torch.zeros(B, dtype=torch.long)
    t1 = torch.full((B,), 999, dtype=torch.long)
    with torch.no_grad():
        c0 = m.build_condition(t0, z, f)
        c1 = m.build_condition(t1, z, f)
    assert torch.allclose(c0, c1, atol=1e-5), float((c0 - c1).abs().max())

    md = PriorWithEEGCondition(mode="r2").eval()
    md.load_state_dict(m.state_dict())
    with torch.no_grad():
        md.gamma.fill_(0.3)
        z0 = md.temporal(t0, f)
        z1 = md.temporal(t1, f)
        d0 = md.build_condition(t0, z, f)
        d1 = md.build_condition(t1, z, f)
    assert not torch.allclose(z0, z1, atol=1e-5)
    assert not torch.allclose(d0, d1, atol=1e-5)
    print("OK static/dynamic with gamma=0.3")


def test_val_mse_elementwise():
    pred = torch.randn(8, 1024)
    noise = torch.randn(8, 1024)
    v_sum = F.mse_loss(pred, noise, reduction="sum").item()
    wrong = v_sum / pred.shape[0]
    right = v_sum / pred.numel()
    mean = F.mse_loss(pred, noise, reduction="mean").item()
    assert abs(right - mean) < 1e-6
    assert abs(wrong - mean * 1024) < 1e-3
    print("OK val MSE elementwise", right)


def test_per_subject_semantic_dedup():
    # 2 subjects, same 4 image ids each → gallery size 4 per subject
    ids = ["img/a.jpg", "img/b.jpg", "img/c.jpg", "img/d.jpg"] * 2
    subs = [1] * 4 + [2] * 4
    target = F.normalize(torch.randn(8, 32), dim=-1)
    # duplicate targets across subjects for same image id
    target[4:] = target[:4]
    pred = target + 0.01 * torch.randn_like(target)
    rep = semantic_report_per_subject(pred, target, subs, ids, seed=0)
    assert rep["protocol"] == "per_subject_image_id_dedup"
    assert rep["n_subjects"] == 2
    assert rep["top1"] > 0.9
    # pooled index Top-1 would be confused by cross-subject twins; per-subject should be fine
    print("OK per-subject semantic", rep["cos_mean"], rep["top1"], rep["two_way"])


def test_manifest_mismatch_rejects():
    image_ids = ["a/1.jpg", "b/2.jpg", "c/3.jpg", "d/4.jpg"]
    concepts = ["a", "b", "c", "d"]
    subjects = [1, 1, 2, 2]
    tr, va, meta = build_group_split(concepts, val_ratio=0.25, seed=21)
    man = {
        "group_by": "concept",
        "seed": 21,
        "val_ratio": 0.25,
        "meta": meta,
        "train_indices": tr,
        "val_indices": va,
        "n_samples": 4,
        "data_sha256": data_fingerprint(image_ids, concepts, subjects),
        "ordered_image_ids": image_ids,
        "ordered_concepts": concepts,
        "ordered_subjects": subjects,
    }
    validate_split_manifest(man, image_ids, concepts, subjects)  # ok
    bad_ids = list(image_ids)
    bad_ids[0] = "zzz/other.jpg"
    try:
        validate_split_manifest(man, bad_ids, concepts, subjects)
        raise AssertionError("expected mismatch")
    except RuntimeError as e:
        assert "mismatch" in str(e).lower() or "sha256" in str(e).lower()
    print("OK manifest mismatch rejects")


def test_ensure_split_group_by_guard():
    """Existing manifest with wrong/missing group_by must hard-fail."""
    import logging
    from recon_train_prior import ensure_split_manifest

    image_ids = ["a/1.jpg", "b/2.jpg", "c/3.jpg", "d/4.jpg"]
    concepts = ["a", "b", "c", "d"]
    subjects = [1, 1, 2, 2]
    tr, va, meta = build_group_split(concepts, val_ratio=0.25, seed=21)
    base = {
        "seed": 21,
        "val_ratio": 0.25,
        "meta": meta,
        "train_indices": tr,
        "val_indices": va,
        "n_samples": 4,
        "data_sha256": data_fingerprint(image_ids, concepts, subjects),
        "ordered_image_ids": image_ids,
        "ordered_concepts": concepts,
        "ordered_subjects": subjects,
    }
    log = logging.getLogger("smoke_split")
    log.handlers.clear()
    log.addHandler(logging.NullHandler())
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "split.json")
        bad = dict(base, group_by="image")
        save_split_manifest(path, bad)
        try:
            ensure_split_manifest(
                path, image_ids, concepts, subjects, 0.25, 21, "concept", log
            )
            raise AssertionError("expected group_by mismatch")
        except RuntimeError as e:
            assert "group_by" in str(e)
        missing = dict(base)  # no group_by
        save_split_manifest(path, missing)
        try:
            ensure_split_manifest(
                path, image_ids, concepts, subjects, 0.25, 21, "concept", log
            )
            raise AssertionError("expected missing group_by")
        except RuntimeError as e:
            assert "group_by" in str(e)
        ok = dict(base, group_by="concept")
        save_split_manifest(path, ok)
        man = ensure_split_manifest(
            path, image_ids, concepts, subjects, 0.25, 21, "concept", log
        )
        assert man["group_by"] == "concept"
    print("OK ensure_split group_by guard")


def test_scheduler_no_silent_fallback():
    try:
        # If diffusers is installed this succeeds; if not, must raise (not SimpleDDPM)
        sched = get_scheduler(allow_simple=False, clip_sample=False)
        assert sched is not None
        print("OK scheduler (diffusers)", type(sched).__name__)
    except RuntimeError as e:
        assert "diffusers" in str(e).lower()
        print("OK scheduler refuses SimpleDDPM silently")


def test_fixed_shuffle_perm():
    m = PriorWithEEGCondition(mode="r2").eval()
    with torch.no_grad():
        m.gamma.fill_(0.5)
    f = torch.randn(2, 6, 25, 10)
    t = torch.zeros(2, dtype=torch.long)
    m.temporal.set_content_shuffle_perm(seed=7)
    with torch.no_grad():
        a1 = m.temporal(t, f, shuffle_token_content=True)
        a2 = m.temporal(t, f, shuffle_token_content=True)
    assert torch.allclose(a1, a2)
    m.temporal.set_content_shuffle_perm(seed=8)
    with torch.no_grad():
        a3 = m.temporal(t, f, shuffle_token_content=True)
    assert not torch.allclose(a1, a3, atol=1e-5)
    try:
        m.temporal.clear_content_shuffle_perm()
        m.temporal(t, f, shuffle_token_content=True)
        raise AssertionError("expected RuntimeError without perm")
    except RuntimeError:
        pass
    print("OK fixed content shuffle perm")


def test_scale32_train_step_shapes():
    """Mini train step with scale=32 + clip_sample=False."""
    try:
        sched = get_scheduler(clip_sample=False, allow_simple=False)
    except RuntimeError:
        sched = get_scheduler(clip_sample=False, allow_simple=True)
    model = PriorWithEEGCondition(mode="r1")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    z_e = F.normalize(torch.randn(16, 1024), dim=-1)
    f_e = torch.randn(16, 6, 25, 10)
    z_i = F.normalize(torch.randn(16, 1024), dim=-1) * 32.0
    noise = torch.randn_like(z_i)
    t = torch.randint(0, 1000, (16,))
    noisy = sched.add_noise(z_i, noise, t)
    pred = model(noisy, t, z_e, f_e)
    loss = F.mse_loss(pred, noise)
    loss.backward()
    opt.step()
    # "inference" unscale
    h = torch.randn(16, 1024)
    h_unit = h / 32.0
    assert h_unit.shape == (16, 1024)
    print("OK scale=32 train step", float(loss))


def test_fixed_val_noise_repro():
    g = torch.Generator().manual_seed(21 + 7919)
    n1 = torch.randn(16, 1024, generator=g)
    g2 = torch.Generator().manual_seed(21 + 7919)
    n2 = torch.randn(16, 1024, generator=g2)
    assert torch.equal(n1, n2)
    print("OK fixed val noise repro")


def test_mlp_r5_r6_forward():
    """R5 flatten encoder (not mean-pool), R6 weights, γ=0 + MLP head inheritance."""
    import tempfile
    from models.recon_mlp import (
        MLPMapper,
        SpatioTemporalMLP,
        StaticTemporalMLP,
        build_mlp_mapper,
        load_mlp_head_from_ckpt,
        mlp_forward,
    )

    z = F.normalize(torch.randn(4, 1024), dim=-1)
    f = torch.randn(4, 6, 25, 10)
    m0 = MLPMapper()
    m5 = SpatioTemporalMLP()
    m6 = StaticTemporalMLP()
    with torch.no_grad():
        assert list(m0(z).shape) == [4, 1024]
        assert abs(float(m5.gamma)) < 1e-8
        assert abs(float(m6.gamma)) < 1e-8
        # R5 out is Linear(60*128 → 1024), not mean-pool
        assert m5.encoder.out.in_features == 60 * 128
        h5 = m5(z, f)
        h6 = m6(z, f)
        assert list(h5.shape) == [4, 1024]
        assert list(h6.shape) == [4, 1024]
        _, w = m6.fusion(f, return_weights=True)
        assert torch.allclose(w.sum(), torch.tensor(1.0), atol=1e-5)
        # PE distinguishes positions after flatten: zero content + PE → non-constant map
        f_zero = torch.zeros_like(f)
        z_t = m5.encoder(f_zero)
        assert z_t.abs().sum() > 0  # PE path contributes
        for mode in ("mlp", "mlp_st", "mlp_static"):
            m = build_mlp_mapper(mode)
            out = mlp_forward(m, z, f)
            assert list(out.shape) == [4, 1024]
            assert torch.allclose(out.norm(dim=-1), torch.ones(4), atol=1e-4)

    # Inherit R4.5 MLP head → γ=0 matches MLP(z)
    with tempfile.TemporaryDirectory() as td:
        ck = os.path.join(td, "r45.pth")
        torch.save({"model": m0.state_dict(), "mode": "mlp"}, ck)
        m5b = SpatioTemporalMLP()
        load_mlp_head_from_ckpt(m5b, ck)
        with torch.no_grad():
            assert torch.allclose(m5b(z, f), m0(z), atol=1e-5)
        m6b = StaticTemporalMLP()
        load_mlp_head_from_ckpt(m6b, ck)
        with torch.no_grad():
            assert torch.allclose(m6b(z, f), m0(z), atol=1e-5)
    print("OK mlp R5/R6 forward + init inheritance")


def main():
    test_ids_and_seeds()
    test_split_no_overlap()
    test_param_counts()
    test_static_vs_dynamic_nonzero_gamma()
    test_val_mse_elementwise()
    test_per_subject_semantic_dedup()
    test_manifest_mismatch_rejects()
    test_ensure_split_group_by_guard()
    test_scheduler_no_silent_fallback()
    test_fixed_shuffle_perm()
    test_scale32_train_step_shapes()
    test_fixed_val_noise_repro()
    test_mlp_r5_r6_forward()
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
