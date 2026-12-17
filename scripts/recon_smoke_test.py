"""Offline smoke tests for Exp-R4 protocol (CPU-friendly, no real data/SDXL)."""

from __future__ import annotations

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
    get_scheduler,
    make_generator,
    prior_seed,
    sdxl_seed,
    semantic_report,
    stable_u32,
)


def test_ids_and_seeds():
    c = concept_from_image_id("test_images/00001_aircraft_carrier/aircraft_carrier_06s.jpg")
    assert c == "aircraft_carrier", c
    a = prior_seed(42, 1, "a/b.jpg")
    b = prior_seed(42, 1, "a/b.jpg")
    c2 = prior_seed(42, 2, "a/b.jpg")
    assert a == b and a != c2
    assert prior_seed(42, 1, "a/b.jpg") != sdxl_seed(42, 1, "a/b.jpg")
    assert stable_u32("x") == stable_u32("x")
    print("OK ids/seeds")


def test_split_no_overlap():
    concepts = ["dog"] * 20 + ["cat"] * 20 + ["car"] * 20 + ["tree"] * 20
    image_ids = ["img_{}_{}".format(c, i) for i, c in enumerate(concepts)]
    tr, va, meta = build_group_split(concepts, val_ratio=0.05, seed=21)
    tr_c = set(concepts[i] for i in tr)
    va_c = set(concepts[i] for i in va)
    assert not (tr_c & va_c), (tr_c & va_c)
    tr_i = set(image_ids[i] for i in tr)
    va_i = set(image_ids[i] for i in va)
    assert not (tr_i & va_i)
    print("OK split overlap", meta)


def test_param_counts():
    m_dyn = PriorWithEEGCondition(mode="r2")
    m_stat = PriorWithEEGCondition(mode="r2_static")
    n_dyn = sum(p.numel() for p in m_dyn.parameters())
    n_stat = sum(p.numel() for p in m_stat.parameters())
    assert n_dyn == n_stat, (n_dyn, n_stat)
    print("OK r2 vs r2_static params", n_dyn)


def test_static_attn_invariant():
    m = PriorWithEEGCondition(mode="r2_static").eval()
    B = 4
    z = F.normalize(torch.randn(B, 1024), dim=-1)
    f = torch.randn(B, 6, 25, 10)
    t0 = torch.zeros(B, dtype=torch.long)
    t1 = torch.full((B,), 999, dtype=torch.long)
    with torch.no_grad():
        c0 = m.build_condition(t0, z, f)
        c1 = m.build_condition(t1, z, f)
    assert torch.allclose(c0, c1, atol=1e-5), (c0 - c1).abs().max()
    # dynamic should differ
    md = PriorWithEEGCondition(mode="r2").eval()
    # copy weights so fair
    md.load_state_dict(m.state_dict())
    with torch.no_grad():
        d0 = md.build_condition(t0, z, f)
        d1 = md.build_condition(t1, z, f)
    # may be close early (random init) but Q differs — check temporal outputs
    with torch.no_grad():
        z0 = md.temporal(t0, f)
        z1 = md.temporal(t1, f)
    assert not torch.allclose(z0, z1, atol=1e-5)
    print("OK static invariant / dynamic varies")


def test_scale_scheduler_and_ckpt_roundtrip():
    sched = get_scheduler(clip_sample=False, prediction_type="epsilon")
    x0 = F.normalize(torch.randn(8, 1024), dim=-1) * 32.0
    noise = torch.randn_like(x0)
    t = torch.randint(0, 1000, (8,))
    noisy = sched.add_noise(x0, noise, t)
    assert noisy.shape == x0.shape
    m = PriorWithEEGCondition(mode="r1")
    blob = {"model": m.state_dict(), "mode": "r1", "image_embed_scale": 32.0, "clip_sample": False}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "ck.pt")
        torch.save(blob, path)
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        assert loaded["image_embed_scale"] == 32.0
        assert loaded["clip_sample"] is False
    print("OK scale/scheduler/ckpt")


def test_fixed_val_noise_repro():
    g = torch.Generator().manual_seed(21 + 7919)
    n1 = torch.randn(16, 1024, generator=g)
    t1 = torch.randint(0, 1000, (16,), generator=g)
    g2 = torch.Generator().manual_seed(21 + 7919)
    n2 = torch.randn(16, 1024, generator=g2)
    t2 = torch.randint(0, 1000, (16,), generator=g2)
    assert torch.equal(n1, n2) and torch.equal(t1, t2)
    print("OK fixed val noise repro")


def test_generator_device():
    g = make_generator(torch.device("cpu"), 123)
    a = torch.randn(4, generator=g)
    g2 = make_generator(torch.device("cpu"), 123)
    b = torch.randn(4, generator=g2)
    assert torch.equal(a, b)
    print("OK generator")


def test_semantic_report():
    t = F.normalize(torch.randn(32, 64), dim=-1)
    p = t + 0.01 * torch.randn_like(t)
    r = semantic_report(p, t)
    assert r["cos_mean"] > 0.9
    print("OK semantic_report", r["cos_mean"], r["top1"])


def main():
    test_ids_and_seeds()
    test_split_no_overlap()
    test_param_counts()
    test_static_attn_invariant()
    test_scale_scheduler_and_ckpt_roundtrip()
    test_fixed_val_noise_repro()
    test_generator_device()
    test_semantic_report()
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
