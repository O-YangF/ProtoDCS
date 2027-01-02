"""CPU unit tests for the official ProtoDCS implementation (IEEE TCSVT 2026)."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from run_protodcs import (
    ProtoDCSAdapter,
    calculate_edua_uncertainty,
    compute_cache_affinity,
    infonce_loss,
    run_protodcs_on_features,
    update_cache,
)

torch.set_num_threads(1)


def _make_synthetic_stream(n: int = 240, d: int = 32, k: int = 6, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    p_t = F.normalize(torch.randn(d, k, generator=g), dim=0)
    feats, labels, is_known = [], [], []
    for i in range(n):
        if i % 2 == 0:
            c = i % k
            f = F.normalize(p_t[:, c] * 0.78 + torch.randn(d, generator=g) * 0.22, dim=0)
            feats.append(f)
            labels.append(c)
            is_known.append(True)
        else:
            f = F.normalize(torch.randn(d, generator=g), dim=0)
            feats.append(f)
            labels.append(-1)
            is_known.append(False)
    return torch.stack(feats, dim=0), labels, is_known, p_t


def test_edua_digamma_formula_and_gradient() -> None:
    z_zero = torch.zeros(1, 10, requires_grad=True)
    m0 = calculate_edua_uncertainty(z_zero, lambda_au=1.0)
    expected_au0 = float((torch.digamma(torch.tensor(11.0)) - torch.digamma(torch.tensor(2.0))).item())
    assert abs(float(m0["aleatoric_uncertainty"].item()) - expected_au0) < 1e-5
    assert abs(float(m0["epistemic_uncertainty"].item()) - 1.0) < 1e-6

    z_peak = torch.tensor([[10.0] + [0.0] * 9], requires_grad=True)
    mp = calculate_edua_uncertainty(z_peak, lambda_au=1.0)
    assert float(mp["total_uncertainty"].item()) < float(m0["total_uncertainty"].item())
    mp["total_uncertainty"].backward()
    assert float(z_peak.grad[0, 0].item()) < 0.0


def test_infonce_alignment_gradient() -> None:
    q = torch.randn(4, 16, requires_grad=True)
    k = torch.randn(4, 16)
    loss = infonce_loss(q, k, temperature=0.01)
    loss.backward()
    assert float(q.grad.abs().sum().item()) > 0.0


def test_diversity_cache_algorithm2() -> None:
    f0 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    f1 = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    f2 = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    f3 = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    f4 = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    f_new = F.normalize(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.98, 0.19]), dim=0)

    l_best = torch.tensor([[0.95, 0.0, 0.0, 0.0, 0.0, 0.0]])
    l_mid = torch.tensor([[0.50, 0.20, 0.0, 0.0, 0.0, 0.0]])
    l_worst = torch.tensor([[0.10, 0.10, 0.10, 0.10, 0.10, 0.10]])

    cache = {0: [[f0, l_best], [f1, l_best], [f2, l_best], [f3, l_best], [f4, l_worst]]}
    update_cache(cache, 0, [f_new, l_mid], shot_capacity=5, similarity_threshold=0.9)
    assert torch.allclose(cache[0][0][0], f0), "Best anchor slot 0 must be preserved."
    assert torch.allclose(cache[0][4][0], f_new), "Redundant higher-AU slot 4 must be replaced."


def test_probability_space_fusion() -> None:
    text_logits = torch.tensor([[26.0, 25.2, 20.0]])
    feat = torch.tensor([[1.0, 0.0]])
    keys = torch.tensor([[0.70, 0.98, 0.50], [0.0, 0.0, 0.0]])
    values = torch.eye(3)
    vis_resp = compute_cache_affinity(feat, keys, values, alpha=0.5, beta=9.5, num_classes=3)
    pred_prob = int((F.softmax(text_logits, dim=-1) + vis_resp).argmax(dim=-1).item())
    assert pred_prob == 1


def test_strict_ood_isolation_and_causal_invariance() -> None:
    cfg = yaml.safe_load((ROOT / "configs/ood-cifar100.yaml").read_text(encoding="utf-8"))
    feats, labels, is_known, p_t = _make_synthetic_stream(n=240)

    r1 = run_protodcs_on_features(cfg, feats, labels, is_known, p_t)
    assert r1["gmm_fits"] >= 1
    assert r1["text_id_updates"] > 0

    # Label-flip invariance: adaptation must never depend on ground-truth test labels.
    flipped_labels = [(l + 1) % 6 if l >= 0 else 0 for l in labels]
    flipped_known = [not k for k in is_known]
    r_flip = run_protodcs_on_features(cfg, feats, flipped_labels, flipped_known, p_t)
    assert np.allclose(r1["os_scores_final"], r_flip["os_scores_final"], atol=0.0)

    # Causal prefix invariance: altering future samples must not affect earlier predictions.
    feats_pert = feats.clone()
    g2 = torch.Generator().manual_seed(999)
    feats_pert[120:] = F.normalize(torch.randn(feats_pert[120:].shape, generator=g2), dim=-1)
    r_pert = run_protodcs_on_features(cfg, feats_pert, labels, is_known, p_t)
    assert float(np.max(np.abs(np.asarray(r1["os_scores_final"][:120]) - np.asarray(r_pert["os_scores_final"][:120])))) == 0.0
    assert float(np.max(np.abs(np.asarray(r1["os_scores_final"][120:]) - np.asarray(r_pert["os_scores_final"][120:])))) > 1e-3

    # Pure-OOD isolation: an all-OOD sample rejected by fallback threshold must leave global P_t unchanged.
    adapter = ProtoDCSAdapter(cfg, p_t)
    p_before = adapter.clip_weights_global.clone()
    ood_feat = F.normalize(torch.randn(1, 32, generator=g2), dim=-1)
    res = adapter.step(ood_feat)
    if res["predicted_as_ood"]:
        assert torch.allclose(adapter.clip_weights_global, p_before)


def test_all_yaml_configs_valid() -> None:
    expected = [
        "ood-cifar10.yaml",
        "ood-cifar100.yaml",
        "ood-tiny.yaml",
        "imagenet.yaml",
        "imagenet_a.yaml",
        "imagenet_r.yaml",
        "imagenet_s.yaml",
        "imagenet_v.yaml",
    ]
    for name in expected:
        cfg = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        assert cfg["scenario_type"] == "open-set"
        assert cfg["positive"]["alpha"] == 0.5
        assert cfg["positive"]["beta"] == 9.5
        assert cfg["positive"]["shot_capacity"] == 5
        assert cfg["learning_rate"]["text"] == 0.00025
        assert cfg["learning_rate"]["image"] == 0.0075
        assert cfg["learning_rate"]["lambda_au"] == 1.0
        assert cfg["learning_rate"]["lambda_align"] == 0.2


def main() -> None:
    tests = [
        test_edua_digamma_formula_and_gradient,
        test_infonce_alignment_gradient,
        test_diversity_cache_algorithm2,
        test_probability_space_fusion,
        test_strict_ood_isolation_and_causal_invariance,
        test_all_yaml_configs_valid,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} PROTODCS CPU TESTS PASSED")


if __name__ == "__main__":
    main()
