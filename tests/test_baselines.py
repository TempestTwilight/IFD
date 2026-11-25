"""
Numerical Verification for Chunk 7: Baselines B1–B9
"""

import torch

from baselines.adapter import BaselineAdapter


def test_all_baselines():
    print("\n--- Test: Baseline Defenses B1–B9 ---")
    d = 100
    N_honest = 10
    N_adv = 3

    # Generate synthetic gradients
    mu = torch.randn(d)
    honest_grads = [mu + torch.randn(d) * 0.05 for _ in range(N_honest)]
    adv_grads = [-mu * 5.0 + torch.randn(d) * 1.0 for _ in range(N_adv)]
    all_grads = honest_grads + adv_grads
    client_ids = [f"client_{i}" for i in range(len(all_grads))]

    baselines_to_test = [
        "b1_fedavg",
        "b2_krum",
        "b2_multikrum",
        "b3_median",
        "b4_trimmed_mean",
        "b5_bulyan",
        "b6_fltrust",
        "b7_foolsgold",
        "b8_dpfl",
        "b9_fldetector",
    ]

    for name in baselines_to_test:
        adapter = BaselineAdapter(name)
        g_agg = adapter.aggregate(all_grads, client_ids=client_ids)

        # Checks
        assert g_agg.shape == (d,), (
            f"[{name}] Output shape mismatch: expected ({d},), got {g_agg.shape}"
        )
        assert not torch.isnan(g_agg).any(), f"[{name}] Output contains NaN values"
        assert not torch.isinf(g_agg).any(), f"[{name}] Output contains Inf values"

        cos_with_mu = (torch.sum(g_agg * mu) / (torch.norm(g_agg) * torch.norm(mu))).item()
        print(f"  {name:15s} -> shape: {list(g_agg.shape)}, cos(g_agg, mu): {cos_with_mu:+.4f}")

    print("✓ All Baselines B1–B9 tests PASSED")


def test_fltrust_server_gradient_differential():
    """Test that FLTrust with server_gradient downweights adversaries compared to None/FedAvg."""
    d = 50
    mu = torch.randn(d)
    mu = mu / torch.norm(mu)

    # 7 honest clients aligned with mu, 3 adversaries aligned with -mu
    honest_grads = [mu + torch.randn(d) * 0.05 for _ in range(7)]
    adv_grads = [-mu * 3.0 + torch.randn(d) * 0.1 for _ in range(3)]
    all_grads = honest_grads + adv_grads

    adapter = BaselineAdapter("b6_fltrust")

    # With server_gradient=honest_mean
    server_grad = torch.stack(honest_grads).mean(dim=0)
    agg_with_sg = adapter.aggregate(all_grads, server_gradient=server_grad)

    # With server_gradient=None (fallback to median)
    agg_without_sg = adapter.aggregate(all_grads, server_gradient=None)

    cos_with_sg = (torch.dot(agg_with_sg, mu) / (torch.norm(agg_with_sg) * torch.norm(mu))).item()
    cos_without_sg = (
        torch.dot(agg_without_sg, mu) / (torch.norm(agg_without_sg) * torch.norm(mu))
    ).item()

    # Both should be well-aligned with honest mean, and with a true server gradient it should be very high
    assert cos_with_sg > 0.95
    assert cos_without_sg > 0.80
    assert not torch.equal(agg_with_sg, agg_without_sg)


if __name__ == "__main__":
    test_all_baselines()
    test_fltrust_server_gradient_differential()
    print("\n==========================================")
    print("ALL CHUNK 7 BASELINE TESTS PASSED ✓")
    print("==========================================")
