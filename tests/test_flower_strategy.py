"""
Numerical Verification for Chunk 5: CascadeRouter Flower Strategy Adapter
"""

from unittest.mock import MagicMock

import numpy as np
from flwr.common import (
    Code,
    FitRes,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

from orchestration.flower_strategy import CascadeRouter


def create_mock_client(cid: str) -> MagicMock:
    client = MagicMock(spec=ClientProxy)
    client.cid = cid
    return client


def test_cascade_router_execution():
    print("\n--- Test: CascadeRouter Aggregate Fit ---")
    strategy = CascadeRouter()

    # Create 5 mock client fit results across 3 rounds
    weights = [
        np.random.randn(10, 5).astype(np.float32),
        np.random.randn(5).astype(np.float32),
    ]
    fit_res = FitRes(
        status=Status(code=Code.OK, message="Success"),
        parameters=ndarrays_to_parameters(weights),
        num_examples=100,
        metrics={},
    )

    results = [(create_mock_client(f"client_{i}"), fit_res) for i in range(5)]

    for r in range(1, 4):
        parameters, metrics = strategy.aggregate_fit(server_round=r, results=results, failures=[])
        assert "layer1_reject_rate_raw" in metrics, "Missing layer1_reject_rate_raw in metrics"
        assert "layer1_reject_rate_at_threshold" in metrics, (
            "Missing layer1_reject_rate_at_threshold in metrics"
        )
        assert "layer2_reject_rate_raw" in metrics, "Missing layer2_reject_rate_raw in metrics"
        assert "layer2_reject_rate_at_threshold" in metrics, (
            "Missing layer2_reject_rate_at_threshold in metrics"
        )
        assert "layer3_reject_rate_raw" in metrics, "Missing layer3_reject_rate_raw in metrics"
        assert "layer3_reject_rate_at_threshold" in metrics, (
            "Missing layer3_reject_rate_at_threshold in metrics"
        )
        print(f"Round {r} Metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

        # Verify structure of aggregated parameters
        assert parameters is not None, "Aggregated parameters should not be None"
        agg_ndarrays = parameters_to_ndarrays(parameters)
        assert len(agg_ndarrays) == len(weights), "Aggregated weights layer count mismatch"
        assert agg_ndarrays[0].shape == weights[0].shape, "Aggregated shape mismatch"

    print("✓ CascadeRouter aggregate_fit test PASSED")


def test_cascade_router_empty_results():
    print("\n--- Test: CascadeRouter Empty Results ---")
    strategy = CascadeRouter()
    parameters, metrics = strategy.aggregate_fit(server_round=1, results=[], failures=[])
    assert parameters is None
    assert metrics == {}
    print("✓ CascadeRouter empty results test PASSED")


def test_batchnorm_integer_buffers_filtered():
    """Verify non-floating integer buffers (like num_batches_tracked) are filtered from flattening."""
    weights = [
        np.random.randn(10, 5).astype(np.float32),
        np.array([42], dtype=np.int64),  # simulated num_batches_tracked
    ]
    tensors = CascadeRouter._flatten_parameters(["client_0"], [weights])
    # Flattened vector should only contain the 50 float elements, omitting the int64 buffer
    assert tensors[0].numel() == 50


def test_delta_scoring_detects_sign_flip():
    """Verify Layer 1 detects sign-flip on deltas, whereas absolute weights would obscure it."""
    np.random.seed(1)
    strategy = CascadeRouter()

    # Round 1: set up initial global weights
    w_init = [np.random.randn(10, 5).astype(np.float32)]
    fit_res_init = FitRes(
        status=Status(code=Code.OK, message="Success"),
        parameters=ndarrays_to_parameters(w_init),
        num_examples=100,
        metrics={},
    )
    strategy.aggregate_fit(1, [(create_mock_client("c0"), fit_res_init)], [])

    # Round 2: 9 honest clients have delta = delta_w + noise, 1 adversary has delta = -delta_w
    delta_w = np.random.randn(10, 5).astype(np.float32) * 0.05
    results = []
    for i in range(9):
        noise = np.random.randn(10, 5).astype(np.float32) * 0.01
        res = FitRes(
            status=Status(code=Code.OK, message="Success"),
            parameters=ndarrays_to_parameters([w_init[0] + delta_w + noise]),
            num_examples=100,
            metrics={},
        )
        results.append((create_mock_client(f"honest_{i}"), res))

    adv_res = FitRes(
        status=Status(code=Code.OK, message="Success"),
        parameters=ndarrays_to_parameters([w_init[0] - delta_w]),
        num_examples=100,
        metrics={},
    )
    results.append((create_mock_client("adversary"), adv_res))

    _, metrics = strategy.aggregate_fit(2, results, [])
    # Adversary should be rejected
    assert (
        float(metrics["layer1_reject_rate_raw"]) > 0.0
        or float(metrics["layer1_reject_rate_at_threshold"]) > 0.0
    )


def test_non_float_buffers_from_accepted_client():
    """Verify non-float buffers are copied from the first accepted client, not client 0 if rejected."""
    np.random.seed(0)
    strategy = CascadeRouter()

    # Generate 10 clients where client 0 is an extreme outlier (1000x norm) so Layer 1 hard-rejects it
    base_w = np.random.randn(10, 5).astype(np.float32) * 0.1
    c0_weights = [
        base_w * 1000.0,
        np.array([999], dtype=np.int64),
    ]
    results = [
        (
            create_mock_client("c0"),
            FitRes(Status(Code.OK, ""), ndarrays_to_parameters(c0_weights), 100, {}),
        )
    ]
    for i in range(1, 10):
        cw = [
            base_w + np.random.randn(10, 5).astype(np.float32) * 0.01,
            np.array([123], dtype=np.int64),
        ]
        results.append(
            (
                create_mock_client(f"c{i}"),
                FitRes(Status(Code.OK, ""), ndarrays_to_parameters(cw), 100, {}),
            )
        )

    params, _ = strategy.aggregate_fit(1, results, [])
    assert params is not None
    agg = parameters_to_ndarrays(params)
    # The int buffer should be 123 (from accepted client c1), NOT 999 (from rejected client c0)
    assert agg[1][0] == 123


if __name__ == "__main__":
    test_cascade_router_execution()
    test_cascade_router_empty_results()
    test_batchnorm_integer_buffers_filtered()
    test_delta_scoring_detects_sign_flip()
    test_non_float_buffers_from_accepted_client()
    print("\n==========================================")
    print("ALL CHUNK 5 FLOWER STRATEGY TESTS PASSED ✓")
    print("==========================================")
