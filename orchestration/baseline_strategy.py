"""
BaselineStrategy: Flower Strategy wrapping BaselineAdapter (B1-B9).

Provides the same aggregate_fit interface as CascadeRouter so that
train.py can swap it in via --baseline without any other changes.
"""

from collections.abc import Callable

import numpy as np
import torch
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from baselines.adapter import BaselineAdapter


class BaselineStrategy(FedAvg):
    """
    Flower strategy that delegates aggregation to a single baseline (B1-B9).

    Reuses the same flatten/reconstruct logic as CascadeRouter so results
    are directly comparable. No cascade layers, no reputation tracking.
    """

    def __init__(
        self,
        baseline_name: str,
        evaluate_metrics_aggregation_fn: Callable | None = None,
        **baseline_kwargs,
    ):
        super().__init__(
            evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
        )
        self.adapter = BaselineAdapter(baseline_name, **baseline_kwargs)
        self.latest_aggregated_ndarrays: list[np.ndarray] | None = None
        self.latest_flat_global: torch.Tensor | None = None

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        """Aggregate using the chosen baseline, then reconstruct per-layer arrays."""

        if not results:
            return None, {}

        # ------------------------------------------------------------------
        # 1. Extract client IDs and parameter arrays
        # ------------------------------------------------------------------
        client_ids: list[str] = []
        client_param_ndarrays: list[list[np.ndarray]] = []

        for client_proxy, fit_res in results:
            client_ids.append(client_proxy.cid)
            client_param_ndarrays.append(parameters_to_ndarrays(fit_res.parameters))

        # ------------------------------------------------------------------
        # 2. Flatten each client's floating-point parameters into one vector
        # ------------------------------------------------------------------
        flattened: list[torch.Tensor] = []
        shapes: list[tuple] = []
        dtypes: list[np.dtype] = []

        # Capture shapes/dtypes from first client (all clients share same architecture)
        for arr in client_param_ndarrays[0]:
            shapes.append(arr.shape)
            dtypes.append(arr.dtype)

        for ndarrays in client_param_ndarrays:
            parts = [
                np.asarray(arr, dtype=np.float32).reshape(-1)
                for arr in ndarrays
                if np.issubdtype(arr.dtype, np.floating)
            ]
            flat = np.concatenate(parts, axis=0)
            flattened.append(torch.from_numpy(flat.copy()))

        print(
            f"[{self.adapter.name}] Round {server_round}: "
            f"{len(client_ids)} clients, "
            f"{flattened[0].numel()} parameters/client",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 3. Aggregate with the baseline
        #    Compute update deltas if previous global model is available.
        #    For FLTrust, pass server_gradient (previous aggregated delta or
        #    honest median fallback).
        # ------------------------------------------------------------------
        if self.latest_flat_global is not None:
            deltas = [w - self.latest_flat_global for w in flattened]
            server_gradient = torch.stack(deltas).median(dim=0).values
        else:
            deltas = flattened
            server_gradient = None

        agg_flat: torch.Tensor = self.adapter.aggregate(
            deltas,
            client_ids=client_ids,
            server_gradient=server_gradient,
        )

        # If we aggregated deltas, add back the previous global model to reconstruct weights
        if self.latest_flat_global is not None:
            agg_flat = self.latest_flat_global + agg_flat

        # ------------------------------------------------------------------
        # 4. Reconstruct per-layer arrays from the flat aggregated vector
        # ------------------------------------------------------------------
        agg_numpy = agg_flat.detach().cpu().numpy().astype(np.float32)

        aggregated_ndarrays: list[np.ndarray] = []
        offset = 0
        for i, (shape, dtype) in enumerate(zip(shapes, dtypes)):
            if np.issubdtype(dtype, np.floating):
                size = int(np.prod(shape))
                layer_flat = agg_numpy[offset : offset + size]
                offset += size
                aggregated_ndarrays.append(layer_flat.reshape(shape).astype(dtype))
            else:
                # Non-floating buffers: copy from first client (same as CascadeRouter)
                aggregated_ndarrays.append(client_param_ndarrays[0][i].copy())

        self.latest_aggregated_ndarrays = aggregated_ndarrays

        # Store flattened float parameters for next round's delta computation
        flat_float_parts = [
            np.asarray(arr, dtype=np.float32).reshape(-1)
            for arr in aggregated_ndarrays
            if np.issubdtype(arr.dtype, np.floating)
        ]
        if flat_float_parts:
            self.latest_flat_global = torch.from_numpy(np.concatenate(flat_float_parts, axis=0))

        return ndarrays_to_parameters(aggregated_ndarrays), {
            "server_round": server_round,
        }
