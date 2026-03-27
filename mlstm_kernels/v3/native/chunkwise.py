"""This file contains native PyTorch implementations of the chunkwise mLSTM formulation."""

import torch

from einops import rearrange


def mlstm_chunkwise(
    q: torch.Tensor,  # (B, T, NH, DHQK)
    k: torch.Tensor,  # (B, T, NH, DHQK)
    v: torch.Tensor,  # (B, T, NH, DHHV)
    i: torch.Tensor,  # (B, T, NH)
    f: torch.Tensor,  # (B, T, NH)
    c_initial: torch.Tensor = None,  # (B, NH, DHQK, DHHV)
    n_initial: torch.Tensor = None,  # (B, NH, DHQK)
    m_initial: torch.Tensor = None,  # (B, NH, 1)
    return_last_states: bool = False,
    chunk_size: int = 64,
    qk_scale: float = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    B, T, NH, DHQK, DHHV = *q.shape, v.shape[-1]

    if qk_scale is None:
        qk_scale = 1.0 / (DHQK**0.5)

    # TODO implement the chunkwise mLSTM forward pass using native PyTorch operations, following the formulation in the paper.

    matH = torch.zeros(B, T, NH, DHHV, device=q.device, dtype=q.dtype)

    # matH[0] = float("nan")  # TODO remove this line, it's just to check that the output is being written to correctly.

    if return_last_states:
        matC_last = torch.zeros(B, NH, DHQK, DHHV, device=q.device, dtype=q.dtype)
        vecN_last = torch.zeros(B, NH, DHQK, device=q.device, dtype=q.dtype)
        scaM_last = torch.zeros(B, NH, 1, device=q.device, dtype=q.dtype)
        return matH, (matC_last, vecN_last, scaM_last)
    else:
        return matH, None
