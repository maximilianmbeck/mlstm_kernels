import torch


# PyTorch
def mlstm_chunkwise__recurrent_fw_C(
    k: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    i: torch.Tensor,
    c_initial: torch.Tensor,
    n_initial: torch.Tensor,
    m_initial: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
]:
    pass
