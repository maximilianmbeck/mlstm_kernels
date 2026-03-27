import pytest
import torch
from einops import rearrange
from mlstm_kernels.utils.test.checks import check_close
from mlstm_kernels.v3.native.chunkwise import mlstm_chunkwise
from mlstm_kernels.torch.chunkwise.native import (
    mlstm_chunkwise__native_autograd as mlstm_chunkwise_ref,
)


@pytest.mark.parametrize(
    ("B, T, NH, DHQK, DHHV, chunk_size, dtype, device"),
    [
        pytest.param(
            *test,
            id="B={}T={}_NH={}DHQK={}DHHV={}chunk_size={}dtype={}device={}".format(
                *test
            ),
        )
        for test in [
            (2, 16, 4, 32, 64, 16, torch.float32, torch.device("cuda")),
            (1, 64, 2, 16, 32, 16, torch.float32, torch.device("cuda")),
        ]
    ],
)
def test_mlstm_chunkwise(
    B: int,
    T: int,
    NH: int,
    DHQK: int,
    DHHV: int,
    chunk_size: int,
    dtype: torch.dtype,
    device: torch.device,
):
    q = torch.randn(B, T, NH, DHQK, dtype=dtype, device=device)
    k = torch.randn(B, T, NH, DHQK, dtype=dtype, device=device)
    v = torch.randn(B, T, NH, DHHV, dtype=dtype, device=device)
    i = torch.randn(B, T, NH, dtype=dtype, device=device)
    f = torch.randn(B, T, NH, dtype=dtype, device=device)

    c_initial = torch.randn(B, NH, DHQK, DHHV, dtype=dtype, device=device)
    n_initial = torch.randn(B, NH, DHQK, dtype=dtype, device=device)
    m_initial = torch.randn(B, NH, 1, dtype=dtype, device=device)

    q_ref, k_ref, v_ref, i_ref, f_ref = map(
        lambda x: rearrange(
            x.clone(), "b t nh d -> b nh t d" if x.ndim == 4 else "b t nh -> b nh t"
        ),
        (q, k, v, i, f),
    )

    ref_h, (ref_ct, ref_nt, ref_mt) = mlstm_chunkwise_ref(
        q=q_ref,
        k=k_ref,
        v=v_ref,
        i=i_ref,
        f=f_ref,
        c_initial=c_initial,
        n_initial=n_initial,
        m_initial=m_initial,
        return_last_states=True,
        chunk_size=chunk_size,
    )
    ref_h = rearrange(ref_h, "b nh t d -> b t nh d")

    test_h, (test_ct, test_nt, test_mt) = mlstm_chunkwise(
        q=q,
        k=k,
        v=v,
        i=i,
        f=f,
        c_initial=c_initial,
        n_initial=n_initial,
        m_initial=m_initial,
        return_last_states=True,
        chunk_size=chunk_size,
    )

    check_close("mlstm_chunkwise - h", ref_h, test_h)
    check_close("mlstm_chunkwise - ct", ref_ct, test_ct)
    check_close("mlstm_chunkwise - nt", ref_nt, test_nt)
    check_close("mlstm_chunkwise - mt", ref_mt, test_mt)
