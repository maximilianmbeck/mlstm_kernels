# mLSTM kernels v3

In this module we will add facelifted kernels from the earlier `mlstm_kernels` versions.

These updates are inspired by the grandious FLA repository (credits to their contributors).

The main updates are:
- We move away from "head-first" shapes, e.g. (B, NH, S, DHQK) -> (B, S, NH, DHQK)
- We add variable length support, which is necessary especially for inference.
    -> We support the following input shapes in addition to a cumulative sequence length tensor: (1, N, NH, DHQK) + cu_seqlens
- We split the memory state tensors which are passed between the recurrent kernel and the parallel kernel in the chunkwise formulations, i.e. c (1:T), ct (T), and make outputting ct optional
    -> During training this saves storing/computing of the final ct state as it usually not needed.

In addition we drop JAX support, which is why we reorganize the module structure for better readability.
Now we include all pytorch wrappers for the triton kernels in the `triton/` submodule. In contrast, earlier we only placed the triton kernels in the `triton/` and moved the jax and torch wrappers/frontents to the respective `jax/` and `torch/` submodule.
