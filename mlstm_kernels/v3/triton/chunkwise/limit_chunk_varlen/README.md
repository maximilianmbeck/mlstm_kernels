# limit chunk varlen

This module contains a rewrite of the limit chunk kernels with varlen support.

Here we apply several tricks that are implemented in the FLA repository (credits to their contributors).

Several improvements are:
- moving away from head first shapes, e.g. (B, NH, S, DHQK) -> (B, S, NH, DHQK)
- variable length support (necessary especially for inference) -> (1, N, NH, DHQK) + cu_seqlens
- splitting the memory state tensors passed between the recurrent kernel and the parallel kernel, i.e. c (1:T), ct (T), and make outputting ct optional
- cleaner code by not passing in the strides in the kernels
- simpler codebase layout by reducing the number of files
- test individual kernels for faster error detection
