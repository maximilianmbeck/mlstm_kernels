#  Copyright (c) NXAI GmbH.
#  This software may be used and distributed according to the terms of the NXAI Community License Agreement.

import logging
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Literal

from ..plot import (
    compute_errors_per_batchhead,
    plot_error_statistics_over_time_per_batchhead,
    plot_numerical_diffs_per_batchhead,
)
from ..plot.diff_imshow import convert_to_diff_imarray_numpy

LOGGER = logging.getLogger(__name__)


# Note: We test the same way as in the FLA repo
def get_rmse_ratio(desired: np.ndarray, actual: np.ndarray) -> float:
    rmse = np.sqrt(np.mean((desired - actual) ** 2))
    baseline_rmse = np.sqrt(np.mean(desired**2))
    ratio = rmse / (baseline_rmse + 1e-8)
    return ratio


def check_close(
    test_specifier: str,
    desired: np.ndarray | torch.Tensor,
    actual: np.ndarray | torch.Tensor,
    ratio: float = 0.005,
    atol: float = 1e-4,
    rtol: float = 1e-2,
    percentiles: list = [50, 90],
    dtype_str: str = "NAtype",
    mode: Literal["allclose", "rmse_ratio"] = "rmse_ratio",
    assertion: bool = True,
) -> bool:
    assert isinstance(desired, (np.ndarray, torch.Tensor))
    assert isinstance(actual, (np.ndarray, torch.Tensor))

    assert desired.shape == actual.shape

    if isinstance(desired, torch.Tensor):
        desired = desired.detach().cpu().numpy()
    if isinstance(actual, torch.Tensor):
        actual = actual.detach().cpu().numpy()

    # closeness in highest precision
    desired = desired.astype(np.float64)
    actual = actual.astype(np.float64)

    assert not np.isnan(desired).any(), "Desired output contains NaNs."
    assert not np.isnan(actual).any(), "Actual output contains NaNs."

    result_allclose = np.allclose(desired, actual, atol=atol, rtol=rtol)

    errors = np.abs(desired - actual)
    rel_errors = np.abs(desired - actual) / (np.abs(desired) + 1e-8)

    error_percentiles = np.percentile(errors, percentiles)

    rmse_ratio = get_rmse_ratio(desired, actual)

    def make_percentile_str(error_percentiles: np.ndarray, percentiles: int) -> str:
        percentile_str = ""
        for i, percentile in enumerate(percentiles):
            percentile_str += f"p{percentile:<3}: {error_percentiles[i]:>5.5e}"
            if i < len(percentiles) - 1:
                percentile_str += "|"
        return percentile_str

    # title = f"{test_specifier:>20}|{dtype_str:>6}| max diff: {(baseline - target).abs().max():>25}| mean diff: {(baseline - target).abs().mean():25} | allclose(atol={atol},rtol={rtol}): {result}"
    title = f"{test_specifier:>20}|{dtype_str:>6}| rmse_ratio: {rmse_ratio:.5f} | diff: {make_percentile_str(error_percentiles, percentiles):>35} | maxreldiff: {np.max(rel_errors):25} | maxdiff: {np.max(errors):25} | meandiff: {np.mean(errors):25} | allclose(atol={atol},rtol={rtol}): {result_allclose} | max abs bl: {np.max(np.abs(desired)):7.6f} | max abs tg: {np.max(np.abs(actual)):.5}"

    print(title)
    LOGGER.info(title)

    if assertion:
        if mode == "allclose":
            np.testing.assert_allclose(actual, desired, atol=atol, rtol=rtol)
        elif mode == "rmse_ratio":
            assert (
                rmse_ratio < ratio
            ), f"RMSE ratio {rmse_ratio:.5f} exceeds threshold {ratio:.5f}"

    if mode == "allclose":
        return result_allclose
    elif mode == "rmse_ratio":
        return rmse_ratio < ratio


def check_correctness(
    test_specifier: str,
    baseline: np.ndarray,
    target: np.ndarray,
    atol: float = 1e-4,
    rtol: float = 1e-2,
    vmax: float = None,
    max_num_batchhead_plots: int = -1,
    percentiles: list = [50, 90],
    savepath: str = None,
    dtype_str: str = "NAtype",
) -> bool:
    result = check_close(
        test_specifier=test_specifier,
        desired=baseline,
        actual=target,
        atol=atol,
        rtol=rtol,
        percentiles=percentiles,
        dtype_str=dtype_str,
        mode="allclose",
        assertion=False,
    )
    if savepath is not None:
        if vmax is None:
            vmax = atol
        savepath = Path(savepath) / f"{test_specifier}--{dtype_str}"
        savepath.mkdir(parents=True, exist_ok=True)

        figs = plot_numerical_diffs_per_batchhead(
            baseline=baseline,
            target=target,
            title=f"{test_specifier}|{dtype_str}",
            vmin=0,
            vmax=vmax,
            rtol=rtol,
            atol=atol,
            max_num_batchhead_plots=max_num_batchhead_plots,
            convert_to_diff_imarray_fn=convert_to_diff_imarray_numpy,
        )
        for i, fig in enumerate(figs):
            fig.savefig(savepath / f"diff_imshow--batchhead_{i}.pdf")
            plt.close()

        figs = plot_error_statistics_over_time_per_batchhead(
            errors=compute_errors_per_batchhead(baseline=baseline, target=target),
            percentiles=[50, 90, 100],
            add_mean=True,
            title=f"{test_specifier}|{dtype_str}",
            ema_alpha=0.02,
            max_num_batchhead_plots=max_num_batchhead_plots,
        )

        for i, fig in enumerate(figs):
            fig.savefig(savepath / f"diff_lineplot--batchhead_{i}.pdf")
            plt.close()

    return result


def verify_output(
    name: str,
    baseline: np.ndarray,
    target: np.ndarray,
    atol: float = 1e-4,
    rtol: float = 1e-2,
    vmax: float = 1e-2,
):
    check_correctness(name, baseline=baseline, target=target, rtol=rtol, atol=atol)
    fig = plot_numerical_diffs_per_batchhead(
        baseline=baseline,
        target=target,
        title=name,
        rtol=rtol,
        atol=atol,
        vmax=vmax,
        convert_to_diff_imarray_fn=convert_to_diff_imarray_numpy,
    )
    return fig
