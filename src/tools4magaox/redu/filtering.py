# filtering.py
# 2026/04/06
# these are all the various ways we can filter the data
import logging
import os

import matplotlib.pyplot as plt
import numpy as np

try:
    from .filereads import _coerce_times_to_datetime64
except ImportError:
    from filereads import _coerce_times_to_datetime64

log = logging.getLogger(__name__)

#################### filter functions ####################

def filter_max_value(unsats_data, perc=10):
    # filter out the lowest percentile of max values (3D cube), or of per-frame
    # scalars (1D / column vector from a table).
    arr = np.asarray(unsats_data)
    if arr.ndim == 1:
        max_values = arr
    elif arr.ndim == 2 and arr.shape[1] == 1:
        max_values = arr.ravel()
    else:
        max_values = np.max(unsats_data, axis=(1, 2))
    finite = np.isfinite(max_values)
    if not np.any(finite):
        log.warning("filter_max_value: no finite values; keeping 0 frames")
        good_empty = np.array([], dtype=int)
        log.info(
            "filter_max_value return: max_values shape=%s dtype=%s good_indexes=%s (empty)",
            getattr(max_values, "shape", ()), max_values.dtype, good_empty,
        )
        return max_values, good_empty
    threshold = np.percentile(max_values[finite], perc)
    good_indexes = np.where(finite & (max_values >= threshold))[0]
    log.info(
        "filter_max_value: perc=%s threshold=%s kept %s/%s frames",
        perc,
        threshold,
        len(good_indexes),
        len(max_values),
    )
    mv_min = float(np.nanmin(max_values[finite]))
    mv_max = float(np.nanmax(max_values[finite]))
    idx_lo = int(np.min(good_indexes)) if len(good_indexes) else None
    idx_hi = int(np.max(good_indexes)) if len(good_indexes) else None
    log.info(
        "filter_max_value return: max_values shape=%s dtype=%s finite_min=%s finite_max=%s | "
        "good_indexes shape=%s dtype=%s count=%s idx_range=[%s,%s]",
        max_values.shape,
        max_values.dtype,
        mv_min,
        mv_max,
        good_indexes.shape,
        good_indexes.dtype,
        len(good_indexes),
        idx_lo,
        idx_hi,
    )
    return max_values, good_indexes

def filter_unstat_shifts(shifts, px_max=10, rolling_avg_window=-1):
    """Keep frames where both shift components are within ``px_max`` (absolute of an average shift)."""
    # TODO: implement a rolling average
    shifts = np.asarray(shifts, dtype=float)
    mean_shift = np.mean(shifts, axis=0)
    shifts_r = np.sqrt((shifts[:,0] - mean_shift[0])**2 + (shifts[:,1] - mean_shift[1])**2)
    # filter based of the mean of the shifts
    if rolling_avg_window > 0:
        # TODO: implement a rolling average
        rolling_avg = np.convolve(shifts_r, np.ones(rolling_avg_window)/rolling_avg_window, mode='valid')
        shifts_from_mean = shifts_r - rolling_avg
    good_indexes = np.where(np.abs(shifts_r) <= px_max)[0]
    log.info(
        "filter_unstat_shifts: px_max=%s kept %s/%s frames mean_shift=%s",
        px_max,
        len(good_indexes),
        len(shifts),
        mean_shift.tolist(),
    )
    idx_lo = int(np.min(good_indexes)) if len(good_indexes) else None
    idx_hi = int(np.max(good_indexes)) if len(good_indexes) else None
    log.info(
        "filter_unstat_shifts return: good_indexes shape=%s dtype=%s count=%s idx_range=[%s,%s]",
        good_indexes.shape,
        good_indexes.dtype,
        len(good_indexes),
        idx_lo,
        idx_hi,
    )
    return good_indexes

#################### process filter functions ####################

def filter_max_point(data_cube, sigma_clip=2.0):
    """
    Keep frames whose brightest-pixel position is within ``sigma_clip`` std of the
    mean radial offset (process ``filter_max_point``).
    """
    from numpy import unravel_index

    data_cube = np.asarray(data_cube)
    n = data_cube.shape[0]
    if n == 0:
        return np.array([], dtype=bool), np.array([], dtype=float)
    peak_idxs = np.array([unravel_index(frame.argmax(), frame.shape) for frame in data_cube])
    return filter_max_point_from_peak_idxs(peak_idxs, sigma_clip=sigma_clip)


def filter_max_point_from_peak_idxs(peak_idxs, sigma_clip=2.0):
    """Apply max-point filter from precomputed ``(N, 2)`` peak pixel indices."""
    peak_idxs = np.asarray(peak_idxs, dtype=float)
    n = peak_idxs.shape[0]
    if n == 0:
        return np.array([], dtype=bool), np.array([], dtype=float)
    means = np.mean(peak_idxs, axis=0)
    radius_sq = (peak_idxs[:, 0] - means[0]) ** 2 + (peak_idxs[:, 1] - means[1]) ** 2
    threshold = np.mean(radius_sq) + sigma_clip * np.std(radius_sq)
    pass_mask = radius_sq <= threshold
    log.info(
        "filter_max_point: sigma_clip=%s kept %s/%s frames",
        sigma_clip,
        int(np.sum(pass_mask)),
        n,
    )
    return pass_mask, np.sqrt(radius_sq, dtype=float)


def filter_max_point_from_radii(radius, sigma_clip=2.0):
    """Reapply max-point filter from stored per-frame radii (no image reload)."""
    radius = np.asarray(radius, dtype=float)
    n = radius.size
    if n == 0:
        return np.array([], dtype=bool)
    radius_sq = radius ** 2
    threshold = np.mean(radius_sq) + sigma_clip * np.std(radius_sq)
    pass_mask = radius_sq <= threshold
    log.info(
        "filter_max_point: sigma_clip=%s kept %s/%s frames (from stored radii)",
        sigma_clip,
        int(np.sum(pass_mask)),
        n,
    )
    return pass_mask


def filter_center_shifts(shifts, sigma_clip=2.0, px_max=None):
    """
    Keep frames with shift_y and shift_x near the mean (process step 4).

    When ``px_max`` is set, each component must lie within ``mean ± px_max``
    pixels. Otherwise, components must lie within ``sigma_clip`` standard
    deviations of the mean. Shifts are ``[shift_y, shift_x]``.
    """
    shifts = np.asarray(shifts, dtype=float)
    n = shifts.shape[0]
    if n == 0:
        return np.array([], dtype=bool)
    sy = shifts[:, 0]
    sx = shifts[:, 1]
    sy_mean, sy_std = np.mean(sy), np.std(sy)
    sx_mean, sx_std = np.mean(sx), np.std(sx)
    if px_max is not None:
        pass_y = (sy >= sy_mean - px_max) & (sy <= sy_mean + px_max)
        pass_x = (sx >= sx_mean - px_max) & (sx <= sx_mean + px_max)
        cutoff_desc = f"px_max={px_max}"
    else:
        pass_y = (sy > sy_mean - sigma_clip * sy_std) & (sy < sy_mean + sigma_clip * sy_std)
        pass_x = (sx > sx_mean - sigma_clip * sx_std) & (sx < sx_mean + sigma_clip * sx_std)
        cutoff_desc = f"sigma_clip={sigma_clip}"
    pass_mask = pass_y & pass_x
    log.info(
        "filter_center_shifts: %s kept %s/%s frames",
        cutoff_desc,
        int(np.sum(pass_mask)),
        n,
    )
    return pass_mask


def filter_speckle_intensity(data_centered, speckle_mask, sigma_clip=2.0):
    """
    Keep frames whose masked speckle sum is within ``sigma_clip`` std of the mean.
    """
    data_centered = np.asarray(data_centered)
    if hasattr(speckle_mask, "shaped"):
        mask = np.asarray(speckle_mask.shaped, dtype=float)
    else:
        mask = np.asarray(speckle_mask, dtype=float)
    intensities = np.sum(data_centered * mask, axis=(1, 2))
    return filter_speckle_intensity_values(intensities, sigma_clip=sigma_clip)


def filter_speckle_intensity_values(intensities, sigma_clip=2.0):
    """Apply speckle-intensity filter from precomputed per-frame sums."""
    intensities = np.asarray(intensities, dtype=float)
    n = intensities.size
    if n == 0:
        return np.array([], dtype=bool), np.array([], dtype=float)
    i_mean = np.mean(intensities)
    i_std = np.std(intensities)
    pass_mask = (intensities > i_mean - sigma_clip * i_std) & (
        intensities < i_mean + sigma_clip * i_std
    )
    log.info(
        "filter_speckle_intensity: sigma_clip=%s kept %s/%s frames",
        sigma_clip,
        int(np.sum(pass_mask)),
        n,
    )
    return pass_mask, intensities


def _rolling_local_stats(values, window):
    """
    Per-sample median and robust spread (1.4826 * MAD) over a centered window.

    ``window`` is the number of samples; edges use a truncated window.
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    med = np.full(n, np.nan, dtype=float)
    spread = np.full(n, np.nan, dtype=float)
    if n == 0:
        return med, spread
    half = max(0, int(window) // 2)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        chunk = values[lo:hi]
        chunk = chunk[np.isfinite(chunk)]
        if chunk.size == 0:
            continue
        m = float(np.median(chunk))
        med[i] = m
        mad = float(np.median(np.abs(chunk - m)))
        spread[i] = 1.4826 * mad if mad > 0 else float(np.std(chunk))
    return med, spread


def rms_pass_mask(
    rms_deviations, *, sigma_clip=2.0, max_value=None, window=None
):
    """
    Return boolean mask for RMS deviation cutoff.

    Precedence:
    - If ``window`` is a positive int, keep frames with
      ``rms <= local_median + sigma_clip * local_MAD`` (rolling, VIP-style).
    - If ``max_value`` is set, also require ``rms <= max_value`` (hard ceiling).
    - If neither window nor max_value is set, use a global median + sigma_clip*std.
    """
    rms_deviations = np.asarray(rms_deviations, dtype=float)
    n = rms_deviations.size
    if n == 0:
        return np.array([], dtype=bool)

    if window is not None and int(window) > 1:
        med, spread = _rolling_local_stats(rms_deviations, int(window))
        pass_mask = rms_deviations <= med + float(sigma_clip) * spread
    elif max_value is not None:
        pass_mask = rms_deviations <= max_value
    else:
        ref = np.median(rms_deviations[np.isfinite(rms_deviations)])
        spread = np.std(rms_deviations[np.isfinite(rms_deviations)])
        pass_mask = rms_deviations <= ref + sigma_clip * spread

    if max_value is not None and window is not None and int(window) > 1:
        pass_mask = pass_mask & (rms_deviations <= max_value)
    return pass_mask


def rms_cutoff_threshold(
    rms_deviations, *, sigma_clip=2.0, max_value=None, window=None
):
    """
    Plotting helper for the RMS cutoff.

    With a rolling window, returns the time-varying local cutoff array and a
    label. Otherwise returns a scalar threshold.
    """
    rms_deviations = np.asarray(rms_deviations, dtype=float)
    if window is not None and int(window) > 1:
        med, spread = _rolling_local_stats(rms_deviations, int(window))
        cutoff = med + float(sigma_clip) * spread
        label = f"rolling median+{sigma_clip}σ (window={int(window)})"
        if max_value is not None:
            cutoff = np.minimum(cutoff, float(max_value))
            label = f"{label}, max={max_value}"
        return cutoff, label
    if max_value is not None:
        return float(max_value), f"max={max_value}"
    finite = rms_deviations[np.isfinite(rms_deviations)]
    ref = float(np.median(finite)) if finite.size else np.nan
    spread = float(np.std(finite)) if finite.size else np.nan
    threshold = ref + sigma_clip * spread
    return threshold, f"median+{sigma_clip}σ={threshold:.4g}"


def center_shift_cutoffs(shifts, sigma_clip=2.0, shift_px_max=None):
    """Per-axis shift cutoffs matching :func:`filter_center_shifts`."""
    shifts = np.asarray(shifts, dtype=float)
    sy_mean = float(np.mean(shifts[:, 0]))
    sx_mean = float(np.mean(shifts[:, 1]))
    if shift_px_max is not None:
        half_y = half_x = float(shift_px_max)
        label = f"±{shift_px_max} px"
    else:
        half_y = float(sigma_clip * np.std(shifts[:, 0]))
        half_x = float(sigma_clip * np.std(shifts[:, 1]))
        label = f"{sigma_clip}σ"
    return {
        "sy_mean": sy_mean,
        "sx_mean": sx_mean,
        "sy_lo": sy_mean - half_y,
        "sy_hi": sy_mean + half_y,
        "sx_lo": sx_mean - half_x,
        "sx_hi": sx_mean + half_x,
        "label": label,
    }


def _plot_shift_cutoff_box(ax, cutoffs):
    """Draw per-axis shift cutoffs as red lines on a scatter axes."""
    label = f"cutoff ({cutoffs['label']})"
    ax.axhline(cutoffs["sy_lo"], color="r", ls="--", lw=1, label=label)
    ax.axhline(cutoffs["sy_hi"], color="r", ls="--", lw=1)
    ax.axvline(cutoffs["sx_lo"], color="r", ls="--", lw=1)
    ax.axvline(cutoffs["sx_hi"], color="r", ls="--", lw=1)


def _plot_radial_shift_cutoff(ax, shifts, px_max):
    """Draw radial shift cutoff circle on a scatter axes (preprocess filter)."""
    shifts = np.asarray(shifts, dtype=float)
    mean_y, mean_x = np.mean(shifts[:, 0]), np.mean(shifts[:, 1])
    circle = plt.Circle(
        (mean_x, mean_y),
        px_max,
        fill=False,
        color="r",
        ls="--",
        lw=1,
        label=f"r_max={px_max}",
    )
    ax.add_patch(circle)
    ax.autoscale_view()


def filter_rms(
    data_cube, sigma_clip=2.0, n_iter=3, max_value=None, window=None
):
    """
    Iteratively reject frames with high RMS residual vs the mean of survivors.

    Cutoff logic matches :func:`rms_pass_mask` (rolling window, absolute max,
    or global sigma clip).
    """
    data_cube = np.asarray(data_cube)
    n = data_cube.shape[0]
    if n == 0:
        return np.array([], dtype=bool), np.array([], dtype=float)
    idx = np.ones(n, dtype=bool)
    rms_deviations = np.full(n, np.nan, dtype=float)
    for _ in range(n_iter):
        if not np.any(idx):
            break
        good_frame = np.mean(data_cube[idx], axis=0)
        rms_deviations = np.array(
            [float(np.std(frame - good_frame)) for frame in data_cube], dtype=float
        )
        idx = rms_pass_mask(
            rms_deviations,
            sigma_clip=sigma_clip,
            max_value=max_value,
            window=window,
        )
    cutoff_desc = _rms_cutoff_desc(
        sigma_clip=sigma_clip, max_value=max_value, window=window
    )
    log.info(
        "filter_rms: %s n_iter=%s kept %s/%s frames",
        cutoff_desc,
        n_iter,
        int(np.sum(idx)),
        n,
    )
    return idx, rms_deviations


def filter_rms_from_deviations(
    rms_deviations, sigma_clip=2.0, max_value=None, window=None
):
    """Reapply RMS filter from stored per-frame deviations (no image reload)."""
    rms_deviations = np.asarray(rms_deviations, dtype=float)
    n = rms_deviations.size
    if n == 0:
        return np.array([], dtype=bool)
    pass_mask = rms_pass_mask(
        rms_deviations,
        sigma_clip=sigma_clip,
        max_value=max_value,
        window=window,
    )
    cutoff_desc = _rms_cutoff_desc(
        sigma_clip=sigma_clip, max_value=max_value, window=window
    )
    log.info(
        "filter_rms: %s kept %s/%s frames (from stored deviations)",
        cutoff_desc,
        int(np.sum(pass_mask)),
        n,
    )
    return pass_mask


def _rms_cutoff_desc(*, sigma_clip, max_value, window):
    parts = []
    if window is not None and int(window) > 1:
        parts.append(f"window={int(window)}, sigma_clip={sigma_clip}")
    elif max_value is None:
        parts.append(f"sigma_clip={sigma_clip}")
    if max_value is not None:
        parts.append(f"max_value={max_value}")
    return ", ".join(parts) if parts else f"sigma_clip={sigma_clip}"


def sparkle_metrics_from_frames(frames, speckle_mask):
    """
    Per-frame sparkle sum and Strehl proxy from a centered cube.

    Strehl proxy is ``peak(masked) / sum(masked)``: higher when the satellite
    spots are sharper. Returns ``(intensities, strehl)`` each shape ``(N,)``.
    """
    frames = np.asarray(frames, dtype=float)
    if hasattr(speckle_mask, "shaped"):
        mask = np.asarray(speckle_mask.shaped, dtype=float)
    else:
        mask = np.asarray(speckle_mask, dtype=float)
    if frames.ndim == 2:
        frames = frames[None, ...]
    masked = frames * mask
    intensities = np.sum(masked, axis=(1, 2))
    peaks = np.max(masked, axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        strehl = np.where(intensities > 0, peaks / intensities, np.nan)
    return intensities.astype(float), strehl.astype(float)


def halo_contrast_from_frames(frames, sparkle_intensities, radius_px, width_px):
    """
    Per-frame raw-contrast proxy: halo annulus sum / sparkle sum.

    The annulus is centered on the frame center with mean radius ``radius_px``
    and radial width ``width_px``. Lower values mean less halo relative to the
    satellite-spot flux. Returns an array of shape ``(N,)``.
    """
    frames = np.asarray(frames, dtype=float)
    if frames.ndim == 2:
        frames = frames[None, ...]
    n, ny, nx = frames.shape
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    yy, xx = np.indices((ny, nx))
    r = np.hypot(yy - cy, xx - cx)
    half = max(0.5, float(width_px) / 2.0)
    annulus = (r >= float(radius_px) - half) & (r <= float(radius_px) + half)
    halo = np.sum(frames[:, annulus], axis=1)
    sparkle = np.asarray(sparkle_intensities, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        contrast = np.where(sparkle > 0, halo / sparkle, np.nan)
    return contrast.astype(float)


def filter_sparkle_strehl_values(strehl, sigma_clip=1.5):
    """
    Keep frames whose sparkle Strehl proxy is not low outliers.

    One-sided: reject only below ``median - sigma_clip * (1.4826*MAD)``.
    """
    strehl = np.asarray(strehl, dtype=float)
    n = strehl.size
    if n == 0:
        return np.array([], dtype=bool)
    finite = np.isfinite(strehl)
    pass_mask = np.zeros(n, dtype=bool)
    if not np.any(finite):
        return pass_mask
    med = float(np.median(strehl[finite]))
    mad = float(np.median(np.abs(strehl[finite] - med)))
    spread = 1.4826 * mad if mad > 0 else float(np.std(strehl[finite]))
    lo = med - float(sigma_clip) * spread
    pass_mask[finite] = strehl[finite] >= lo
    log.info(
        "filter_sparkle_strehl: sigma_clip=%s floor=%.4g kept %s/%s frames",
        sigma_clip,
        lo,
        int(np.sum(pass_mask)),
        n,
    )
    return pass_mask


def filter_halo_contrast_values(contrast, sigma_clip=1.5):
    """
    Keep frames whose halo/sparkle contrast is not high outliers.

    One-sided: reject only above ``median + sigma_clip * (1.4826*MAD)``.
    """
    contrast = np.asarray(contrast, dtype=float)
    n = contrast.size
    if n == 0:
        return np.array([], dtype=bool)
    finite = np.isfinite(contrast)
    pass_mask = np.zeros(n, dtype=bool)
    if not np.any(finite):
        return pass_mask
    med = float(np.median(contrast[finite]))
    mad = float(np.median(np.abs(contrast[finite] - med)))
    spread = 1.4826 * mad if mad > 0 else float(np.std(contrast[finite]))
    hi = med + float(sigma_clip) * spread
    pass_mask[finite] = contrast[finite] <= hi
    log.info(
        "filter_halo_contrast: sigma_clip=%s ceiling=%.4g kept %s/%s frames",
        sigma_clip,
        hi,
        int(np.sum(pass_mask)),
        n,
    )
    return pass_mask


def filter_shift_search_edge(shifts, half_px):
    """
    Reject frames whose first-pass |shift_y| or |shift_x| sits at the search edge.

    ``shifts`` are ``(N, 2)`` as ``[y, x]``. Frames with any component whose
    absolute value is ``>= half_px`` fail (the FFT/MFT search saturates there).
    """
    shifts = np.asarray(shifts, dtype=float)
    n = shifts.shape[0] if shifts.ndim == 2 else 0
    if n == 0:
        return np.array([], dtype=bool)
    if half_px is None:
        return np.ones(n, dtype=bool)
    half = float(half_px)
    pass_mask = (
        np.isfinite(shifts[:, 0])
        & np.isfinite(shifts[:, 1])
        & (np.abs(shifts[:, 0]) < half)
        & (np.abs(shifts[:, 1]) < half)
    )
    log.info(
        "filter_shift_search_edge: half_px=%s kept %s/%s frames",
        half,
        int(np.sum(pass_mask)),
        n,
    )
    return pass_mask

#################### plot functions ####################

def plot_generic_timeseries(
    values,
    good_idxs,
    timeseries_list,
    plot_path="",
    plt_title="timeseries",
    plt_name="generic_filter_timeseries.png",
    cutoff_high=None,
    cutoff_low=None,
    cutoff_label=None,
):
    obs_name =  plot_path.split("/")[-2] + " " + plot_path.split("/")[-3]
    values = np.asarray(values, dtype=float)
    g = np.asarray(good_idxs, dtype=int)
    t = _coerce_times_to_datetime64(timeseries_list)
    # plot
    plt.title(f"{plt_title} \n {obs_name}")
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.plot(t, values, "o", label="discarded frames", alpha=0.1, color="gray", markersize=4)
    plt.plot(t[g], values[g], "o",label="good frames", alpha=0.5, markersize=4)
    labeled = False
    for cutoff, ls in ((cutoff_high, "-"), (cutoff_low, "--")):
        if cutoff is None:
            continue
        cutoff_arr = np.asarray(cutoff, dtype=float)
        label = None if labeled else (cutoff_label or "cutoff")
        if cutoff_arr.ndim == 0 or cutoff_arr.size == 1:
            plt.axhline(float(np.ravel(cutoff_arr)[0]), color="r", ls=ls, label=label)
        elif cutoff_arr.size == len(t):
            plt.plot(t, cutoff_arr, color="r", ls=ls, lw=1, label=label)
        else:
            raise ValueError(
                f"cutoff length {cutoff_arr.size} must be 1 or match timeseries ({len(t)})"
            )
        labeled = True
    plt.legend()
    # save
    timeseries_file = os.path.join(plot_path, plt_name) if plot_path else plt_name
    plt.savefig(timeseries_file)
    plt.close()
    log.info("Saved %s timeseries to %s", plt_title, timeseries_file)
    return

def plot_max_filter_timeseries(max_values, good_idxs, timeseries_list, perc=10, plot_path="", plt_name="2_max_filter_timeseries.png"):
    obs_name =  plot_path.split("/")[-2] + " " + plot_path.split("/")[-3]
    # TODO: this is repetative
    max_values = np.asarray(max_values, dtype=float)
    g = np.asarray(good_idxs, dtype=int)
    threshold = np.percentile(max_values, perc)
    t = _coerce_times_to_datetime64(timeseries_list)
    if len(t) != len(max_values):
        raise ValueError(
            f"timeseries_list length {len(t)} must match max_values length {len(max_values)} "
            "(DATE_OBS must be aligned to the same cube indexing)."
        )
    # plot
    plt.title(f"Peak Max filtered timeseries \n {obs_name}")
    plt.xlabel("Time")
    plt.ylabel("Max value")
    plt.plot(t, max_values, "o", label="discarded frames", alpha=0.1, color="gray", markersize=4)
    plt.plot(t[g], max_values[g], "o", label="good frames", alpha=0.5, markersize=4)
    plt.axhline(threshold, label=f"{threshold}, {perc}pct", c="r")
    plt.legend()
    # save
    timeseries_file = os.path.join(plot_path, plt_name) if plot_path else plt_name
    plt.savefig(timeseries_file)
    plt.close()
    log.info("Saved max filter timeseries to %s", timeseries_file)
    return 

def plot_max_filter_hist(max_values, good_idxs, perc=10, plot_path="", plt_name="2_max_filter_hist.png"):
    hist_file = os.path.join(plot_path, plt_name) if plot_path else plt_name
    obs_name =  plot_path.split("/")[-2] + " " + plot_path.split("/")[-3]
    # TODO: fix, a little repetative
    max_values = np.asarray(max_values, dtype=float)
    g = np.asarray(good_idxs, dtype=int)
    threshold = np.percentile(max_values, perc)
    bins = np.histogram(max_values, bins=50)[1]
    # plot
    plt.title(f"Peak Max filtered histogram \n {obs_name}")
    plt.xlabel("Max value")
    plt.ylabel("Count")
    plt.hist(max_values, bins, alpha=0.5)
    plt.hist(max_values[g], bins, alpha=0.5)
    plt.axvline(threshold, label=f"{threshold}, {perc}pct", c="r")
    plt.legend()
    plt.savefig(hist_file)
    plt.close()
    log.info("Saved max filter histogram to %s", hist_file)
    return 

###########################################################################

def plot_shift_filter_timeseries(
    shifts,
    good_idxs,
    timeseries_list,
    px_max=None,
    sigma_clip=None,
    shift_px_max=None,
    plot_path="",
    plt_name="3_shift_filter_timeseries.png",
):
    obs_name =  plot_path.split("/")[-2] + " " + plot_path.split("/")[-3]
    shifts = np.asarray(shifts, dtype=float)
    g = np.asarray(good_idxs, dtype=int)
    t = _coerce_times_to_datetime64(timeseries_list)
    if len(t) != len(shifts):
        raise ValueError(
            f"timeseries_list length {len(t)} must match shifts length {len(shifts)} "
            "(DATE_OBS must be aligned to the same cube indexing)."
        )
    # plot
    plt.title(f"Unstat shifts filtered timeseries \n {obs_name}")
    plt.xlabel("Time")
    plt.ylabel("Shift")
    plt.plot(t, shifts[:, 0], "o", alpha=0.1, color="gray", markersize=4)
    plt.plot(t, shifts[:, 1], "o", alpha=0.1, color="gray", markersize=4)
    plt.plot(t[g], shifts[g, 0], "o", label="y shift", alpha=0.5, markersize=4)
    plt.plot(t[g], shifts[g, 1], "o", label="x shift", alpha=0.5, markersize=4)
    if shift_px_max is not None or sigma_clip is not None:
        cutoffs = center_shift_cutoffs(
            shifts, sigma_clip=sigma_clip or 2.0, shift_px_max=shift_px_max
        )
        plt.axhline(
            cutoffs["sy_lo"],
            color="r",
            ls="--",
            lw=1,
            label=f"y cutoff ({cutoffs['label']})",
        )
        plt.axhline(cutoffs["sy_hi"], color="r", ls="--", lw=1)
        plt.axhline(
            cutoffs["sx_lo"],
            color="r",
            ls=":",
            lw=1,
            label=f"x cutoff ({cutoffs['label']})",
        )
        plt.axhline(cutoffs["sx_hi"], color="r", ls=":", lw=1)
    elif px_max is not None:
        mean_shift = np.mean(shifts, axis=0)
        radial = np.sqrt(
            (shifts[:, 0] - mean_shift[0]) ** 2 + (shifts[:, 1] - mean_shift[1]) ** 2
        )
        plt.plot(
            t,
            radial,
            ".",
            alpha=0.2,
            color="orange",
            label="|shift - mean|",
            markersize=3,
        )
        plt.axhline(px_max, color="r", label=f"r_max={px_max}")
    plt.legend()
    # save
    timeseries_file = os.path.join(plot_path, plt_name) if plot_path else plt_name
    plt.savefig(timeseries_file)
    plt.close()
    log.info("Saved shift filter timeseries to %s", timeseries_file)
    return

def plot_shift_filter_scatter(
    shifts,
    good_idxs,
    px_max=None,
    sigma_clip=None,
    shift_px_max=None,
    plot_path="",
    plt_name="3_shift_filter_scatter.png",
):
    obs_name =  plot_path.split("/")[-2] + " " + plot_path.split("/")[-3]
    # TODO: fix, a little repetative
    shifts = np.asarray(shifts, dtype=float)
    g = np.asarray(good_idxs, dtype=int)
    # plot
    plt.title(f"Peak Max filtered scatter plot \n {obs_name}")
    plt.xlabel("x shift")
    plt.ylabel("y shift")
    plt.scatter(shifts[:, 1], shifts[:, 0], alpha=0.1, color="gray")
    plt.scatter(shifts[g, 1], shifts[g, 0], alpha=0.5, label="good shifts")
    ax = plt.gca()
    if shift_px_max is not None or sigma_clip is not None:
        cutoffs = center_shift_cutoffs(
            shifts, sigma_clip=sigma_clip or 2.0, shift_px_max=shift_px_max
        )
        _plot_shift_cutoff_box(ax, cutoffs)
    elif px_max is not None:
        _plot_radial_shift_cutoff(ax, shifts, px_max)
    plt.legend()
    # save
    scatter_file = os.path.join(plot_path, plt_name) if plot_path else plt_name
    plt.savefig(scatter_file)
    plt.close()
    log.info("Saved shift filter scatter plot to %s", scatter_file)
    return

def plot_recenter_shift_diff(
    pass1_shifts,
    pass2_shifts,
    timeseries_list,
    plot_path="",
    plt_name="2b_recenter_shift_diff.png",
):
    """
    Change in the measured center between the first and second centering passes
    (process steps 2 and 2b). Both shift arrays are ``(N, 2)`` as ``[y, x]``;
    the second-pass shifts are residuals measured on first-pass centered frames.
    """
    obs_name = plot_path.split("/")[-2] + " " + plot_path.split("/")[-3]
    pass1_shifts = np.asarray(pass1_shifts, dtype=float)
    diff = np.asarray(pass2_shifts, dtype=float)
    t = _coerce_times_to_datetime64(timeseries_list)
    if not (len(t) == len(diff) == len(pass1_shifts)):
        raise ValueError(
            f"timeseries_list ({len(t)}), pass1_shifts ({len(pass1_shifts)}) and "
            f"pass2_shifts ({len(diff)}) must have the same length"
        )
    med = np.median(diff, axis=0)
    std = np.std(diff, axis=0)
    radial = np.hypot(diff[:, 0], diff[:, 1])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    ax.plot(t, diff[:, 0], "o", alpha=0.5, markersize=4,
            label=f"dy: median {med[0]:.3f}, std {std[0]:.3f}")
    ax.plot(t, diff[:, 1], "o", alpha=0.5, markersize=4,
            label=f"dx: median {med[1]:.3f}, std {std[1]:.3f}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Time")
    ax.set_ylabel("Pass 2 - pass 1 shift [px]")
    ax.set_title("Shift difference timeseries")
    ax.legend()

    ax = axes[1]
    ax.scatter(diff[:, 1], diff[:, 0], alpha=0.3, s=10)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(0, color="k", lw=0.8)
    ax.plot(med[1], med[0], "r+", markersize=12, label="median")
    ax.set_xlabel("dx [px]")
    ax.set_ylabel("dy [px]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Shift difference, median |d| {np.median(radial):.3f} px")
    ax.legend()

    ax = axes[2]
    ax.scatter(pass1_shifts[:, 0], diff[:, 0], alpha=0.3, s=10, label="y")
    ax.scatter(pass1_shifts[:, 1], diff[:, 1], alpha=0.3, s=10, label="x")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Pass 1 shift [px]")
    ax.set_ylabel("Pass 2 - pass 1 shift [px]")
    ax.set_title("Shift difference vs pass 1 shift")
    ax.legend()

    fig.suptitle(f"Centering pass 1 vs pass 2\n{obs_name}")
    fig.tight_layout()
    out = os.path.join(plot_path, plt_name) if plot_path else plt_name
    fig.savefig(out)
    plt.close(fig)
    log.info("Saved recenter shift difference plot to %s", out)
    return

def plot_reference_and_mask(
    reference_image,
    mask_image,
    plot_path="",
    plt_name="1_reference_mask.png",
):
    """Side-by-side reference image and sparkle mask (process step 1)."""
    ny, nx = reference_image.shape
    x0, y0 = nx / 2, ny / 2

    obs_name = plot_path.split("/")[-2] + " " + plot_path.split("/")[-3]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(mask_image, origin="lower", cmap="gray")
    axes[0].set_title("Sparkle mask")
    axes[0].axis("off")
    axes[1].imshow(reference_image, origin="lower", cmap="gray")
    axes[1].axvline(x0, color="cyan", lw=0.8, ls=":")
    axes[1].axhline(y0, color="cyan", lw=0.8, ls=":")
    axes[1].set_title("Reference image masked")
    axes[1].axis("off")
    fig.suptitle(f"Process reference and mask\n{obs_name}")
    fig.tight_layout()
    out = os.path.join(plot_path, plt_name) if plot_path else plt_name
    fig.savefig(out)
    plt.close(fig)
    log.info("Saved reference/mask plot to %s", out)