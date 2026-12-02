import argparse
import ast
import logging
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy
import scipy.signal
from astropy.io import fits
from scipy import ndimage
from hcipy import *
from tqdm import tqdm

from tools4magaox.constants import *
try:
    from . import filereads as fr
    from . import center_spark as cs
    from . import filtering as fl
except ImportError:
    import filereads as fr
    import center_spark as cs
    import filtering as fl

log = logging.getLogger(__name__)

PROCESS_CONFIG_SNAPSHOT_NAME = "process_config.txt"
PROCESS_LOG_NAME = "process.log"
FILE_TABLE_NAME = "file_table.txt"
FILE_TABLE_OUTPUT_NAME = "file_table_output.txt"
REFERENCE_IMAGE_NAME = "reference_sparkles.fits"
RPS_REFERENCE_IMAGE_NAME = "reference_sparkles_rps.fits"
MASKED_REFERENCE_IMAGE_NAME = "reference_sparkles_masked.fits"
CENTERED_CUBE_NAME = "average_image.fits"
MASK_IMAGE_NAME = "mask.fits"
CENTERED_FRAMES_DIR = "centered"

########################################################
######################### Main #########################
########################################################

def process_main(run_params):
    """
    Run the coronagraphic processing pipeline for one ``data_dir`` / ``camera`` pair.

    Parameters
    ----------
    run_params : dict
        Built with :func:`build_process_run_params`. Must include ``redu_dir``,
        ``data_dir``, and ``camera``. If ``config_source_path`` is set, a copy of the
        config is saved in ``redu_dir`` as ``process_config.txt``.
    """
    redu_dir = run_params["redu_dir"]
    data_dir = run_params["data_dir"]
    camera = run_params["camera"]

    os.makedirs(redu_dir, exist_ok=True)
    _configure_process_logging(redu_dir)
    _copy_process_config_to_redu(run_params.get("config_source_path"), redu_dir)

    log.info("=> Processing %s %s (redu_dir=%s)", data_dir, camera, redu_dir)

    # STEP 0
    file_table_static, file_table_output = s0_create_filetable(run_params)
    # STEP 1
    masked_reference_image, mask_image = s1_create_reference(run_params)
    # STEP 2
    file_table_output = s2_image_center(
        run_params, file_table_static, file_table_output, masked_reference_image, mask_image
    )
    # STEP 3
    frames_rewritten = s3_save_centered_images(run_params, file_table_static, file_table_output)
    # STEP 2b - second-pass centering on centered frames, with radial profile subtraction
    file_table_output = s2b_recenter(
        run_params, file_table_static, file_table_output, masked_reference_image, mask_image,
        frames_rewritten=frames_rewritten,
    )
    # OPTIONAL STEP 3b
    s3b_save_first_centered_cube(run_params, file_table_static, file_table_output)
    # STEP 4
    file_table_output = s4_save_statistics(
        run_params, file_table_static, file_table_output, mask_image
    )
    # OPTIONAL STEP 4b
    s4b_save_filtered_centered_cube(run_params, file_table_static, file_table_output)
    return True

# STEP 0 - File tables
def s0_create_filetable(run_params):
    """
    Load or build the static process file table and the process output manifest.

    Returns
    -------
    tuple[Table, Table]
        ``(file_table_static, file_table_output)`` where the static table contains one
        row per science file with telemetry plus ``masterdark_path``. The output table
        has one row per file with ``pass_majority_config``, shift columns, process
        filter metrics, and ``used_in_reduction``.

    Reads from ``run_params``: ``redu_dir``, ``obs_path``, ``data_dir``, ``camera``,
    ``max_files``, ``redu_path``, ``force_rerun``, ``masterdark_dir``.
    """
    log.info("0. Finding file tables")
    redu_dir = run_params["redu_dir"]
    obs_path = run_params["obs_path"]
    data_dir = run_params["data_dir"]
    camera = run_params["camera"]
    max_files = run_params["max_files"]
    redu_path = run_params["redu_path"]
    force_rerun = run_params["force_rerun"]
    masterdark_dir = run_params.get("masterdark_dir")

    static_path = os.path.join(redu_dir, FILE_TABLE_NAME)
    output_path = os.path.join(redu_dir, FILE_TABLE_OUTPUT_NAME)

    if (not force_rerun and os.path.isfile(static_path) and os.path.isfile(output_path)):
        log.info("=> LOADING FILE TABLES")
        file_table_static = fr.read_redu_table(static_path)
        file_table_output = fr.read_redu_table(output_path)
        file_table_output = fr.prune_process_output_table(file_table_output)
    else:
        log.info("=> CREATING FILE TABLES")
        # find all files, error if none found
        data_files = fr.find_camera_files(obs_path, data_dir, camera, max_files)
        if len(data_files) == 0:
            raise ValueError(f"No files found for {data_dir} {camera}")
        # collect telemetry from all files
        file_table_telemetry = fr.fits_telemetry_table(data_files, camera)
        dark_search_dir = fr.resolve_masterdark_search_dir(redu_path, masterdark_dir)
        file_table_with_darks = fr.attach_masterdarks(
            file_table_telemetry, dark_search_dir, camera
        )
        file_table_full = fr.pick_majority_config(file_table_with_darks)
        file_table_static = fr.file_table_static_from_full(file_table_full)
        file_table_output = fr.init_file_table_output(file_table_full)
        # save both tables
        fr.write_redu_table(file_table_static, static_path)
        fr.write_redu_table(fr.prune_process_output_table(file_table_output), output_path)
    return file_table_static, file_table_output

# STEP 1 - Reference Image
def s1_create_reference(run_params):
    '''
    Take the unsat, and subtract the unsat nospark if available, radial-profile
    subtract it, then mask the sparkles.
    Save full reference image, RPS reference image, masked reference image, and mask image.
    '''
    # load needed parameters
    log.info("1. Making reference image")
    redu_dir = run_params["redu_dir"]
    redu_path = run_params["redu_path"]
    force_rerun = run_params["force_rerun"]
    save_plot = _process_plot_enabled(run_params, "plot_reference")
    unsats_dir = run_params["unsats_dir"]
    unsats_nospark_dir = run_params["unsats_nospark_dir"]
    camera = run_params["camera"]
    spark_ang = run_params["spark_ang"]
    spark_sep = run_params["spark_sep"]
    wavelength = run_params["wavelength"]
    # create paths
    reference_image_path = os.path.join(redu_dir, REFERENCE_IMAGE_NAME)
    rps_reference_image_path = os.path.join(redu_dir, RPS_REFERENCE_IMAGE_NAME)
    masked_reference_image_path = os.path.join(redu_dir, MASKED_REFERENCE_IMAGE_NAME)
    mask_image_path = os.path.join(redu_dir, MASK_IMAGE_NAME)
    unsats_path = os.path.join(redu_path, unsats_dir, camera)
    unsats_nospark_path = os.path.join(redu_path, unsats_nospark_dir, camera)

    # Runs from before RPS have no RPS reference; their masked reference is not RPS'd.
    if (
        not force_rerun
        and os.path.isfile(masked_reference_image_path)
        and os.path.isfile(rps_reference_image_path)
    ):
        log.info("=> LOADING REF IMAGE")
        masked_reference_image = fr._load_fits_primary_float32(masked_reference_image_path)
        mask_image = fr._load_fits_primary_float32(mask_image_path)
        # Backward compatibility: older runs may have saved the mask as a 1D
        # flattened array. Reshape it to 2D so downstream broadcasting works.
        if getattr(mask_image, "ndim", 0) == 1:
            target_shape = masked_reference_image.shape
            if int(np.prod(target_shape)) == int(mask_image.size):
                mask_image = np.asarray(mask_image, dtype=np.float32).reshape(target_shape)
            else:
                raise ValueError(
                    f"Loaded mask is 1D (len={mask_image.size}) but cannot reshape to "
                    f"masked_reference_image shape {target_shape}"
                )
    else:
        log.info("=> CREATING REF IMAGE")
        # check to see if average image has been made already
        reference_image = create_reference_image(unsats_path, unsats_nospark_path)
        rps_reference_image = cs.radial_profile_subtract(
            reference_image, stat=run_params["rps_stat"]
        )
        mask_field = cs.make_sparkle_mask(
            spark_ang, spark_sep, reference_image, wavelength=wavelength
        )
        # Persist mask as a plain 2D array for downstream compatibility.
        mask_image = (
            np.asarray(mask_field.shaped, dtype=np.float32)
            if hasattr(mask_field, "shaped")
            else np.asarray(mask_field, dtype=np.float32)
        )
        masked_reference_image = rps_reference_image * mask_image
        # save the reduced images
        fr._save_fits_primary_float32(reference_image, reference_image_path)
        fr._save_fits_primary_float32(rps_reference_image, rps_reference_image_path)
        fr._save_fits_primary_float32(mask_image, mask_image_path)
        fr._save_fits_primary_float32(masked_reference_image, masked_reference_image_path)
        if save_plot:
            fl.plot_reference_and_mask(masked_reference_image, mask_image, plot_path=redu_dir)

    return masked_reference_image, mask_image


# STEP 2 - Dark subtract and center
def s2_image_center(run_params, file_table_static, file_table_output, masked_reference_image, mask_image):
    '''
    Dark subtract, optionally coadd stacks, and find image centers.
    Writes ``shift_x``, ``shift_y``, and ``center_stack_id`` into the output table.
    '''
    log.info("2. Finding image centers")
    # load needed parameters
    redu_dir = run_params["redu_dir"]
    force_rerun = run_params["force_rerun"]
    # get the paths for the different files: 
    mask_image_path = os.path.join(redu_dir, MASK_IMAGE_NAME)
    reference_image_path = os.path.join(redu_dir, REFERENCE_IMAGE_NAME)
    output_path = os.path.join(redu_dir, FILE_TABLE_OUTPUT_NAME)

    if not force_rerun and _centering_complete(file_table_output):
        log.info("=> NO ACTION NEEDED, CENTERS ALREADY FOUND")
        return file_table_output
    
    log.info("=> FINDING IMAGE CENTERS")
    grid = cs.make_camsci_grid(masked_reference_image)
    mask = Field(np.asarray(mask_image, dtype=float).ravel(), grid)
    
    # centering function
    # TODO: should be able to start halfway if interrupted
    file_table_output = center_pool(
        file_table_static,
        file_table_output,
        masked_reference_image,
        mask,
        grid,
        run_params,
        max_files=-1,
        chunk_size=run_params.get("chunk_size", 100),
    )

    fr.write_redu_table(fr.prune_process_output_table(file_table_output), output_path)
    return file_table_output

# STEP 3 - shift and save centered frames
def s3_save_centered_images(run_params, file_table_static, file_table_output):
    """
    Dark-subtract, apply registration shifts, and write one FITS per frame under
    ``{redu_dir}/centered/``. Skips when outputs already exist unless
    ``force_rerun`` is set.

    Returns True when the centered frames were (re)written, which means any
    previous second-pass correction is no longer applied to them.
    """
    log.info("3. Saving centered frames")
    redu_dir = run_params["redu_dir"]
    force_rerun = run_params["force_rerun"]
    n_workers = run_params.get("n_workers")

    jobs = _centered_frame_jobs(file_table_static, file_table_output, run_params)
    if not jobs:
        log.warning("3. No frames with finite shifts to save")
        return False

    out_dir = os.path.join(redu_dir, CENTERED_FRAMES_DIR)
    if not force_rerun and _centered_frames_complete(jobs):
        log.info("=> CENTERED FRAMES EXIST, SKIPPING")
        return False

    log.info("3. Saving %s centered frames to %s", len(jobs), out_dir)
    save_centered_images_parallel(jobs, n_workers=n_workers)
    log.info("=> SAVED %s centered frames", len(jobs))
    return True


def s2b_recenter(
    run_params, file_table_static, file_table_output, masked_reference_image, mask_image,
    frames_rewritten=False,
):
    """
    Second registration pass on frames already in ``centered/``.

    The first pass registers raw frames without radial profile subtraction, since
    the star position is not yet known. Here the star sits at the frame center, so
    each frame is radial-profile subtracted about that center before registering.

    Estimates residual shifts, writes ``recenter_shift_x`` / ``recenter_shift_y``,
    and overwrites the centered FITS files with the additional correction applied.
    Reruns whenever step 3 rewrote the centered frames.
    """
    log.info("2b. Second-pass centering on centered frames")
    redu_dir = run_params["redu_dir"]
    force_rerun = run_params["force_rerun"]
    output_path = os.path.join(redu_dir, FILE_TABLE_OUTPUT_NAME)
    file_table_output = fr.prune_process_output_table(file_table_output)

    jobs = _centered_frame_jobs(file_table_static, file_table_output, run_params)
    if not jobs:
        log.warning("2b. No first-pass centered frames available for recentering")
        return file_table_output
    if not _centered_frames_complete(jobs):
        log.warning("2b. Centered FITS files missing; complete step 3 before recentering")
        return file_table_output

    if not force_rerun and not frames_rewritten and _recenter_complete(file_table_output):
        log.info("=> RECENTERING ALREADY DONE, SKIPPING")
        _save_recenter_plot(run_params, file_table_static, file_table_output)
        return file_table_output

    log.info("=> FINDING RESIDUAL IMAGE CENTERS")
    grid = cs.make_camsci_grid(masked_reference_image)
    mask = Field(np.asarray(mask_image, dtype=float).ravel(), grid)
    recenter_params = dict(run_params)
    recenter_params["center_from_centered"] = True

    file_table_output = center_pool(
        file_table_static,
        file_table_output,
        masked_reference_image,
        mask,
        grid,
        recenter_params,
        max_files=-1,
        chunk_size=run_params.get("chunk_size", 100),
        shift_cols=("recenter_shift_y", "recenter_shift_x"),
    )

    recenter_jobs = _recenter_apply_jobs(file_table_static, file_table_output, run_params)
    if recenter_jobs:
        log.info("2b. Applying residual shifts to %s centered frames", len(recenter_jobs))
        save_centered_images_parallel(recenter_jobs, n_workers=run_params.get("n_workers"))

    fr.write_redu_table(fr.prune_process_output_table(file_table_output), output_path)
    _save_recenter_plot(run_params, file_table_static, file_table_output)
    return file_table_output


def _save_recenter_plot(run_params, file_table_static, file_table_output):
    """Plot the shift difference between centering passes when ``plot_recenter`` is on."""
    if not _process_plot_enabled(run_params, "plot_recenter"):
        return
    maj = np.asarray(file_table_output["pass_majority_config"], dtype=int) == 1
    pass1 = np.column_stack([
        np.asarray(file_table_output["shift_y"], dtype=float),
        np.asarray(file_table_output["shift_x"], dtype=float),
    ])
    pass2 = np.column_stack([
        np.asarray(file_table_output["recenter_shift_y"], dtype=float),
        np.asarray(file_table_output["recenter_shift_x"], dtype=float),
    ])
    rows = maj & np.all(np.isfinite(pass1), axis=1) & np.all(np.isfinite(pass2), axis=1)
    if not np.any(rows):
        log.warning("2b. No frames with both centering passes; skipping recenter plot")
        return
    fl.plot_recenter_shift_diff(
        pass1[rows],
        pass2[rows],
        file_table_static["DATE_OBS"][rows],
        plot_path=run_params["redu_dir"],
    )


def s3b_save_first_centered_cube(run_params, file_table_static, file_table_output):
    """
    Optional: write a FITS cube of the first N centered frames.

    Controlled by config key ``save_centered_cube_first_n``. When set to a
    positive integer, this loads the first N rows (in table order) that have
    finite shifts and an existing centered FITS file under ``centered/``, and
    writes a stacked cube to ``{redu_dir}/centered_firstN_cube.fits``.

    This is primarily for quick-look / debugging and is independent of step-4
    filtering (``used_in_reduction`` is not yet computed at this point).
    """
    n_first = run_params.get("save_centered_cube_first_n")
    if n_first is None:
        return
    n_first = int(n_first)
    if n_first <= 0:
        return

    redu_dir = run_params["redu_dir"]
    force_rerun = run_params["force_rerun"]
    out_path = os.path.join(redu_dir, f"centered_first{n_first}_cube.fits")
    if not force_rerun and os.path.isfile(out_path):
        log.info("3b. Centered cube exists, skipping (%s)", out_path)
        return

    row_idxs = _process_filter_row_idxs(file_table_static, file_table_output, run_params)
    if len(row_idxs) == 0:
        log.warning("3b. No centered frames available to cube")
        return

    use = row_idxs[: min(n_first, len(row_idxs))]
    log.info("3b. Saving first %s centered frames as cube: %s", len(use), out_path)
    cube = _load_centered_chunk(file_table_static, use, run_params)
    fits.PrimaryHDU(data=np.asarray(cube, dtype=np.float32)).writeto(out_path, overwrite=True)

# STEP 4 - filtering the new files - save plots, update the table
def s4_save_statistics(run_params, file_table_static, file_table_output, mask_image):
    """
    Apply process filters to centered frames.

    Metrics: sparkle intensity and Strehl proxy, halo/sparkle contrast, RMS
    deviation, and optionally max-point radius. Frames must pass the enabled
    filters (shift, search-edge, intensity, Strehl, halo, rolling RMS) to set
    ``used_in_reduction = 1``.

    With ``force_rerun``, reload images and recompute filter metrics in the table.
    With ``rerun_filtering`` only, reapply pass/fail using stored metrics and
    current sigma cutoffs (updates ``used_in_reduction`` only).
    """
    log.info("4. Applying process filters")
    redu_dir = run_params["redu_dir"]
    rerun_filtering = run_params.get("rerun_filtering", False)
    force_rerun = run_params["force_rerun"]
    output_path = os.path.join(redu_dir, FILE_TABLE_OUTPUT_NAME)

    file_table_output = fr.prune_process_output_table(file_table_output)

    row_idxs = _process_filter_row_idxs(file_table_static, file_table_output, run_params)
    if len(row_idxs) == 0:
        log.warning("4. No centered frames available for filtering")
        return file_table_output

    metrics_ready = _process_filter_metrics_complete(file_table_output, row_idxs)

    if not force_rerun and not rerun_filtering and metrics_ready:
        log.info("=> PROCESS FILTERS ALREADY APPLIED, SKIPPING")
        return file_table_output

    if force_rerun:
        log.info("=> RECOMPUTING FILTER METRICS (force_rerun)")
        file_table_output, filter_results = _compute_process_filter_metrics(
            run_params, file_table_static, file_table_output, mask_image, row_idxs
        )
    elif rerun_filtering:
        if not metrics_ready:
            log.warning(
                "4. Filter metrics missing in table; set force_rerun=True to compute from files"
            )
            return file_table_output
        log.info("=> REAPPLYING FILTERS FROM STORED METRICS (rerun_filtering)")
        file_table_output, filter_results = _reapply_process_filters(
            file_table_output, row_idxs, run_params
        )
    else:
        log.info("=> COMPUTING FILTER METRICS (first run)")
        file_table_output, filter_results = _compute_process_filter_metrics(
            run_params, file_table_static, file_table_output, mask_image, row_idxs
        )

    n = len(row_idxs)
    used = filter_results["used"]
    log.info(
        "4. used_in_reduction: %s/%s frames",
        int(np.sum(used)),
        n,
    )

    _save_process_filter_plots(
        run_params, file_table_static, row_idxs, redu_dir, filter_results
    )

    fr.write_redu_table(fr.prune_process_output_table(file_table_output), output_path)
    return file_table_output


def _halo_radius_px(run_params):
    """Halo annulus radius in pixels (config override, else ``spark_sep`` lambda/D)."""
    if run_params.get("halo_radius_px") is not None:
        return float(run_params["halo_radius_px"])
    spark_sep = run_params.get("spark_sep")
    wavelength = run_params.get("wavelength")
    if spark_sep is None or wavelength is None:
        raise ValueError(
            "halo_radius_px unset and cannot derive from spark_sep/wavelength"
        )
    lam_d_px = float(wavelength) / 6.5 * RAD_TO_AS / CS_PLATESCALE
    return float(spark_sep) * lam_d_px


def _compute_process_filter_metrics(
    run_params, file_table_static, file_table_output, mask_image, row_idxs
):
    """Load centered/raw frames and populate filter metric columns."""
    chunk_size = run_params.get("chunk_size", 100)
    speckle_mask = _mask_as_2d(mask_image)
    n = len(row_idxs)

    # Optional legacy diagnostic: brightest-pixel radius in the raw frame.
    if run_params.get("filter_max_point", False) or run_params.get(
        "compute_max_point_radius", False
    ):
        peak_idxs = _collect_peak_idxs_chunked(
            file_table_static, row_idxs, run_params, chunk_size
        )
        _, radius = fl.filter_max_point_from_peak_idxs(
            peak_idxs, sigma_clip=run_params.get("max_point_sigma_clip", 2.0)
        )
        file_table_output["max_point_radius"][row_idxs] = radius
    else:
        radius = np.full(n, np.nan, dtype=float)

    halo_radius = _halo_radius_px(run_params)
    halo_width = float(run_params.get("halo_width_px", 5.0))
    intensities, strehl, halo = _collect_sparkle_halo_metrics_chunked(
        file_table_static,
        row_idxs,
        run_params,
        speckle_mask,
        halo_radius,
        halo_width,
        chunk_size,
    )
    file_table_output["speckle_intensity"][row_idxs] = intensities
    file_table_output["sparkle_strehl"][row_idxs] = strehl
    file_table_output["halo_contrast"][row_idxs] = halo

    _, rms_dev = _filter_rms_chunked(
        file_table_static,
        row_idxs,
        run_params,
        sigma_clip=run_params.get("rms_sigma_clip", 2.0),
        max_value=run_params.get("rms_max"),
        window=run_params.get("rms_window"),
        n_iter=run_params.get("rms_iterations", 3),
        chunk_size=chunk_size,
    )
    file_table_output["rms_deviation"][row_idxs] = rms_dev

    file_table_output, filter_results = _reapply_process_filters(
        file_table_output, row_idxs, run_params
    )
    filter_results["radius"] = radius
    filter_results["intensities"] = intensities
    filter_results["sparkle_strehl"] = strehl
    filter_results["halo_contrast"] = halo
    filter_results["rms_dev"] = rms_dev
    return file_table_output, filter_results


def _reapply_process_filters(file_table_output, row_idxs, run_params):
    """Apply filter pass/fail from metrics already in the output table."""
    n = len(row_idxs)
    radius = np.asarray(file_table_output["max_point_radius"][row_idxs], dtype=float)
    intensities = np.asarray(file_table_output["speckle_intensity"][row_idxs], dtype=float)
    strehl = np.asarray(file_table_output["sparkle_strehl"][row_idxs], dtype=float)
    halo = np.asarray(file_table_output["halo_contrast"][row_idxs], dtype=float)
    rms_dev = np.asarray(file_table_output["rms_deviation"][row_idxs], dtype=float)
    shifts = _shifts_for_row_idxs(file_table_output, row_idxs)
    # First-pass shifts alone: the search-window edge check applies to the raw
    # registration, before the second-pass residual is added.
    pass1_shifts = np.column_stack([
        np.asarray(file_table_output["shift_y"][row_idxs], dtype=float),
        np.asarray(file_table_output["shift_x"][row_idxs], dtype=float),
    ])

    if run_params.get("filter_max_point", False):
        pass_mp = fl.filter_max_point_from_radii(
            radius, sigma_clip=run_params.get("max_point_sigma_clip", 2.0)
        )
    else:
        pass_mp = np.ones(n, dtype=bool)

    pass_cs = fl.filter_center_shifts(
        shifts,
        sigma_clip=run_params.get("shift_sigma_clip", 2.0),
        px_max=run_params.get("shift_px_max"),
    )
    pass_edge = fl.filter_shift_search_edge(
        pass1_shifts, run_params.get("shift_search_half_px")
    )
    if run_params.get("filter_speckle_intensity", True):
        pass_si, _ = fl.filter_speckle_intensity_values(
            intensities,
            sigma_clip=run_params.get("speckle_intensity_sigma_clip", 2.0),
        )
    else:
        pass_si = np.ones(n, dtype=bool)

    if run_params.get("filter_sparkle_strehl", True):
        pass_strehl = fl.filter_sparkle_strehl_values(
            strehl, sigma_clip=run_params.get("sparkle_strehl_sigma_clip", 1.5)
        )
    else:
        pass_strehl = np.ones(n, dtype=bool)

    if run_params.get("filter_halo_contrast", True):
        pass_halo = fl.filter_halo_contrast_values(
            halo, sigma_clip=run_params.get("halo_contrast_sigma_clip", 1.5)
        )
    else:
        pass_halo = np.ones(n, dtype=bool)

    pass_rms = fl.filter_rms_from_deviations(
        rms_dev,
        sigma_clip=run_params.get("rms_sigma_clip", 2.0),
        max_value=run_params.get("rms_max"),
        window=run_params.get("rms_window"),
    )

    used = (
        pass_mp
        & pass_cs
        & pass_edge
        & pass_si
        & pass_strehl
        & pass_halo
        & pass_rms
    )
    file_table_output["used_in_reduction"][row_idxs] = used.astype(int)

    return file_table_output, {
        "pass_mp": pass_mp,
        "pass_cs": pass_cs,
        "pass_edge": pass_edge,
        "pass_si": pass_si,
        "pass_strehl": pass_strehl,
        "pass_halo": pass_halo,
        "pass_rms": pass_rms,
        "used": used,
        "radius": radius,
        "shifts": shifts,
        "pass1_shifts": pass1_shifts,
        "intensities": intensities,
        "sparkle_strehl": strehl,
        "halo_contrast": halo,
        "rms_dev": rms_dev,
    }


def _save_process_filter_plots(run_params, file_table_static, row_idxs, redu_dir, results):
    """Write step-4 filter diagnostic plots when enabled in config."""
    td_list = file_table_static["DATE_OBS"][row_idxs]
    if run_params.get("filter_max_point", False) and _process_plot_enabled(
        run_params, "plot_max_point"
    ):
        fl.plot_generic_timeseries(
            results["radius"],
            np.where(results["pass_mp"])[0],
            td_list,
            plot_path=redu_dir,
            plt_title="Max point radius filter",
            plt_name="4_max_point_filter_timeseries.png",
        )
    if _process_plot_enabled(run_params, "plot_center_shift"):
        fl.plot_shift_filter_timeseries(
            results["shifts"],
            np.where(results["pass_cs"] & results["pass_edge"])[0],
            td_list,
            sigma_clip=run_params.get("shift_sigma_clip", 2.0),
            shift_px_max=run_params.get("shift_px_max"),
            plot_path=redu_dir,
            plt_name="4_shift_filter_timeseries.png",
        )
        fl.plot_shift_filter_scatter(
            results["shifts"],
            np.where(results["pass_cs"] & results["pass_edge"])[0],
            sigma_clip=run_params.get("shift_sigma_clip", 2.0),
            shift_px_max=run_params.get("shift_px_max"),
            plot_path=redu_dir,
            plt_name="4_shift_filter_scatter.png",
        )
    if run_params.get("filter_speckle_intensity", True) and _process_plot_enabled(
        run_params, "plot_speckle_intensity"
    ):
        fl.plot_generic_timeseries(
            results["intensities"],
            np.where(results["pass_si"])[0],
            td_list,
            plot_path=redu_dir,
            plt_title="Speckle intensity filter",
            plt_name="4_speckle_intensity_filter_timeseries.png",
        )
    if run_params.get("filter_sparkle_strehl", True) and _process_plot_enabled(
        run_params, "plot_sparkle_strehl"
    ):
        fl.plot_generic_timeseries(
            results["sparkle_strehl"],
            np.where(results["pass_strehl"])[0],
            td_list,
            plot_path=redu_dir,
            plt_title="Sparkle Strehl filter",
            plt_name="4_sparkle_strehl_filter_timeseries.png",
        )
    if run_params.get("filter_halo_contrast", True) and _process_plot_enabled(
        run_params, "plot_halo_contrast"
    ):
        fl.plot_generic_timeseries(
            results["halo_contrast"],
            np.where(results["pass_halo"])[0],
            td_list,
            plot_path=redu_dir,
            plt_title="Halo contrast filter",
            plt_name="4_halo_contrast_filter_timeseries.png",
        )
    if _process_plot_enabled(run_params, "plot_rms"):
        rms_cutoff, rms_cutoff_label = fl.rms_cutoff_threshold(
            results["rms_dev"],
            sigma_clip=run_params.get("rms_sigma_clip", 2.0),
            max_value=run_params.get("rms_max"),
            window=run_params.get("rms_window"),
        )
        fl.plot_generic_timeseries(
            results["rms_dev"],
            np.where(results["pass_rms"])[0],
            td_list,
            plot_path=redu_dir,
            plt_title="RMS deviation filter",
            plt_name="4_rms_filter_timeseries.png",
            cutoff_high=rms_cutoff,
            cutoff_label=rms_cutoff_label,
        )


def s4b_save_filtered_centered_cube(run_params, file_table_static, file_table_output):
    """
    Optional: write a FITS cube of the first N *kept* centered frames.

    Controlled by config key ``save_filtered_centered_cube_first_n``. When set to a
    positive integer, this selects the first N rows (in table order) with
    ``used_in_reduction == 1`` and an existing centered FITS file under
    ``{redu_dir}/centered/``. It writes the stacked cube to
    ``{redu_dir}/centered_kept_firstN_cube.fits``.

    This runs after step 4 so it respects the filter decisions.
    """
    n_first = run_params.get("save_filtered_centered_cube_first_n")
    if n_first is None:
        return
    n_first = int(n_first)
    if n_first <= 0:
        return

    redu_dir = run_params["redu_dir"]
    force_rerun = run_params["force_rerun"]
    out_path = os.path.join(redu_dir, f"centered_kept_first{n_first}_cube.fits")
    if not force_rerun and os.path.isfile(out_path):
        log.info("4b. Filtered centered cube exists, skipping (%s)", out_path)
        return

    # Use the same criteria as step 4 for centered-file existence, plus the final keep flag.
    row_idxs = _process_filter_row_idxs(file_table_static, file_table_output, run_params)
    if len(row_idxs) == 0:
        log.warning("4b. No centered frames available to cube")
        return

    used = np.asarray(file_table_output["used_in_reduction"][row_idxs], dtype=int) == 1
    kept_rows = row_idxs[used]
    if len(kept_rows) == 0:
        log.warning("4b. No kept frames (used_in_reduction=1); not writing cube")
        return

    use = kept_rows[: min(n_first, len(kept_rows))]
    log.info(
        "4b. Saving first %s kept centered frames as cube: %s",
        len(use),
        out_path,
    )
    cube = _load_centered_chunk(file_table_static, use, run_params)
    fits.PrimaryHDU(data=np.asarray(cube, dtype=np.float32)).writeto(out_path, overwrite=True)

    
########################################################
################### Helper functions ###################
########################################################


################### STEP 1 ###################

def create_reference_image(unsats_dir, unsats_nospark_dir):
    '''
    Create a reference image from the unsats and unsats_nospark directories
    '''
    unsats_image_path = os.path.join(unsats_dir, CENTERED_CUBE_NAME)
    unsats_nospark_image_path = os.path.join(unsats_nospark_dir, CENTERED_CUBE_NAME)
    # if we have both unsats and unsats_nospark, subtract the nospark from the unsats
    if os.path.isfile(unsats_image_path) and os.path.isfile(unsats_nospark_image_path):
        unsats = fr._load_fits_primary_float32(unsats_image_path)
        unsats_nospark = fr._load_fits_primary_float32(unsats_nospark_image_path)
        # TODO: do I need to normalize before subtracting
        reference_image = unsats - unsats_nospark
    # if we only have unsats, use that
    elif os.path.isfile(unsats_image_path):
        reference_image = fr._load_fits_primary_float32(unsats_image_path)
    # if we don't have any files, error
    else:
        raise ValueError(f"No unsats or unsats_nospark files found in {unsats_image_path} and {unsats_nospark_image_path}")
    # normalize the reference image
    reference_image = reference_image / np.mean(reference_image)
    return reference_image

################### STEP 2 ###################

def center_pool(
    file_table,
    file_table_output,
    ref_image,
    mask,
    grid,
    params,
    max_files=-1,
    chunk_size=100,
    shift_cols=("shift_y", "shift_x"),
):
    """
    Find registration shifts in stacks of ``center_coadd_n`` frames (mean coadd
    before FFT registration when ``center_coadd_n`` > 1).
    """
    file_table_total = fr.ephemeral_file_table_with_to_use(file_table, file_table_output)
    all_idxs = np.arange(len(file_table_total))
    used_idxs = all_idxs[file_table_total["to_use"] == 1]
    no_files = len(used_idxs)
    if max_files == -1:
        max_files = no_files
    elif max_files > no_files:
        max_files = no_files
    used_idxs = used_idxs[:max_files]

    coadd_n = max(1, int(params.get("center_coadd_n", 1)))
    pass_label = "2b" if shift_cols != ("shift_y", "shift_x") else "2"
    stacks = _stack_row_indices(used_idxs, coadd_n)
    log.info(
        "%s. Centering %s frames in %s stacks (center_coadd_n=%s)",
        pass_label,
        len(used_idxs),
        len(stacks),
        coadd_n,
    )

    stack_i = 0
    while stack_i < len(stacks):
        batch = []
        frame_count = 0
        while stack_i < len(stacks):
            stack_rows = stacks[stack_i]
            n_frames = len(stack_rows)
            if batch and frame_count + n_frames > chunk_size:
                break
            batch.append((stack_i, stack_rows))
            frame_count += n_frames
            stack_i += 1
        for stack_id, stack_rows in batch:
            shifts = center_stack(file_table, stack_rows, ref_image, mask, grid, params)
            file_table_output = fr.update_file_table_output(
                file_table_output,
                stack_rows,
                shifts,
                center_stack_id=stack_id,
                shift_cols=shift_cols,
            )
    return file_table_output


def _stack_row_indices(used_idxs, coadd_n):
    """Split table row indices into consecutive stacks of up to ``coadd_n`` frames."""
    used_idxs = np.asarray(used_idxs, dtype=int).ravel()
    coadd_n = max(1, int(coadd_n))
    return [
        used_idxs[start : start + coadd_n]
        for start in range(0, len(used_idxs), coadd_n)
    ]


def center_stack(file_table, idxs, ref_image, mask, grid, params):
    """Load frames for one stack, optionally coadd, and estimate registration shifts."""
    # Radial profile subtraction needs the star position, so it is only applied
    # to frames already shifted by the first-pass estimate (star at frame center).
    centered = params.get("center_from_centered", False)
    if centered:
        data_cube = _load_centered_chunk(file_table, idxs, params)
    else:
        data_cube = data_cube_fom_idxs(file_table, idxs, params)
    rps_kwargs = dict(subtract_rps=centered, rps_stat=params.get("rps_stat", "median"))
    coadd_n = max(1, int(params.get("center_coadd_n", 1)))
    if coadd_n > 1 and len(idxs) > 1:
        coadded = np.mean(data_cube, axis=0, keepdims=True)
        shifts = cs.register_files_fft(coadded, ref_image, mask, grid, **rps_kwargs)
        shifts = np.repeat(shifts, len(idxs), axis=0)
    else:
        shifts = cs.register_files_fft(data_cube, ref_image, mask, grid, **rps_kwargs)
    return shifts


def _centering_complete(file_table_output):
    """True when every majority-config row has finite shifts and a stack id."""
    maj = np.asarray(file_table_output["pass_majority_config"], dtype=int) == 1
    if not np.any(maj):
        return False
    sy = np.asarray(file_table_output["shift_y"], dtype=float)[maj]
    sx = np.asarray(file_table_output["shift_x"], dtype=float)[maj]
    if not bool(np.all(np.isfinite(sy) & np.isfinite(sx))):
        return False
    if "center_stack_id" in file_table_output.colnames:
        csi = np.asarray(file_table_output["center_stack_id"], dtype=int)[maj]
        return bool(np.all(csi >= 0))
    return True


def _recenter_complete(file_table_output):
    """True when every majority-config row has finite second-pass shifts."""
    if "recenter_shift_y" not in file_table_output.colnames:
        return False
    maj = np.asarray(file_table_output["pass_majority_config"], dtype=int) == 1
    if not np.any(maj):
        return False
    sy = np.asarray(file_table_output["recenter_shift_y"], dtype=float)[maj]
    sx = np.asarray(file_table_output["recenter_shift_x"], dtype=float)[maj]
    return bool(np.all(np.isfinite(sy) & np.isfinite(sx)))


def data_cube_fom_idxs(file_table_static, idxs, params, show_progress=True):
    obs_path = params["obs_path"]
    data_dir = params["data_dir"]
    camera = params["camera"]
    used = file_table_static[idxs]
    prefix = f"{obs_path}{data_dir}/{camera}/"
    unsat_files = [prefix + str(fn) for fn in used["filename"]]
    # 1.1 pull dark data
    dark_path = used["masterdark_path"][0]
    dark_data = fr._load_fits_primary_float32(dark_path)
    # 1.2 pulling all files and making cube
    unsats_data_cube = fr.make_data_cube(unsat_files, dark_data, show_progress=show_progress)
    return unsats_data_cube


################### STEP 3 ###################

def shift_and_save_frame(src_path, dst_path, shift_y, shift_x, dark_path=None):
    """
    Load a science frame, optionally dark-subtract, shift by ``(shift_y, shift_x)`` pixels,
    and write a FITS with the original primary header.

    Returns the output path.
    """
    with fits.open(src_path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header.copy()
    if dark_path:
        dark_data = fr._load_fits_primary_float32(dark_path)
        data = data - dark_data
    shifted = ndimage.shift(
        data, shift=(float(shift_y), float(shift_x)), mode="constant", cval=0.0
    )
    parent = os.path.dirname(os.path.abspath(dst_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fits.PrimaryHDU(
        data=np.asarray(shifted, dtype=np.float32), header=header
    ).writeto(dst_path, overwrite=True)
    return dst_path


def _shift_and_save_frame_worker(job):
    """Unpack a job tuple for :class:`ProcessPoolExecutor` workers."""
    src_path, dst_path, shift_y, shift_x, dark_path = job
    return shift_and_save_frame(src_path, dst_path, shift_y, shift_x, dark_path)


def save_centered_images_parallel(jobs, n_workers=None):
    """
    Shift and save many frames. Each job is
    ``(src_path, dst_path, shift_y, shift_x, dark_path)``.
    """
    if not jobs:
        return []
    if n_workers is None:
        n_workers = os.cpu_count() or 1
    n_workers = max(1, min(int(n_workers), len(jobs)))

    if n_workers == 1:
        return [_shift_and_save_frame_worker(job) for job in jobs]

    saved = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_shift_and_save_frame_worker, job) for job in jobs]
        for fut in as_completed(futures):
            saved.append(fut.result())
    return saved


def _centered_frame_jobs(file_table_static, file_table_output, run_params):
    """Build per-frame shift/save jobs for rows with finite registration shifts."""
    obs_path = run_params["obs_path"]
    data_dir = run_params["data_dir"]
    camera = run_params["camera"]
    redu_dir = run_params["redu_dir"]
    out_dir = os.path.join(redu_dir, CENTERED_FRAMES_DIR)
    prefix = f"{obs_path}{data_dir}/{camera}/"

    jobs = []
    n = len(file_table_output)
    for i in range(n):
        if int(file_table_output["pass_majority_config"][i]) != 1:
            continue
        sy = float(file_table_output["shift_y"][i])
        sx = float(file_table_output["shift_x"][i])
        if not np.isfinite(sy) or not np.isfinite(sx):
            continue
        filename = str(file_table_static["filename"][i])
        src_path = prefix + filename
        dst_path = os.path.join(out_dir, filename)
        dark_path = str(file_table_static["masterdark_path"][i])
        jobs.append((src_path, dst_path, sy, sx, dark_path))
    return jobs


def _recenter_apply_jobs(file_table_static, file_table_output, run_params):
    """Build in-place shift jobs for second-pass correction on centered FITS files."""
    redu_dir = run_params["redu_dir"]
    out_dir = os.path.join(redu_dir, CENTERED_FRAMES_DIR)
    jobs = []
    n = len(file_table_output)
    for i in range(n):
        if int(file_table_output["pass_majority_config"][i]) != 1:
            continue
        sy = float(file_table_output["recenter_shift_y"][i])
        sx = float(file_table_output["recenter_shift_x"][i])
        if not np.isfinite(sy) or not np.isfinite(sx):
            continue
        path = os.path.join(out_dir, str(file_table_static["filename"][i]))
        jobs.append((path, path, sy, sx, None))
    return jobs


def _centered_frames_complete(jobs):
    """True when every centered output file in ``jobs`` already exists."""
    return bool(jobs) and all(os.path.isfile(dst) for _, dst, _, _, _ in jobs)


################### STEP 4 ###################

def _mask_as_2d(mask_image):
    if hasattr(mask_image, "shaped"):
        return np.asarray(mask_image.shaped, dtype=float)
    arr = np.asarray(mask_image, dtype=float)
    if arr.ndim == 1:
        n = arr.size
        side = int(np.sqrt(n))
        if side * side == n:
            return arr.reshape((side, side))
    return arr


def _chunk_slices(n, chunk_size):
    """Yield ``(start, end)`` slices covering ``range(n)``."""
    for start in range(0, n, chunk_size):
        yield start, min(start + chunk_size, n)


def _iter_frame_chunks(n, chunk_size, desc):
    """Yield ``(start, end)`` slices with a frame-count progress bar."""
    if n <= 1:
        yield from _chunk_slices(n, chunk_size)
        return
    with tqdm(total=n, desc=desc, unit="frame", leave=False) as pbar:
        for start, end in _chunk_slices(n, chunk_size):
            yield start, end
            pbar.update(end - start)


def _shifts_for_row_idxs(file_table_output, row_idxs):
    sy = np.asarray(file_table_output["shift_y"][row_idxs], dtype=float)
    sx = np.asarray(file_table_output["shift_x"][row_idxs], dtype=float)
    if "recenter_shift_y" in file_table_output.colnames:
        ry = np.asarray(file_table_output["recenter_shift_y"][row_idxs], dtype=float)
        rx = np.asarray(file_table_output["recenter_shift_x"][row_idxs], dtype=float)
        sy = sy + np.where(np.isfinite(ry), ry, 0.0)
        sx = sx + np.where(np.isfinite(rx), rx, 0.0)
    return np.column_stack([sy, sx])


def _collect_peak_idxs_chunked(file_table_static, row_idxs, run_params, chunk_size):
    """Load raw frames in chunks and return brightest-pixel indices for each row."""
    from numpy import unravel_index

    n = len(row_idxs)
    peak_idxs = np.zeros((n, 2), dtype=float)
    for start, end in _iter_frame_chunks(n, chunk_size, "Loading raw frames (max point)"):
        chunk_rows = row_idxs[start:end]
        raw_cube = data_cube_fom_idxs(
            file_table_static, chunk_rows, run_params, show_progress=False
        )
        for k, frame in enumerate(raw_cube):
            peak_idxs[start + k] = unravel_index(frame.argmax(), frame.shape)
    return peak_idxs


def _load_centered_chunk(
    file_table_static, chunk_row_idxs, run_params, desc="Loading centered frames", show_progress=True
):
    """Load a batch of centered FITS frames as a cube."""
    redu_dir = run_params["redu_dir"]
    out_dir = os.path.join(redu_dir, CENTERED_FRAMES_DIR)
    paths = [
        os.path.join(out_dir, str(file_table_static["filename"][i]))
        for i in chunk_row_idxs
    ]
    return fr.load_fits_stack(paths, desc=desc, show_progress=show_progress)


def _collect_sparkle_halo_metrics_chunked(
    file_table_static,
    row_idxs,
    run_params,
    speckle_mask,
    halo_radius_px,
    halo_width_px,
    chunk_size,
):
    """
    Load centered frames in chunks and return sparkle sum, Strehl proxy, and
    halo/sparkle contrast.
    """
    n = len(row_idxs)
    intensities = np.full(n, np.nan, dtype=float)
    strehl = np.full(n, np.nan, dtype=float)
    halo = np.full(n, np.nan, dtype=float)
    for start, end in _iter_frame_chunks(n, chunk_size, "Loading centered frames (sparkle)"):
        chunk_rows = row_idxs[start:end]
        centered_cube = _load_centered_chunk(
            file_table_static,
            chunk_rows,
            run_params,
            desc="Loading centered frames (sparkle)",
            show_progress=False,
        )
        intens, strh = fl.sparkle_metrics_from_frames(centered_cube, speckle_mask)
        intensities[start:end] = intens
        strehl[start:end] = strh
        halo[start:end] = fl.halo_contrast_from_frames(
            centered_cube, intens, halo_radius_px, halo_width_px
        )
    return intensities, strehl, halo


def _filter_rms_chunked(
    file_table_static,
    row_idxs,
    run_params,
    *,
    sigma_clip,
    max_value,
    n_iter,
    chunk_size,
    window=None,
):
    """
    Iterative RMS filter loading centered frames in chunks (same logic as
    :func:`filtering.filter_rms`).
    """
    n = len(row_idxs)
    keep = np.ones(n, dtype=bool)
    rms_dev = np.full(n, np.nan, dtype=float)
    for iter_i in tqdm(range(n_iter), desc="RMS filter iterations", leave=False):
        if not np.any(keep):
            break
        good_frame = None
        count = 0
        mean_desc = f"RMS iter {iter_i + 1}/{n_iter} mean frame"
        for start, end in _iter_frame_chunks(n, chunk_size, mean_desc):
            chunk_rows = row_idxs[start:end]
            local_keep = keep[start:end]
            if not np.any(local_keep):
                continue
            centered_cube = _load_centered_chunk(
                file_table_static,
                chunk_rows,
                run_params,
                desc=mean_desc,
                show_progress=False,
            )
            chunk_sum = np.sum(centered_cube[local_keep], axis=0, dtype=np.float64)
            good_frame = chunk_sum if good_frame is None else good_frame + chunk_sum
            count += int(np.sum(local_keep))
        good_frame = good_frame / count

        rms_desc = f"RMS iter {iter_i + 1}/{n_iter} deviations"
        for start, end in _iter_frame_chunks(n, chunk_size, rms_desc):
            chunk_rows = row_idxs[start:end]
            centered_cube = _load_centered_chunk(
                file_table_static,
                chunk_rows,
                run_params,
                desc=rms_desc,
                show_progress=False,
            )
            for k, frame in enumerate(centered_cube):
                rms_dev[start + k] = float(np.std(frame - good_frame))

        keep = fl.rms_pass_mask(
            rms_dev, sigma_clip=sigma_clip, max_value=max_value, window=window
        )

    cutoff_desc = fl._rms_cutoff_desc(
        sigma_clip=sigma_clip, max_value=max_value, window=window
    )
    log.info(
        "filter_rms: %s n_iter=%s kept %s/%s frames",
        cutoff_desc,
        n_iter,
        int(np.sum(keep)),
        n,
    )
    return keep, rms_dev


def _process_filter_row_idxs(file_table_static, file_table_output, run_params):
    """Table row indices with finite shifts and existing centered FITS files."""
    redu_dir = run_params["redu_dir"]
    out_dir = os.path.join(redu_dir, CENTERED_FRAMES_DIR)
    row_idxs = []
    n = len(file_table_output)
    for i in range(n):
        if int(file_table_output["pass_majority_config"][i]) != 1:
            continue
        sy = float(file_table_output["shift_y"][i])
        sx = float(file_table_output["shift_x"][i])
        if not np.isfinite(sy) or not np.isfinite(sx):
            continue
        filename = str(file_table_static["filename"][i])
        if not os.path.isfile(os.path.join(out_dir, filename)):
            continue
        row_idxs.append(i)
    return np.asarray(row_idxs, dtype=int)


def _process_filter_metrics_complete(file_table_output, row_idxs):
    """True when stored filter metrics exist for every filterable row."""
    required = ("speckle_intensity", "sparkle_strehl", "halo_contrast", "rms_deviation")
    for col in required:
        if col not in file_table_output.colnames:
            return False
        vals = np.asarray(file_table_output[col][row_idxs], dtype=float)
        if not np.all(np.isfinite(vals)):
            return False
    return True


def _process_filters_complete(file_table_static, file_table_output, run_params):
    """True when filter metrics are computed for all filterable rows."""
    row_idxs = _process_filter_row_idxs(file_table_static, file_table_output, run_params)
    if len(row_idxs) == 0:
        return False
    return _process_filter_metrics_complete(file_table_output, row_idxs)


def _process_plot_enabled(run_params, plot_key):
    """
    Return whether to save plots for ``plot_key``.

    Per-filter keys (e.g. ``plot_max_point``) override the master ``plot`` flag
    when set explicitly in the config; otherwise ``plot`` is used as the default.
    """
    if plot_key in run_params:
        return bool(run_params[plot_key])
    return bool(run_params.get("plot", False))


#############################################################
################### Pipeline functionality ###################
##############################################################


########### Read from configuration file ############

def read_process_config(config_path):
    """
    Read a process config file (one ``name = value`` per line; ``#`` starts a comment).

    Values are parsed with ``ast.literal_eval`` (strings, lists, numbers, booleans).
    """
    params = {}
    path = os.fspath(config_path)
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            key, _, value_str = line.partition("=")
            key = key.strip()
            value_str = value_str.strip()
            if not key:
                continue
            try:
                params[key] = ast.literal_eval(value_str)
            except (SyntaxError, ValueError) as e:
                raise ValueError(
                    f"{path}:{lineno}: cannot parse {key!r} = {value_str!r}"
                ) from e
    return params


def check_process_config(params):
    """
    Verify required process parameters: ``obs_path``, ``redu_path``, ``data_dir``,
    ``unsats_dir``, and ``cameras``.
    """
    bad = []
    if not _nonempty_str(params.get("obs_path")):
        bad.append("obs_path")
    if not _nonempty_str(params.get("redu_path")):
        bad.append("redu_path")
    if not _nonempty_str(params.get("data_dir")):
        bad.append("data_dir")
    if not _nonempty_str(params.get("unsats_dir")):
        bad.append("unsats_dir")
    if not _nonempty_camera_list(params.get("cameras")):
        bad.append("cameras")
    return bad


def _nonempty_str(x):
    return isinstance(x, str) and bool(x.strip())


def _nonempty_camera_list(x):
    if not isinstance(x, (list, tuple)) or len(x) == 0:
        return False
    return all(_nonempty_str(c) for c in x)


def run_process_from_config(params, config_source_path=None):
    """
    Validate ``params`` and run :func:`process_main` for each camera listed in config.
    """
    missing = check_process_config(params)
    if missing:
        raise ValueError(f"config missing or invalid keys: {missing}")
    data_dir = params["data_dir"].strip()
    cameras = list(params["cameras"])

    for camera in cameras:
        try:
            run = build_process_run_params(
                params,
                camera,
                config_source_path=config_source_path,
            )
            process_main(run)
        except Exception:
            log.exception("Error processing %s %s", data_dir, camera)


def build_process_run_params(
    params,
    camera,
    *,
    config_source_path=None,
):
    """
    Shallow copy of config ``params`` plus per-run keys for one camera.

    Adds ``camera`` and ``redu_dir``, and sets defaults for ``max_files``,
    ``plot``, ``force_rerun``, and ``masterdark_dir``.
    """
    p = dict(params)
    p["camera"] = camera
    p["data_dir"] = p["data_dir"].strip()
    if _nonempty_str(p.get("unsats_dir")):
        p["unsats_dir"] = p["unsats_dir"].strip()
    if _nonempty_str(p.get("unsats_nospark_dir")):
        p["unsats_nospark_dir"] = p["unsats_nospark_dir"].strip()
    p["redu_dir"] = f"{p['redu_path']}{p['data_dir']}/{p['camera']}/"
    p.setdefault("max_files", -1)
    p.setdefault("plot", False)
    p.setdefault("plot_reference", p["plot"])
    p.setdefault("plot_recenter", p["plot"])
    p.setdefault("plot_max_point", p["plot"])
    p.setdefault("plot_center_shift", p["plot"])
    p.setdefault("plot_speckle_intensity", p["plot"])
    p.setdefault("plot_sparkle_strehl", p["plot"])
    p.setdefault("plot_halo_contrast", p["plot"])
    p.setdefault("plot_rms", p["plot"])
    p.setdefault("force_rerun", False)
    p.setdefault("rerun_filtering", False)
    p.setdefault("n_workers", os.cpu_count() or 1)
    p.setdefault("chunk_size", 100)
    p.setdefault("center_coadd_n", 1)
    # Radial profile subtraction (reference, and sats in the second centering pass).
    p.setdefault("rps_stat", "median")
    # Optional quick-look product: save first N centered frames as a cube in step 3b.
    # Set to an int > 0 to enable.
    p.setdefault("save_centered_cube_first_n", None)
    # Optional quick-look product: save first N *kept* centered frames (after step 4 filtering).
    # Set to an int > 0 to enable.
    p.setdefault("save_filtered_centered_cube_first_n", None)
    p.setdefault("masterdark_dir", p["redu_path"])
    # Step-4 filters. Max-point is off by default: it rejects frames whose peak
    # is a sparkle (~spark_sep) even when AO quality is fine.
    p.setdefault("filter_max_point", False)
    p.setdefault("compute_max_point_radius", False)
    p.setdefault("max_point_sigma_clip", 2.0)
    p.setdefault("shift_sigma_clip", 2.0)
    p.setdefault("shift_px_max", None)
    # Reject first-pass shifts at the FFT/MFT search edge (~0.05"/platescale).
    p.setdefault("shift_search_half_px", 8.5)
    p.setdefault("filter_speckle_intensity", True)
    p.setdefault("speckle_intensity_sigma_clip", 2.0)
    p.setdefault("filter_sparkle_strehl", True)
    p.setdefault("sparkle_strehl_sigma_clip", 1.5)
    p.setdefault("filter_halo_contrast", True)
    p.setdefault("halo_radius_px", None)  # default: spark_sep in pixels
    p.setdefault("halo_width_px", 5.0)
    p.setdefault("halo_contrast_sigma_clip", 1.5)
    # Rolling RMS (VIP-style) by default; rms_max remains an optional hard ceiling.
    p.setdefault("rms_sigma_clip", 2.0)
    p.setdefault("rms_max", None)
    p.setdefault("rms_window", 500)
    p.setdefault("rms_iterations", 3)
    p["wavelength"] = fr.resolve_wavelength_for_camera(p, camera)
    if config_source_path is not None:
        p["config_source_path"] = config_source_path
    return p

def cli_process(argv=None):
    """CLI entry: one or more process config paths."""
    parser = argparse.ArgumentParser(
        description="Run the process pipeline from config file(s)."
    )
    parser.add_argument(
        "configs",
        nargs="+",
        metavar="CONF",
        help="Process config file(s), e.g. conf_ex/conf_process_ex.txt",
    )
    args = parser.parse_args(argv)
    _ensure_stderr_logging()
    for cfg_path in args.configs:
        params = read_process_config(cfg_path)
        log.info("=> Config: %s", cfg_path)
        try:
            run_process_from_config(params, config_source_path=cfg_path)
        except ValueError as e:
            log.exception("%s: %s", cfg_path, e)
            raise SystemExit(1) from e

########### Logger Setup ##############

def _redu_pkg_logger():
    """Parent of ``preprocess`` / ``filtering`` so both share one set of handlers."""
    p = log.parent
    return p if p.name else log


def _ensure_stderr_logging():
    """Attach a stderr handler on the redu package logger."""
    pkg = _redu_pkg_logger()
    if pkg.handlers:
        return
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    pkg.addHandler(sh)
    pkg.setLevel(logging.INFO)
    pkg.propagate = False
    log.propagate = True


def _configure_process_logging(redu_dir):
    """
    Log to ``{redu_dir}/process.log`` (overwrite each run) and stderr.
    Same directory as ``PROCESS_CONFIG_SNAPSHOT_NAME`` (``process_config.txt``).

    Handlers are attached to the ``tools4magaox.redu`` package logger so sibling modules
    can also write to the same file.
    """
    os.makedirs(redu_dir, exist_ok=True)
    log_path = os.path.join(redu_dir, PROCESS_LOG_NAME)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    pkg = _redu_pkg_logger()
    for h in list(pkg.handlers):
        pkg.removeHandler(h)
    for h in list(log.handlers):
        log.removeHandler(h)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    pkg.addHandler(fh)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    pkg.addHandler(sh)
    pkg.setLevel(logging.INFO)
    pkg.propagate = False
    log.propagate = True
    log.info("Process log file: %s", log_path)


def _copy_process_config_to_redu(config_source_path, redu_dir):
    """Copy the process config file into ``redu_dir`` for provenance."""
    if not config_source_path:
        return
    src = os.path.abspath(os.fspath(config_source_path))
    if not os.path.isfile(src):
        return
    os.makedirs(redu_dir, exist_ok=True)
    dst = os.path.join(redu_dir, PROCESS_CONFIG_SNAPSHOT_NAME)
    shutil.copy2(src, dst)
    log.info("Saved config snapshot: %s", dst)

####################################################

if __name__ == "__main__":
    cli_process()

