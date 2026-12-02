# REDU

These functions are made to process MagAO-X data files


## Preprocess

Preprocessing steps are applicable to non-coronagraphic unsats. Flexibility to use with non-corongraphic data has not yet been implemented.  

Running the pipeline from a conf file: 

```
python preprocess.py conf_ex/conf_preproc_ex.txt
```

The pipeline runs once per `unsats_dir` / camera pair, writing to `{redu_path}{unsats_dir}/{camera}/` along with `preprocess.log` and a copy of the config (`preprocess_config.txt`). Each step loads its existing output and skips unless `force_rerun` is set.

### steps
0. **File table** (`s0_create_filetable`)
    - find the unsat files in `{obs_path}{unsats_dir}/{camera}/` (sorted, up to `max_files`)
    - read FITS telemetry for each file
    - find the unique detector configurations and look up a master dark for each in `masterdark_dir` (or `redu_path`)
    - pick the majority configuration (camera, frame size, ROI center, EM gain, ADC speed, exposure time); only those files continue (`pass_majority_config`)
    - write `file_table.txt` and an initialized `file_table_output.txt`
1. **Clean cube** (`s1_make_clean_cube`)
    - dark-subtract the majority-configuration files and stack them into `clean_cube.fits`
2. **Centered cube** (`s2_make_centered_cube`)
    - peak filter: drop frames whose max pixel is below the `pct_cut` percentile
    - jitter matching (optional, `jitter_match_exptime`): mean-coadd consecutive frames, without registration, to the sats' exposure time
    - fit the PSF core of each frame or coadd with `fit_func`; every frame in a coadd gets that coadd's shift and fit
    - shift each frame by its offset, write shifts and fit parameters to `file_table_output.txt`, and save `centered_cube.fits`
3. **Average image** (`s3_make_average_image`)
    - shift filter: keep frames shifted by no more than `px_max` pixels
    - amplitude filter: keep frames with a core-fit amplitude above the `gauss_amp_pct_cut` percentile
    - write `pass_avg_shift`, `pass_avg_amp`, and `used_in_average` to `file_table_output.txt`
    - average the frames passing both filters into `average_image.fits`

Plots (`plot = True`): peak filter timeseries and histogram (step 2), shift timeseries and scatter, and core-fit amplitude timeseries (step 3).


### conf variables
- `obs_path` where to find the observation directory
- `unsats_dir` observation directory name only
- `camera` which camera folders to iter through
- `plot` whether or not to plot the filter plots
- `force_rerun` redo created portions instead of loading in
- `fit_func` PSF core fitter for centering: `"airy"` (default), `"gauss_min"`, or `"gauss_curvefit"`
- `wavelength` initial lambda/D guess for the Airy fit (scalar, or list in `cameras` order); lambda/D is fit freely
- `airy_fit_radius_ld` only pixels within this many lambda/D of the core are fit (default `1.5`)
- `airy_obscuration` fractional central obscuration of the Airy model (default `0.0`)
- `jitter_match_exptime` the sats' EXPTIME in seconds; consecutive unsat frames are coadded without registration to this exposure before the core fit, so the average image has the same jitter as one sat frame (default unset, no coadding)
- `max_files` how many files to load in, defaults to 1
- `pct_cut` which percentile of peak intensity to use in centering
- `gauss_amp_pct_cut` which percentile cut to use for the core-fit amplitude filter in the averaging step


### pipeline outputs
- `file_table.txt` per-file telemetry and `masterdark_path` (no pipeline filter columns)
- `file_table_output.txt` one row per file: all filters (majority, peak max, average), core fit columns, shifts `(shift_y, shift_x)`, and average-stage flags (`pass_avg_shift`, `pass_avg_amp`, `used_in_average`). The `gauss_*` columns hold the core fit for either fitter; for the Airy fit `gauss_sigma_*` is the Gaussian-equivalent width (FWHM / 2.355). With jitter matching, all frames in a coadd share its shift and fit.
- `clean_cube.fits` all files stacked in a cube
- `centered_cube.fits` unsats, filtered, centered, saved as a cube
- `average_image.fits` unsats, filtered on shift amount and core-fit amplitude, averaged into a single image

## Process
These functions are appropriate for coronagraphic observations, where there is not a central PSF; frames are centered on the satellite spots (sparkles) instead.

These use the outputs from the preprocess step (`average_image.fits` for `unsats_dir`, and optionally `unsats_nospark_dir`), so run preprocess first.

```
python process.py conf_ex/conf_process_ex.txt
```

The pipeline runs once per camera for a single `data_dir`, writing to `{redu_path}{data_dir}/{camera}/` along with `process.log` and a copy of the config (`process_config.txt`). Steps run in the order 0, 1, 2, 3, 2b, 3b, 4, 4b, and each loads its existing output and skips unless `force_rerun` is set.

### steps
- **0. File tables** (`s0_create_filetable`)
    - same as preprocess step 0, for the science files in `{obs_path}{data_dir}/{camera}/`: telemetry, master darks, majority configuration, `file_table.txt` and `file_table_output.txt`
- **1. Reference image** (`s1_create_reference`)
    - load the preprocess `average_image.fits` for `unsats_dir`; if `unsats_nospark_dir` has one, subtract it; normalize by the mean
    - radial profile subtract the reference about its center (`rps_stat`, default median)
    - build the sparkle mask: four tapered ellipses at `spark_ang` (+0, −90, −180, −270°) and `spark_sep` lambda/D
    - multiply the subtracted reference by the mask
    - save `reference_sparkles.fits`, `reference_sparkles_rps.fits`, `mask.fits`, and `reference_sparkles_masked.fits`
- **2. First-pass centering** (`s2_image_center`)
    - group majority-configuration frames into stacks of `center_coadd_n` consecutive frames (processed in batches of `chunk_size`)
    - dark-subtract each stack and mean-coadd it if `center_coadd_n` > 1
    - multiply each frame by the sparkle mask and cross-correlate it with the masked reference using an FFT, upsampled with an MFT, to get the shift. No radial profile subtraction is done here, because the star position is not yet known
    - write `shift_y`, `shift_x`, and `center_stack_id` to `file_table_output.txt`
- **3. Save centered frames** (`s3_save_centered_images`)
    - dark-subtract each frame with a valid shift, apply the first-pass shift, and write it with its original header to `centered/` (in parallel over `n_workers`)
- **2b. Second-pass centering** (`s2b_recenter`, always runs)
    - the star now sits at the frame center, so each centered frame is radial profile subtracted about the frame center, masked, and registered against the reference again
    - write the residual shifts to `recenter_shift_y` / `recenter_shift_x` and apply them to the files in `centered/`
    - reruns whenever step 3 rewrote the centered frames
- **3b. Quick-look cube** (optional, `save_centered_cube_first_n`)
    - stack the first N centered frames into `centered_first{N}_cube.fits` (before filtering)
- **4. Filtering** (`s4_save_statistics`)
    - compute per-frame metrics from centered frames: sparkle sum (`speckle_intensity`), sparkle Strehl proxy `peak/sum` in the mask (`sparkle_strehl`), halo/sparkle contrast in an annulus at `spark_sep` or `halo_radius_px` (`halo_contrast`), and RMS deviation from the iteratively clipped mean (`rms_deviation`, `rms_iterations` passes)
    - apply filters (all AND'd into `used_in_reduction`):
        - total center shift from both passes (`shift_sigma_clip` or `shift_px_max`)
        - first-pass shifts inside the search window (`shift_search_half_px`, default 8.5)
        - speckle intensity (`speckle_intensity_sigma_clip`; toggle with `filter_speckle_intensity`)
        - sparkle Strehl, reject low outliers (`sparkle_strehl_sigma_clip`; `filter_sparkle_strehl`)
        - halo contrast, reject high outliers (`halo_contrast_sigma_clip`; `filter_halo_contrast`)
        - RMS: rolling local median + sigma over `rms_window` frames by default; optional hard ceiling `rms_max`
    - max-point radius filter is off by default (`filter_max_point = False`); it rejected frames whose brightest pixel was a sparkle even when AO quality was fine
    - `rerun_filtering = True` reapplies the cutoffs to the stored metrics without reloading images
- **4b. Kept-frames cube** (optional, `save_filtered_centered_cube_first_n`)
    - stack the first N frames with `used_in_reduction = 1` into `centered_kept_first{N}_cube.fits`

Plots default to `plot` and can be toggled individually: `plot_reference` (step 1), `plot_recenter` (step 2b, shift difference between the two centering passes), and `plot_center_shift`, `plot_speckle_intensity`, `plot_sparkle_strehl`, `plot_halo_contrast`, `plot_rms` (step 4).

### pipeline outputs
- `file_table.txt` per-file telemetry and `masterdark_path`
- `file_table_output.txt` one row per file: `pass_majority_config`, first- and second-pass shifts, `center_stack_id`, filter metrics (`speckle_intensity`, `sparkle_strehl`, `halo_contrast`, `rms_deviation`, optional `max_point_radius`), and `used_in_reduction`
- `reference_sparkles.fits`, `reference_sparkles_rps.fits`, `reference_sparkles_masked.fits`, `mask.fits` reference images and sparkle mask
- `centered/` one dark-subtracted, centered FITS per frame
- `centered_first{N}_cube.fits`, `centered_kept_first{N}_cube.fits` optional quick-look cubes