# KLIP.py — pyKLIP ADI post-processing on process.py outputs
import argparse
import logging
import os
import shutil
import sys

# Allow ``python path/to/KLIP.py conf.txt`` without installing the package.
_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyklip.fakes as fakes
import pyklip.instruments.Instrument as Instrument
import pyklip.klip as klip
import pyklip.parallelized as parallelized
from vip_hci.metrics import snrmap

from tools4magaox.redu import filereads as fr
from tools4magaox.proc import ADI as adi
from tools4magaox.proc import metrics
from tools4magaox.proc import utils as pu

log = logging.getLogger("tools4magaox.proc.KLIP")

KLIP_OUTPUT_DIR = "klip"
KLIP_CONFIG_SNAPSHOT_NAME = "klip_config.txt"
KLIP_LOG_NAME = "klip.log"
KLIP_PARAMS_NAME = "klip_params.txt"
KLIP_FILEPREFIX = "klip"
KLIP_KLMODES_SUFFIX = "-KLmodes-all.fits"
KLIP_FRAME_NAME = "klip_kl{n}.fits"
KLIP_SNRMAP_NAME = "klip_kl{n}_snrmap.fits"
PLOT_KLIP_NAME = "klip_kl{n}.png"
PLOT_KLIP_SNRMAP_NAME = "klip_kl{n}_snrmap.png"
KLIP_CONTRAST_CSV_NAME = "klip_contrast.csv"
KLIP_THROUGHPUT_CSV_NAME = "klip_throughput.csv"
KLIP_CONTRAST_PARAMS_NAME = "klip_contrast_params.txt"
KLIP_FAKES_FILEPREFIX = "klip_fakes_b{b}"
PLOT_KLIP_CONTRAST_NAME = "klip_contrast.png"
PLOT_KLIP_THROUGHPUT_NAME = "klip_throughput.png"

# pyKLIP ``algo`` values selectable with ``adi_method``.
ADI_METHODS = ("klip", "nmf", "nmf_jax", "empca", "none")
ANNULI_SPACINGS = ("constant", "log", "linear")
TIME_COLLAPSES = ("mean", "median", "weighted-mean", "weighted-median")


########################################################
######################### Main #########################
########################################################


def klip_main(run_params):
    """
    Run the pyKLIP ADI pipeline for one ``data_dir`` / ``camera`` pair.

    Steps 1–2 (PSF, ADI cube) reuse :mod:`tools4magaox.proc.ADI`; products
    are written under ``run_params["klip_dir"]``.
    """
    redu_dir = run_params["redu_dir"]
    klip_dir = run_params["klip_dir"]

    os.makedirs(klip_dir, exist_ok=True)
    _configure_klip_logging(klip_dir)
    _copy_klip_config(run_params.get("config_source_path"), klip_dir)
    adi._validate_adi_inputs(run_params)

    log.info(
        "=> KLIP processing %s %s (adi_method=%s, redu_dir=%s, klip_dir=%s)",
        run_params["data_dir"],
        run_params["camera"],
        run_params["adi_method"],
        redu_dir,
        klip_dir,
    )

    file_table_static = fr.read_redu_table(
        os.path.join(redu_dir, adi.FILE_TABLE_NAME)
    )
    file_table_output = fr.read_redu_table(
        os.path.join(redu_dir, adi.FILE_TABLE_OUTPUT_NAME)
    )
    file_table_output = fr.prune_process_output_table(file_table_output)

    psfn, fwhm = adi.s1_build_psf(run_params)
    run_params["fwhm"] = fwhm

    cube, angs, _ = adi.s2_build_adi_cube(
        run_params, file_table_static, file_table_output
    )
    klmodes = s3_run_klip(run_params, cube, angs)
    s4_klip_snr_maps(run_params, klmodes, fwhm)
    if run_params["run_klip_contrast"]:
        starphot = run_params.get("starphot")
        if starphot is None:
            starphot = metrics._derive_starphot(
                run_params, file_table_static, file_table_output
            )
        s5_klip_contrast_curve(
            run_params, cube, angs, psfn, fwhm, klmodes, float(starphot)
        )
    return True


def s3_run_klip(run_params, cube, angs):
    """
    Run pyKLIP ``klip_dataset`` (ADI) on the cube.

    Returns
    -------
    klmodes : ndarray
        KL-mode cube ``(len(numbasis), H, W)``, derotated and time-collapsed.
    """
    klip_dir = run_params["klip_dir"]
    numbasis = run_params["klip_numbasis"]
    kwargs = _klip_dataset_kwargs(run_params)
    log.info(
        "3. Running pyKLIP (adi_method=%s, mode=ADI, annuli=%s, subsections=%s, "
        "movement=%s, minrot=%s, numbasis=%s)",
        run_params["adi_method"],
        kwargs["annuli"],
        kwargs["subsections"],
        kwargs["movement"],
        kwargs["minrot"],
        numbasis,
    )

    fileprefix = run_params["klip_fileprefix"]
    klmodes_path = os.path.join(klip_dir, fileprefix + KLIP_KLMODES_SUFFIX)
    params_path = os.path.join(klip_dir, KLIP_PARAMS_NAME)
    params_str = _klip_params_signature(run_params, kwargs, cube.shape)

    if (
        not run_params["force_rerun"]
        and os.path.isfile(klmodes_path)
        and _read_text(params_path) == params_str
    ):
        log.info("=> LOADING KL-MODE CUBE")
        klmodes = fr._load_fits_primary_float32(klmodes_path)
    else:
        log.info("=> RUNNING pyKLIP klip_dataset()")
        klmodes = _run_klip_dataset(run_params, cube, angs, fileprefix)
        with open(params_path, "w", encoding="utf-8") as fh:
            fh.write(params_str + "\n")

    if klmodes.ndim == 2:
        klmodes = klmodes[np.newaxis]
    plot = adi._adi_plot_enabled(run_params, "plot_klip")
    for n, frame in zip(numbasis, klmodes):
        fr._save_fits_primary_float32(
            frame, os.path.join(klip_dir, KLIP_FRAME_NAME.format(n=n))
        )
        if plot:
            pu.save_frame_plot(
                frame,
                os.path.join(klip_dir, PLOT_KLIP_NAME.format(n=n)),
                title=f"pyKLIP {run_params['adi_method']} ADI (KL={n})",
            )
    return klmodes


def s4_klip_snr_maps(run_params, klmodes, fwhm):
    """Compute a VIP SNR map for each KL-mode frame."""
    if not run_params["klip_snrmap"]:
        return
    log.info("4. Computing SNR maps")
    klip_dir = run_params["klip_dir"]
    if run_params.get("fwhm_override") is not None:
        fwhm = run_params["fwhm_override"]
    plot = adi._adi_plot_enabled(run_params, "plot_snrmap")
    nproc = run_params.get("nproc")

    for n, frame in zip(run_params["klip_numbasis"], klmodes):
        snr_path = os.path.join(klip_dir, KLIP_SNRMAP_NAME.format(n=n))
        if not run_params["force_rerun"] and os.path.isfile(snr_path):
            log.info("=> LOADING SNR MAP KL=%s", n)
            continue
        log.info("=> RUNNING VIP snrmap() KL=%s", n)
        snr_kwargs = {"plot": False}
        if nproc is not None:
            snr_kwargs["nproc"] = nproc
        # pyKLIP leaves NaNs outside the IWA/OWA, which VIP snrmap cannot handle.
        snr = snrmap(np.nan_to_num(frame, nan=0.0), fwhm, **snr_kwargs)
        snr = np.asarray(snr, dtype=np.float32)
        fr._save_fits_primary_float32(snr, snr_path)
        if plot:
            pu.save_frame_plot(
                snr,
                os.path.join(klip_dir, PLOT_KLIP_SNRMAP_NAME.format(n=n)),
                title=f"SNR map (KL={n})",
            )


def s5_klip_contrast_curve(run_params, cube, angs, psfn, fwhm, klmodes, starphot):
    """
    Throughput-corrected 5-sigma contrast curve per KL mode (pyKLIP tutorial).

    The raw curve is ``pyklip.klip.meas_contrast`` on each KL-mode frame
    divided by the stellar peak (``starphot * max(psfn)``). Throughput comes
    from fake planets (the normalized PSF scaled to the injection contrast)
    injected into the cube, re-reduced with the same KLIP parameters, and
    measured with ``pyklip.fakes.retrieve_planet_flux``.
    """
    log.info("5. Computing pyKLIP contrast curve (starphot=%.3g)", starphot)
    klip_dir = run_params["klip_dir"]
    numbasis = run_params["klip_numbasis"]
    csv_path = os.path.join(klip_dir, KLIP_CONTRAST_CSV_NAME)
    tp_path = os.path.join(klip_dir, KLIP_THROUGHPUT_CSV_NAME)
    params_path = os.path.join(klip_dir, KLIP_CONTRAST_PARAMS_NAME)
    if run_params.get("fwhm_override") is not None:
        fwhm = float(run_params["fwhm_override"])
    fwhm = float(fwhm)

    cube = np.asarray(cube, dtype=np.float32)
    angs = np.asarray(angs, dtype=float)
    cy, cx = pu.vip_frame_center_xy(cube.shape[1:])
    iwa = run_params["klip_iwa"]
    owa = run_params["klip_owa"]
    if owa is None:
        owa = min(cube.shape[1:]) / 2.0 - fwhm
    star_peak = float(starphot) * float(np.max(psfn))

    signature = " | ".join(
        [
            _klip_params_signature(
                run_params, _klip_dataset_kwargs(run_params), cube.shape
            ),
            f"starphot={starphot!r}, fwhm={fwhm!r}",
            _klip_contrast_signature(run_params),
        ]
    )
    if (
        not run_params["force_rerun"]
        and os.path.isfile(csv_path)
        and _read_text(params_path) == signature
    ):
        log.info("=> CONTRAST CURVE EXISTS, SKIPPING")
        return pd.read_csv(csv_path)

    seps = None
    raw = {}
    for n, frame in zip(numbasis, klmodes):
        seps, raw[n] = klip.meas_contrast(
            np.asarray(frame, dtype=float) / star_peak,
            iwa,
            owa,
            fwhm,
            center=[cx, cy],
            low_pass_filter=True,
        )

    inj_seps = run_params["klip_contrast_seps"]
    if inj_seps is None:
        step = run_params["klip_contrast_sep_step_fwhm"] * fwhm
        inj_seps = np.arange(iwa + 2.0 * fwhm, owa - fwhm, step)
    inj_seps = np.asarray(inj_seps, dtype=float)
    if inj_seps.size == 0:
        raise ValueError(
            f"No fake-planet separations between IWA={iwa} and OWA={owa} px; "
            "set klip_contrast_seps"
        )

    fixed = run_params["klip_contrast_inject_contrast"]
    if fixed is not None:
        inj_contrast = np.full(inj_seps.shape, float(fixed))
    else:
        worst = np.nanmax(np.vstack([raw[n] for n in numbasis]), axis=0)
        inj_contrast = run_params["klip_contrast_inject_factor"] * np.interp(
            inj_seps, seps, worst
        )

    nbranch = run_params["klip_contrast_nbranch"]
    theta_step = run_params["klip_contrast_theta_step"]
    searchrad = max(3, int(np.ceil(1.5 * fwhm)))
    rows = []
    for b in range(nbranch):
        thetas = (b * 360.0 / nbranch + theta_step * np.arange(inj_seps.size)) % 360.0
        fake_cube = cube.copy()
        centers = np.tile([cx, cy], (cube.shape[0], 1))
        for sep, theta, c in zip(inj_seps, thetas, inj_contrast):
            # Derotation rotates frame i CCW by angs[i], so inject at theta - angs[i].
            fakes.inject_planet(
                fake_cube,
                centers,
                np.repeat(psfn[np.newaxis] * starphot * c, cube.shape[0], axis=0),
                None,
                sep,
                None,
                thetas=theta - angs,
            )
        log.info(
            "=> RUNNING pyKLIP on fake planets, branch %s/%s (%s planets)",
            b + 1,
            nbranch,
            inj_seps.size,
        )
        fake_klmodes = _run_klip_dataset(
            run_params, fake_cube, angs, KLIP_FAKES_FILEPREFIX.format(b=b)
        )
        if fake_klmodes.ndim == 2:
            fake_klmodes = fake_klmodes[np.newaxis]

        for sep, theta, c in zip(inj_seps, thetas, inj_contrast):
            ref = _fake_reference_peak(
                psfn * starphot * c, cube.shape[1:], cx, cy, sep, theta, fwhm, searchrad
            )
            row = {
                "branch": b,
                "separation_px": sep,
                "theta_deg": theta,
                "inject_contrast": c,
            }
            for n, frame in zip(numbasis, fake_klmodes):
                flux = fakes.retrieve_planet_flux(
                    np.nan_to_num(frame, nan=0.0),
                    [cx, cy],
                    None,
                    sep,
                    None,
                    searchrad=searchrad,
                    guessfwhm=fwhm,
                    guesspeak=ref,
                    refinefit=False,
                    thetas=theta,
                )
                row[f"throughput_kl{n}"] = float(flux) / ref
            rows.append(row)

    tp_table = pd.DataFrame(rows)
    pu.save_dataframe_csv(tp_table, tp_path)
    log.info("Saved throughput: %s", tp_path)

    mean_tp = tp_table.groupby("separation_px").mean(numeric_only=True)
    cols = {"separation_px": seps}
    pxscale = run_params.get("pxscale")
    if pxscale is not None:
        cols["separation_arcsec"] = seps * float(pxscale)
    for n in numbasis:
        tp = np.interp(
            seps, mean_tp.index.to_numpy(), mean_tp[f"throughput_kl{n}"].to_numpy()
        )
        tp = np.where(tp > 0, tp, np.nan)
        cols[f"raw_contrast_kl{n}"] = raw[n]
        cols[f"throughput_kl{n}"] = tp
        cols[f"contrast_kl{n}"] = raw[n] / tp
    table = pd.DataFrame(cols)
    pu.save_dataframe_csv(table, csv_path)
    with open(params_path, "w", encoding="utf-8") as fh:
        fh.write(signature + "\n")
    log.info("Saved contrast curve: %s", csv_path)

    if adi._adi_plot_enabled(run_params, "plot_klip_contrast"):
        _plot_klip_contrast(
            table, numbasis, pxscale, os.path.join(klip_dir, PLOT_KLIP_CONTRAST_NAME)
        )
        _plot_klip_throughput(
            mean_tp, numbasis, pxscale, os.path.join(klip_dir, PLOT_KLIP_THROUGHPUT_NAME)
        )
    return table


def _fake_reference_peak(psf, shape, cx, cy, sep, theta, fwhm, searchrad):
    """Fitted peak of the injected PSF in an empty frame (throughput = 1)."""
    frame = np.zeros((1,) + tuple(shape), dtype=np.float32)
    fakes.inject_planet(
        frame, [[cx, cy]], psf[np.newaxis], None, sep, None, thetas=[theta]
    )
    return float(
        fakes.retrieve_planet_flux(
            frame[0],
            [cx, cy],
            None,
            sep,
            None,
            searchrad=searchrad,
            guessfwhm=fwhm,
            guesspeak=float(np.max(psf)),
            refinefit=False,
            thetas=theta,
        )
    )


def _run_klip_dataset(run_params, cube, angs, fileprefix):
    """Run ``klip_dataset`` (ADI) into ``klip_dir``; return the KL-mode cube."""
    cube = np.asarray(cube, dtype=np.float32)
    cy, cx = pu.vip_frame_center_xy(cube.shape[1:])
    centers = np.tile([cx, cy], (cube.shape[0], 1))
    dataset = Instrument.GenericData(
        cube,
        centers,
        parangs=np.asarray(angs, dtype=float),
        IWA=run_params["klip_iwa"],
    )
    dataset.OWA = run_params["klip_owa"]
    parallelized.klip_dataset(
        dataset,
        outputdir=run_params["klip_dir"],
        fileprefix=fileprefix,
        aligned_center=[cx, cy],
        **_klip_dataset_kwargs(run_params),
    )
    return fr._load_fits_primary_float32(
        os.path.join(run_params["klip_dir"], fileprefix + KLIP_KLMODES_SUFFIX)
    )


def _klip_contrast_signature(run_params):
    keys = (
        "klip_contrast_seps",
        "klip_contrast_sep_step_fwhm",
        "klip_contrast_nbranch",
        "klip_contrast_theta_step",
        "klip_contrast_inject_factor",
        "klip_contrast_inject_contrast",
    )
    return ", ".join(f"{k}={run_params[k]!r}" for k in keys)


def _plot_klip_contrast(table, numbasis, pxscale, path):
    if pxscale is not None:
        x = table["separation_arcsec"].to_numpy(dtype=float)
        xlabel = "Separation [arcsec]"
    else:
        x = table["separation_px"].to_numpy(dtype=float)
        xlabel = "Separation [px]"
    fig, ax = plt.subplots(figsize=(7, 4))
    for n in numbasis:
        (line,) = ax.semilogy(x, table[f"contrast_kl{n}"], "-", label=f"KL={n}")
        ax.semilogy(x, table[f"raw_contrast_kl{n}"], ":", color=line.get_color())
    ax.set_xlabel(xlabel)
    ax.set_ylabel("5σ contrast")
    ax.set_title("pyKLIP contrast curve (dotted: before throughput correction)")
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_klip_throughput(mean_tp, numbasis, pxscale, path):
    x = mean_tp.index.to_numpy(dtype=float)
    xlabel = "Separation [px]"
    if pxscale is not None:
        x = x * float(pxscale)
        xlabel = "Separation [arcsec]"
    fig, ax = plt.subplots(figsize=(7, 4))
    for n in numbasis:
        ax.plot(x, mean_tp[f"throughput_kl{n}"], "o-", markersize=3, label=f"KL={n}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Throughput")
    ax.set_title("pyKLIP algorithm throughput")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _klip_dataset_kwargs(run_params):
    """Keyword arguments for ``pyklip.parallelized.klip_dataset``."""
    return dict(
        mode="ADI",
        algo=run_params["adi_method"],
        annuli=run_params["klip_annuli"],
        subsections=run_params["klip_subsections"],
        annuli_spacing=run_params["klip_annuli_spacing"],
        movement=run_params["klip_movement"],
        minrot=run_params["klip_minrot"],
        numbasis=list(run_params["klip_numbasis"]),
        maxnumbasis=run_params["klip_maxnumbasis"],
        corr_smooth=run_params["klip_corr_smooth"],
        highpass=run_params["klip_highpass"],
        time_collapse=run_params["klip_time_collapse"],
        numthreads=run_params.get("nproc"),
        verbose=False,
    )


def _klip_params_signature(run_params, kwargs, cube_shape):
    """String identifying a KLIP run; a cached result is reused only on match."""
    items = dict(kwargs)
    items.pop("verbose", None)
    items["iwa"] = run_params["klip_iwa"]
    items["owa"] = run_params["klip_owa"]
    items["cube_shape"] = tuple(int(v) for v in cube_shape)
    return ", ".join(f"{k}={items[k]!r}" for k in sorted(items))


def _read_text(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


#############################################################
################### Pipeline functionality ###################
#############################################################


def build_klip_run_params(params, camera, *, config_source_path=None):
    """ADI run params plus pyKLIP defaults; ADI steps write into ``klip_dir``."""
    p = adi.build_adi_run_params(
        params, camera, config_source_path=config_source_path
    )
    p.setdefault("klip_output_dir", KLIP_OUTPUT_DIR)
    p["klip_dir"] = os.path.join(p["redu_dir"], p["klip_output_dir"])
    p["adi_dir"] = p["klip_dir"]
    p.setdefault("klip_fileprefix", KLIP_FILEPREFIX)

    p["adi_method"] = str(p.get("adi_method", "klip")).lower()
    if p["adi_method"] not in ADI_METHODS:
        raise ValueError(
            f"adi_method must be one of {ADI_METHODS}, got {p['adi_method']!r}"
        )

    # Geometry + aggressiveness defaults follow the pyKLIP GPI tutorial.
    p.setdefault("klip_annuli", 9)
    p.setdefault("klip_subsections", 4)
    p.setdefault("klip_annuli_spacing", "constant")
    p.setdefault("klip_movement", 1.0)
    p.setdefault("klip_minrot", 0.0)
    p.setdefault("klip_numbasis", [1, 20, 50, 100])
    p.setdefault("klip_maxnumbasis", None)
    p.setdefault("klip_corr_smooth", 1)
    p.setdefault("klip_highpass", False)
    p.setdefault("klip_time_collapse", "mean")
    p.setdefault("klip_snrmap", True)
    p.setdefault("plot_klip", p["plot"])
    p.setdefault("run_klip_contrast", False)
    p.setdefault("pxscale", None)
    p.setdefault("starphot", None)
    p.setdefault("starphot_psf_exptime", None)
    p.setdefault("starphot_psf_emgain", None)
    p.setdefault("klip_contrast_seps", None)
    p.setdefault("klip_contrast_sep_step_fwhm", 3.0)
    p.setdefault("klip_contrast_nbranch", 3)
    p.setdefault("klip_contrast_theta_step", 75.0)
    p.setdefault("klip_contrast_inject_factor", 10.0)
    p.setdefault("klip_contrast_inject_contrast", None)
    p.setdefault("plot_klip_contrast", p["plot"])

    annuli = p["klip_annuli"]
    if isinstance(annuli, (list, tuple)):
        p["klip_annuli"] = [tuple(float(v) for v in a) for a in annuli]
    else:
        p["klip_annuli"] = int(annuli)
    p["klip_subsections"] = int(p["klip_subsections"])
    p["klip_annuli_spacing"] = str(p["klip_annuli_spacing"]).lower()
    if p["klip_annuli_spacing"] not in ANNULI_SPACINGS:
        raise ValueError(
            f"klip_annuli_spacing must be one of {ANNULI_SPACINGS}, "
            f"got {p['klip_annuli_spacing']!r}"
        )
    p["klip_movement"] = float(p["klip_movement"])
    p["klip_minrot"] = float(p["klip_minrot"])
    if p["adi_method"] == "empca" and (p["klip_movement"] or p["klip_minrot"]):
        raise ValueError(
            "adi_method='empca' requires klip_movement = 0 and klip_minrot = 0"
        )

    numbasis = p["klip_numbasis"]
    if not isinstance(numbasis, (list, tuple)):
        numbasis = [numbasis]
    p["klip_numbasis"] = [int(n) for n in numbasis]
    if p["adi_method"] == "none":
        # pyKLIP forces numbasis = [1] when no PSF subtraction is run.
        p["klip_numbasis"] = [1]
    if not p["klip_numbasis"] or min(p["klip_numbasis"]) <= 0:
        raise ValueError(
            f"klip_numbasis must be positive ints, got {p['klip_numbasis']!r}"
        )
    if p["klip_maxnumbasis"] is not None:
        p["klip_maxnumbasis"] = int(p["klip_maxnumbasis"])

    p["klip_time_collapse"] = str(p["klip_time_collapse"]).lower()
    if p["klip_time_collapse"] not in TIME_COLLAPSES:
        raise ValueError(
            f"klip_time_collapse must be one of {TIME_COLLAPSES}, "
            f"got {p['klip_time_collapse']!r}"
        )

    iwa = p.get("klip_iwa")
    if iwa is None:
        iwa = adi._adi_inner_mask_px(p) or 0.0
    p["klip_iwa"] = float(iwa)
    owa = p.get("klip_owa")
    if owa is None:
        owa = p.get("crop_radius_outer")
    p["klip_owa"] = None if owa is None else float(owa)

    if p["klip_contrast_seps"] is not None:
        p["klip_contrast_seps"] = [float(s) for s in p["klip_contrast_seps"]]
    p["klip_contrast_sep_step_fwhm"] = float(p["klip_contrast_sep_step_fwhm"])
    p["klip_contrast_nbranch"] = int(p["klip_contrast_nbranch"])
    if p["klip_contrast_nbranch"] <= 0:
        raise ValueError(
            f"klip_contrast_nbranch must be positive, got {p['klip_contrast_nbranch']}"
        )
    p["klip_contrast_theta_step"] = float(p["klip_contrast_theta_step"])
    p["klip_contrast_inject_factor"] = float(p["klip_contrast_inject_factor"])
    if p["klip_contrast_inject_contrast"] is not None:
        p["klip_contrast_inject_contrast"] = float(p["klip_contrast_inject_contrast"])
    return p


def run_klip_from_config(params, config_source_path=None):
    """Validate config and run :func:`klip_main` for each camera."""
    missing = adi.check_adi_config(params)
    if missing:
        raise ValueError(f"config missing or invalid keys: {missing}")
    data_dir = params["data_dir"].strip()

    for camera in list(params["cameras"]):
        try:
            run = build_klip_run_params(
                params, camera, config_source_path=config_source_path
            )
            klip_main(run)
        except Exception:
            log.exception("Error in KLIP for %s %s", data_dir, camera)


def cli_klip(argv=None):
    """CLI entry: one or more KLIP config paths."""
    parser = argparse.ArgumentParser(
        description="Run the pyKLIP ADI pipeline from config file(s)."
    )
    parser.add_argument(
        "configs",
        nargs="+",
        metavar="CONF",
        help="KLIP config file(s), e.g. proc/conf_ex/conf_klip_ex.txt",
    )
    args = parser.parse_args(argv)
    _ensure_stderr_logging()
    for cfg_path in args.configs:
        params = adi.read_adi_config(cfg_path)
        log.info("=> Config: %s", cfg_path)
        try:
            run_klip_from_config(params, config_source_path=cfg_path)
        except ValueError as e:
            log.exception("%s: %s", cfg_path, e)
            raise SystemExit(1) from e


########### Logger Setup ##############


def _pkg_logger():
    return logging.getLogger("tools4magaox.proc")


def _ensure_stderr_logging():
    pkg = _pkg_logger()
    if pkg.handlers:
        return
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    pkg.addHandler(sh)
    pkg.setLevel(logging.INFO)
    pkg.propagate = False


def _configure_klip_logging(klip_dir):
    """Log to ``{klip_dir}/klip.log`` and stderr (including ADI step logs)."""
    os.makedirs(klip_dir, exist_ok=True)
    log_path = os.path.join(klip_dir, KLIP_LOG_NAME)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    pkg = _pkg_logger()
    for h in list(pkg.handlers):
        pkg.removeHandler(h)
        h.close()
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    pkg.addHandler(fh)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    pkg.addHandler(sh)
    pkg.setLevel(logging.INFO)
    pkg.propagate = False
    log.info("KLIP log file: %s", log_path)


def _copy_klip_config(config_source_path, klip_dir):
    if not config_source_path:
        return
    src = os.path.abspath(os.fspath(config_source_path))
    if not os.path.isfile(src):
        return
    os.makedirs(klip_dir, exist_ok=True)
    dst = os.path.join(klip_dir, KLIP_CONFIG_SNAPSHOT_NAME)
    shutil.copy2(src, dst)
    log.info("Saved config snapshot: %s", dst)


if __name__ == "__main__":
    cli_klip()
