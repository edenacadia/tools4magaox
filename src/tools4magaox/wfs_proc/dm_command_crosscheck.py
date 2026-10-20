# dm_command_crosscheck.py
# Cross-check what the modal reconstructor returns as a DM *command*
# (native cacao DMmodes units — no dm_units_to_nm applied).
#
# The loop_reconstruction pipeline does:
#   residual -> modesWFS (MODENORM) -> coeffs -> DMmodes -> * dm_units_to_nm * opd_factor
#
# This module verifies the middle of that chain in native DM units, and reports
# how nm/OPD scaling choices would reinterpret the result. It does **not** assume
# that DMmodes are microns; that is left as a comparison to the RM poke amplitude.

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from astropy.io import fits

from tools4magaox.wfs_proc.loop_reconstruction import (
    load_reconstructor,
    project_modal_coeffs,
    read_loop_recon_config,
)

log = logging.getLogger(__name__)

DEFAULT_CALIB = (
    "/srv/nas/magaox_rawdata/rtc/cacao/tweeter-vispyr/tweeter-vispyr-calibs/lco_1564modes_20220418_224654"
)
DEFAULT_AMPL_FILE = (
    "/srv/nas/magaox_rawdata/rtc/cacao_pre20230823/tweeter/tweeter001/"
    "fps.acqlin_zRM-1.datadir/fps/acqlin_zRM-1.ampl.setval.txt"
)


def _masked_rms(arr, mask) -> float:
    vals = np.asarray(arr, dtype=np.float64)[mask > 0]
    return float(np.sqrt(np.mean(vals**2)))


def _masked_corr(a, b, mask) -> float:
    av = np.asarray(a, dtype=np.float64)[mask > 0]
    bv = np.asarray(b, dtype=np.float64)[mask > 0]
    if av.size < 2 or np.std(av) == 0 or np.std(bv) == 0:
        return float("nan")
    return float(np.corrcoef(av, bv)[0, 1])


def _read_rm_ampl(path=DEFAULT_AMPL_FILE) -> float | None:
    p = Path(path)
    if not p.is_file():
        return None
    # first token is the float; rest is cacao commentary
    tok = p.read_text().strip().split()[0]
    try:
        return float(tok)
    except ValueError:
        return None


def native_dm_from_residual(residual, recon) -> np.ndarray:
    """
    Map a WFS residual to a DM command in **native DMmodes units**
    (no dm_units_to_nm / opd_factor).
    """
    coeffs = project_modal_coeffs(np.asarray(residual, dtype=np.float32), recon)
    dm = coeffs @ recon["dm_flat"]
    dm = dm.reshape((-1,) + recon["dm_shape"]) * recon["dm_mask"]
    return dm.astype(np.float32)


def crosscheck_single_mode(recon, modes_wfs, dm_modes, mode_index: int) -> dict:
    """Inject modesWFS[k] and compare reconstructed DM command to DMmodes[k]."""
    k = int(mode_index)
    mask = recon["dm_mask"]
    residual = modes_wfs[k : k + 1]
    coeffs = project_modal_coeffs(residual, recon)[0]
    rec = native_dm_from_residual(residual, recon)[0]
    truth = np.asarray(dm_modes[k], dtype=np.float32) * mask
    return {
        "mode_index": k,
        "coeff_k": float(coeffs[k]),
        "coeff_rms_all": float(np.sqrt(np.mean(coeffs**2))),
        "truth_rms": _masked_rms(truth, mask),
        "rec_rms": _masked_rms(rec, mask),
        "rms_ratio_rec_over_truth": _masked_rms(rec, mask)
        / (_masked_rms(truth, mask) + 1e-30),
        "corr_with_DMmode": _masked_corr(rec, truth, mask),
        "rel_l2_err": float(
            np.linalg.norm((rec - truth)[mask > 0])
            / (np.linalg.norm(truth[mask > 0]) + 1e-30)
        ),
    }


def crosscheck_random_dm_command(
    recon, modes_wfs, dm_modes, *, n_modes=50, amp=0.01, seed=0
) -> dict:
    """
    Build a random DM command in the span of the first ``n_modes`` DMmodes,
    synthesize the matching WFS residual from modesWFS, reconstruct, compare.
    """
    rng = np.random.default_rng(seed)
    n_modes = min(int(n_modes), recon["nmodes"], dm_modes.shape[0], modes_wfs.shape[0])
    a = rng.normal(size=n_modes).astype(np.float32) * float(amp)
    mask = recon["dm_mask"]
    truth = np.tensordot(a, dm_modes[:n_modes], axes=(0, 0)) * mask
    residual = np.tensordot(a, modes_wfs[:n_modes], axes=(0, 0))
    rec = native_dm_from_residual(residual[None], recon)[0]
    return {
        "n_modes": n_modes,
        "amp": float(amp),
        "seed": int(seed),
        "truth_rms": _masked_rms(truth, mask),
        "rec_rms": _masked_rms(rec, mask),
        "corr": _masked_corr(rec, truth, mask),
        "rel_l2_err": float(
            np.linalg.norm((rec - truth)[mask > 0])
            / (np.linalg.norm(truth[mask > 0]) + 1e-30)
        ),
        "truth": truth,
        "rec": rec,
        "coeffs_true": a,
    }


def scale_interpretation(native_rms: float, rm_ampl: float | None) -> dict:
    """
    Show how native DM-unit RMS would convert under common unit assumptions.
    """
    out = {
        "native_dm_rms": float(native_rms),
        "as_nm_if_native_is_um_surface": float(native_rms * 1000.0),
        "as_nm_opd_if_native_is_um_surface": float(native_rms * 1000.0 * 2.0),
        "as_nm_if_native_is_nm_surface": float(native_rms),
        "as_nm_opd_if_native_is_nm_surface": float(native_rms * 2.0),
        "rm_ampl": rm_ampl,
    }
    if rm_ampl is not None and abs(native_rms) > 0:
        out["native_rms_over_rm_ampl"] = float(native_rms / rm_ampl)
        out["note"] = (
            "If RM ampl is in microns of surface and a unit modal coefficient "
            "corresponds to ~1 native DM-unit RMS, then dm_units_to_nm=1000 is "
            "appropriate only when native units are microns."
        )
    return out


def run_crosscheck(params: dict | None = None) -> dict:
    """
    Run the full DM-command cross-check suite.

    ``params`` may be a loop-recon config dict (uses cacao_calib_dir / aocalib_set)
    or None for the default tweeter-vispyr calib archive. Scaling kwargs are forced
    to identity so results are in native DM units.
    """
    params = dict(params or {})
    params.setdefault("cacao_calib_dir", DEFAULT_CALIB)
    params["dm_units_to_nm"] = 1.0
    params["opd_factor"] = 1.0
    params.setdefault("recon_sign", 1.0)
    params.setdefault("recon_method", "modenorm")

    recon = load_reconstructor(params)
    modes_wfs = np.asarray(
        fits.getdata(recon["paths"]["modes_wfs_path"]), dtype=np.float32
    )
    dm_modes = np.asarray(
        fits.getdata(recon["paths"]["dm_modes_path"]), dtype=np.float32
    )
    rm_ampl = _read_rm_ampl(params.get("rm_ampl_file", DEFAULT_AMPL_FILE))

    mode_list = params.get("crosscheck_modes", [0, 1, 10, 50, 100])
    single = [
        crosscheck_single_mode(recon, modes_wfs, dm_modes, k) for k in mode_list
    ]

    random = crosscheck_random_dm_command(
        recon,
        modes_wfs,
        dm_modes,
        n_modes=int(params.get("crosscheck_n_modes", 50)),
        amp=float(params.get("crosscheck_amp", 0.01)),
        seed=int(params.get("crosscheck_seed", 0)),
    )

    # Unit mode (c=1) native RMS for scale table: use mode 0 truth RMS
    unit_rms = single[0]["truth_rms"] if single else float("nan")

    report = {
        "calib_paths": recon["paths"],
        "nmodes": recon["nmodes"],
        "dm_shape": recon["dm_shape"],
        "recon_method": recon["method"],
        "rm_ampl": rm_ampl,
        "single_mode": single,
        "random_command": {
            k: v
            for k, v in random.items()
            if k not in ("truth", "rec", "coeffs_true")
        },
        "scale_interpretation_for_unit_mode_rms": scale_interpretation(
            unit_rms, rm_ampl
        ),
        "scale_interpretation_for_random_rec_rms": scale_interpretation(
            random["rec_rms"], rm_ampl
        ),
        "_arrays": {
            "random_truth": random["truth"],
            "random_rec": random["rec"],
            "dm_mask": recon["dm_mask"],
        },
    }
    return report


def print_report(report: dict) -> None:
    print("=== DM command cross-check (native DMmodes units) ===")
    print(f"modesWFS: {report['calib_paths']['modes_wfs_path']}")
    print(f"DMmodes:  {report['calib_paths']['dm_modes_path']}")
    print(f"nmodes={report['nmodes']}  method={report['recon_method']}")
    if report["rm_ampl"] is not None:
        print(f"RM poke ampl (acqlin_zRM) = {report['rm_ampl']}")
    print()
    print("Single-mode injection (WFS = modesWFS[k] -> reconstruct DM):")
    print(
        f"  {'k':>5} {'c[k]':>10} {'truth_rms':>10} {'rec_rms':>10} "
        f"{'ratio':>8} {'corr':>8} {'rel_err':>8}"
    )
    for row in report["single_mode"]:
        print(
            f"  {row['mode_index']:5d} {row['coeff_k']:10.6f} "
            f"{row['truth_rms']:10.4f} {row['rec_rms']:10.4f} "
            f"{row['rms_ratio_rec_over_truth']:8.4f} "
            f"{row['corr_with_DMmode']:8.4f} {row['rel_l2_err']:8.2e}"
        )
    print()
    rc = report["random_command"]
    print(
        f"Random DM command in span of first {rc['n_modes']} modes "
        f"(amp={rc['amp']}):"
    )
    print(
        f"  truth_rms={rc['truth_rms']:.6f}  rec_rms={rc['rec_rms']:.6f}  "
        f"corr={rc['corr']:.6f}  rel_l2_err={rc['rel_l2_err']:.4e}"
    )
    print()
    print("Scale interpretation (if you multiply native units by dm_units_to_nm):")
    for label, key in (
        ("unit mode-0 DMmodes RMS", "scale_interpretation_for_unit_mode_rms"),
        ("random-command recovered RMS", "scale_interpretation_for_random_rec_rms"),
    ):
        s = report[key]
        print(f"  [{label}] native_rms={s['native_dm_rms']:.6g}")
        print(
            f"    if native=µm surface → {s['as_nm_if_native_is_um_surface']:.4g} nm "
            f"surface, {s['as_nm_opd_if_native_is_um_surface']:.4g} nm OPD (×2)"
        )
        print(
            f"    if native=nm surface → {s['as_nm_if_native_is_nm_surface']:.4g} nm "
            f"surface, {s['as_nm_opd_if_native_is_nm_surface']:.4g} nm OPD (×2)"
        )
        if s.get("native_rms_over_rm_ampl") is not None:
            print(
                f"    native_rms / RM_ampl({s['rm_ampl']}) = "
                f"{s['native_rms_over_rm_ampl']:.4g}"
            )


def save_report(report: dict, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    serializable = {
        k: v for k, v in report.items() if k != "_arrays"
    }
    with open(output_dir / "dm_command_crosscheck.json", "w", encoding="utf-8") as fh:
        json.dump(serializable, fh, indent=2)

    arrays = report.get("_arrays") or {}
    if "random_truth" in arrays:
        fits.PrimaryHDU(arrays["random_truth"]).writeto(
            output_dir / "crosscheck_random_truth_dm.fits", overwrite=True
        )
        fits.PrimaryHDU(arrays["random_rec"]).writeto(
            output_dir / "crosscheck_random_rec_dm.fits", overwrite=True
        )
        resid = (arrays["random_rec"] - arrays["random_truth"]) * arrays["dm_mask"]
        fits.PrimaryHDU(resid.astype(np.float32)).writeto(
            output_dir / "crosscheck_random_resid_dm.fits", overwrite=True
        )
    log.info("Wrote cross-check products under %s", output_dir)


def cli(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Cross-check modal WFS→DM reconstruction in native DMmodes units "
            "(no dm_units_to_nm)."
        )
    )
    parser.add_argument(
        "--config",
        help="Optional loop-recon config (uses cacao_calib_dir / aocalib_set)",
    )
    parser.add_argument(
        "--calib-dir",
        default=DEFAULT_CALIB,
        help="Leaf cacao calib archive directory (or parent if --aocalib-set is set)",
    )
    parser.add_argument(
        "--aocalib-set",
        default=None,
        help="Optional subdirectory under --calib-dir",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/eden/data/wfs_proc/dm_command_crosscheck",
        help="Directory for JSON + FITS diagnostic maps",
    )
    parser.add_argument(
        "--modes",
        default="0,1,10,50,100",
        help="Comma-separated mode indices for single-mode tests",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.config:
        params = read_loop_recon_config(args.config)
    else:
        params = {"cacao_calib_dir": args.calib_dir}
        if args.aocalib_set:
            params["aocalib_set"] = args.aocalib_set
    params["crosscheck_modes"] = [int(x) for x in args.modes.split(",") if x.strip()]

    report = run_crosscheck(params)
    print_report(report)
    save_report(report, Path(args.output_dir))
    return report


if __name__ == "__main__":
    cli()
