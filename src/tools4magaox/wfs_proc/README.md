# wfs_proc

Tools for processing MagAO-X wavefront-sensor telemetry.

## loop_reconstruction

Reconstruct open-loop wavefronts (nm OPD on the tweeter DM grid) from `camwfs` xrif frames and a cacao AO calibration set.

### Pipeline

1. **Load WFS frames** — select xrif files for a UTC time window (`t_start` + `duration_s` or `t_end`), read with `fixr`, keep frames whose acquisition times fall in the window.
2. **WFS → delta wavefront** — dark subtract, apply `wfsmask`, flux-normalize, subtract `wfsref`, project onto `CMmodesWFS` (`modenorm` = cacao `MODENORM`), map coefficients through `CMmodesDM`, scale to nm OPD. Legacy `aol1_*` names are still resolved if present.
3. **Integrate** — sum consecutive delta wavefronts over `integration_time_s` (default 10 s) to form the full wavefront per window.

### Run

```bash
python -m tools4magaox.wfs_proc.loop_reconstruction path/to/conf.txt
```

See [conf_ex/conf_loop_recon_ex.txt](conf_ex/conf_loop_recon_ex.txt) for a filled example using the NAS paths:

- WFS: `/srv/nas/magaox_rawdata/rtc/rawimages/camwfs/`
- cacao: `/srv/nas/magaox_rawdata/rtc/cacao/tweeter-vispyr/tweeter-vispyr-calibs/lco_1564modes_20220418_224654/`
- darks: `/srv/nas/magaox_rawdata/rtc/calib/camwfs-dark/`

### Outputs

Written under `output_dir`:

| file | contents |
|------|----------|
| `full_wf_nm.fits` | Integrated wavefront cubes `(M, 50, 50)` in nm OPD |
| `modal_coeffs.fits` | Per-frame modal coefficients `(N, nmodes)` |
| `delta_wf_nm.fits` | Optional per-frame deltas |
| `times.txt` | Frame and window timestamps |
| `provenance.txt` | Dark + calib paths used |
| `loop_recon_config.txt` | Snapshot of the input config |
| `loop_recon.log` | Run log |

### Notes

- The camwfs archive is a flat directory (~1.5e6 files). Set `wfs_index_cache` so the first scan is reused.
- Modern cacao archives use `CMmodesWFS` / `CMmodesDM` (what live `wfs2cmodeval` / `mvalC2dm` load). The loader picks the first existing candidate and requires matching mode counts.
- `opd_nm_to_phase(opd_nm, wavelength_m)` converts nm OPD to radians.
- `dm_units_to_nm` (default 1000) assumes native `DMmodes`/`CMmodesDM` units are microns of surface. That is configurable and should be checked with the DM-command cross-check below.

## dm_command_crosscheck

Verify WFS→DM reconstruction in **native `DMmodes` units** (no `dm_units_to_nm`), then show how µm-vs-nm assumptions reinterpret the result.

```bash
PYTHONPATH=src python -m tools4magaox.wfs_proc.dm_command_crosscheck \
  --calib-dir /srv/nas/magaox_rawdata/rtc/cacao/tweeter-vispyr/tweeter-vispyr-calibs/lco_1564modes_20220418_224654 \
  --output-dir /home/eden/data/wfs_proc/dm_command_crosscheck
```

Also see `/home/eden/code/wfs_reconstruction/dm_command_crosscheck.ipynb`.
