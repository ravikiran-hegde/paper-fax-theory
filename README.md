# FAX paper figures

Contains the data products and the code that produces the paper figures.
Model training and the reference calculations behind the training are not
included; their outputs (the trained FAX models) are included.

## Reproduce the figures

From this folder, with the dependencies below installed:

    python paper_figures.py

This writes all figures to `figures/` as PDF and PNG.

## Contents

| path | what |
|---|---|
| `paper_figures.py` | all figures|
| `linebyline.py` | single-line Voigt/Gaussian/Lorentzian model built from the ARTS catalogue (Figures 1-3, B1, D1) |
| `style.mplstyle` | matplotlib style for all figures |
| `figures/` | PDF and PNG |
| `data/fax_models/` | trained FAX gas optics: 1e5-frequency LW and SW models, and the two 5 cm-1 zoom models (720-725 and 5200-5205 cm-1, 10001 points) |
| `data/states/` | atmospheric states: RFMIP (100 columns, 18 experiments) and the moist adiabats (Ts 280-330 K, 1x and 2x CO2) |
| `data/fluxes/` | broadband fluxes from ARTS line by line and from FAX, both through the same RTE pipeline: RFMIP experiments 0-2 and the moist adiabats |
| `data/SHA256SUMS` | checksums of the data files |
| `provenance/` | the scripts that made the flux and state products |
| `environment/` | conda environment exports, pip freeze, package versions |

### Figures

| file | figure | content |
|---|---|---|
| `line_shapes_and_regimes` | Figure 1 | (a) pressure and line-centre wavenumber at which the Gaussian or the Lorentzian approximates the Voigt profile within 1% and 10%; (b)-(e) Gaussian, Lorentzian and Voigt profiles of a single line as pressure, line position and temperature change |
| `sw_pressure_reciprocal_only` | Figure 2 | pressure factor of a single H2O line at line centre and two distances from it: cross section relative to its value at the reference pressure, and d ln(sigma) / d ln(p); LBL values against Eq. 22 |
| `co2_temperature_rational` | Figure 3 | temperature factor of a single CO2 line at line centre and two distances from it: cross section relative to its value at the reference temperature, and d ln(sigma) / dT; LBL values against Eq. 31 fitted at each wavenumber |
| `fax_accuracy_lw_sw` | Figure 4 | absorption coefficient from ARTS and the FAX error, log10 of FAX over ARTS, at 3 hPa / 250 K, 250 hPa / 220 K and 950 hPa / 280 K, with 5 cm-1 zooms at 720-725 and 5200-5205 cm-1 and the distribution of all errors |
| `flux_and_forcing_errors` | Figure 5 | errors (FAX - ARTS) through the column for the 100 present-day RFMIP columns: longwave and shortwave net flux, and net forcing from quadrupling CO2 relative to pre-industrial; histograms with bias and RMS error |
| `heating_rate_errors` | Figure 6 | longwave and shortwave heating rates from ARTS beside the FAX errors, for the 100 present-day RFMIP columns |
| `line_isolation_vs_pressure` | Figure B1 | mean number of neighbouring lines within one Voigt half-width, against pressure, for H2O, CO2, O3 and CH4 |
| `fax_error_vs_cross_section_and_line_position` | Figure D1 | FAX error by species for the three states of Figure 4, against the ARTS cross section and against the distance from the line centre in Voigt half-widths |
| `moist_adiabat_forcing_feedback` | Figure E1 | 2xCO2 forcing, clear-sky feedback parameter and equilibrium climate sensitivity of moist adiabats against surface temperature, FAX against ARTS |

Figure numbers are those of the paper (B1, D1 and E1 are in Appendices B, D and E). The `# %%`
sections of `paper_figures.py` follow the same numbering and order.

## External dependencies (independently available, not included)

- **ARTS** 3.0.0dev10 with its Python interface `pyarts3`: tag `v3.0.0dev10` of
  https://github.com/atmtools/arts (built locally from commit 3ede0b89c). Used for the
  line-by-line cross sections (Figures 1-4, B1, D1) and for the ARTS fluxes.
- **ARTS catalogue and xml data**, `arts-cat-data` and `arts-xml-data` version 3.0.0dev10, downloaded
  by `pyarts.data.download()` at the top of `paper_figures.py` (cached in `~/.cache/arts`). This
  contains the HITRAN-based line catalogue, the MT_CKD continua used through ARTS tags
  (e.g. `CO2-CKDMT252`, `H2O-SelfContCKDMT430`), collision-induced absorption and the halocarbon
  cross sections (XFIT).
- **artsfax** (the FAX gas optics package), https://github.com/ravikiran-hegde/fax
  (version 0.2.0). Its `data/` folder is not needed by `paper_figures.py`: the trained models are
  in `data/fax_models/`, and FAX carries its MT_CKD 4.3 continuum coefficients inside them.
- **Python** 3.14 with numpy, scipy, xarray, netCDF4 and matplotlib; exact versions in
  `environment/versions.txt` and `environment/conda-pyarts-latest.yml`.

## How the data products were made

- **FAX models** (`data/fax_models/`): trained with artsfax, configuration `atmospheric_nolog`
  (shifted reciprocal-Laurent pressure form, rational temperature form, reference 100 hPa / 240 K,
  2000 atmospheric training states, relevance floor), MT_CKD 4.3 water-vapour continuum. The
  high-resolution models are artsfax's `data/ff/gas_optics_Highres_*`; the zoom models
  were trained the same way on 0.0005 cm-1 grids.
- **RFMIP states**: `rfmip-states.nc` from rte-examples
  (https://github.com/earth-system-radiation/rte-examples), unchanged.
- **Moist adiabats**: `provenance/make_moist_adiabats.py` (env `environment/conda-rtlab.yml`:
  metpy 1.7.1, typhon 0.10.0). Pseudo-adiabat to a 200 K isothermal stratosphere, RH 0.8, RCEMIP
  ozone, Ts 280-330 K in 1 K steps, CO2 280 and 560 ppm. Uses `provenance/atmosphere.py`.
- **Fluxes** (`data/fluxes/`): `provenance/arts_rte_fluxes.py`, which runs artsfax's
  `examples/rte_example.py` pipeline (RTE solver, trapezoid weights on the 1e5-point grids, July 2008
  solar spectrum, Stamnes Rayleigh) with either the trained FAX models or ARTS line by line on the
  same species and tags. Set `ARTSFAX` to the artsfax checkout; it reads the FAX models from
  `$ARTSFAX/data/ff`, identical to `data/fax_models/` (see `data/SHA256SUMS`).
  - ARTS fluxes: computed with `provenance/cluster/arts_rte_array.sh`
    (SLURM array, one node per 8 columns, 8 processes x 16 threads), joined with
    `provenance/cluster/join_arts_rte.py`; tested first with `provenance/cluster/test_case.sh` /
    `test_job.sh`.
  - FAX fluxes: computed with the models in `data/fax_models/`.

## Notes

- Solar fluxes are computed at 1361 W m-2 and scaled to each case's total solar irradiance in
  `paper_figures.py`.
- The flux figures compare FAX with ARTS through the identical pipeline, so their differences are
  the gas optics alone.
