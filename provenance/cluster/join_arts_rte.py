"""Join the per-(variant, column) flux files into one file per model and case, variant x col x level.

    python cluster/join_arts_rte.py arts rfmip
"""

import re
import sys
from pathlib import Path

import xarray as xr

gas, case = sys.argv[1:3]
folder = Path(__file__).resolve().parent.parent / "data" / "arts_rte"
pattern = re.compile(rf"fluxes_{gas}-highres_{case}_v(\d+)_c(\d+)-(\d+)\.nc")

by_variant = {}
for path in sorted(folder.glob(f"fluxes_{gas}-highres_{case}_v*_c*.nc")):
    match = pattern.fullmatch(path.name)
    if match is None:
        continue
    variant, start, stop = map(int, match.groups())
    ds = xr.open_dataset(path)
    ds = ds.expand_dims("col") if "col" not in ds.dims else ds
    by_variant.setdefault(variant, []).append(ds.assign_coords(col=range(start, stop)))

joined = xr.concat(
    [xr.concat(parts, dim="col").sortby("col") for _, parts in sorted(by_variant.items())],
    dim=xr.DataArray(sorted(by_variant), dims="variant", name="variant"),
    join="outer",
)
for variant in joined.variant.values:
    print(f"variant {variant}: {int(joined.sel(variant=variant)['lw_flux_up'].notnull().all('level').sum())} columns")
joined = joined.transpose("variant", "col", "level")
joined.to_netcdf(folder / f"fluxes_{gas}-highres_{case}.nc")
print(f"wrote {folder / f'fluxes_{gas}-highres_{case}.nc'}: {dict(joined.sizes)}")
