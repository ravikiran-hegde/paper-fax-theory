"""Tropical moist adiabats at fixed relative humidity, Ts = 280-330 K, at 1x and 2x pre-industrial CO2.

Pressure grid, humidity (RH 0.8, held constant above the cold point) and RCEMIP ozone from
bilinear/atmosphere.py. Temperature is metpy's pseudo-adiabat integrated in pressure, capped at a
200 K isothermal stratosphere: the bilinear adiabat steps in a standard-atmosphere height, too thin
for warm columns, so its tropopause runs off the top of the grid above about 320 K. Written in the
rte-examples layout of rce-states.nc, so the flux pipeline reads it as another case. Needs typhon
and metpy (env rtlab):

    python make_moist_adiabats.py
"""

import sys
from pathlib import Path

import metpy.calc as mpcalc
import numpy as np
import xarray as xr
from metpy.units import units

sys.path.insert(0, str(Path(__file__).resolve().parent))  # atmosphere.py from the bilinear project, copied here
from atmosphere import _calc_rcemip_ozone, _calc_rh, _get_log_linear_pgrid  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "states" / "moist-adiabat-states.nc"
TS = np.arange(280.0, 330.5, 1.0)
CO2 = [280e-6, 560e-6]
RH, T_COLD_POINT = 0.8, 200.0
GASES = {"ch4": 1.94e-6, "n2o": 0.339e-6, "n2": 0.7808, "o2": 0.2095, "co": 0.0}  # as rce-states.nc

p_level = _get_log_linear_pgrid(1000e2, 10.0, 128)
p_layer = np.exp(0.5 * (np.log(p_level[1:]) + np.log(p_level[:-1])))
columns = []
for Ts in TS:
    temperature = {}
    for name, p in (("level", p_level), ("layer", p_layer)):
        T = mpcalc.moist_lapse(p * units.Pa, Ts * units.K, p_level[0] * units.Pa).m
        temperature[name] = np.maximum(T, T_COLD_POINT)
    columns.append(
        xr.Dataset(
            {
                "pres_level": ("level", p_level),
                "pres_layer": ("layer", p_layer),
                "temp_level": ("level", temperature["level"]),
                "temp_layer": ("layer", temperature["layer"]),
                "h2o": ("layer", _calc_rh(p_layer, temperature["layer"], None, rh=RH, p_limit=True)),
                "o3": ("layer", _calc_rcemip_ozone(p_layer)),
                "surface_temperature": Ts,
            }
        )
    )
base = xr.concat(columns, dim="col")
ds = xr.concat([base.assign(co2=c) for c in CO2], dim="variant")
for name in ("pres_level", "pres_layer"):
    ds[name] = ds[name].isel(variant=0)
for name, vmr in GASES.items():
    ds[name] = ("variant", np.full(len(CO2), vmr))
ds["co2"] = ("variant", CO2)
ds["surface_emissivity"] = xr.ones_like(ds["surface_temperature"])
ds["surface_albedo"] = xr.zeros_like(ds["surface_temperature"])
ds["solar_zenith_angle"] = xr.full_like(ds["surface_temperature"], np.degrees(np.arccos(2 / 3)))
ds["total_solar_irradiance"] = 1360.8
ds["expt_names"] = ("variant", ["PI CO2", "2xCO2"])
ds.attrs.update(description=__doc__.split("\n")[0], relative_humidity=RH, cold_point_temperature=T_COLD_POINT)
ds = ds.transpose("variant", "layer", "level", "col")
OUT.parent.mkdir(exist_ok=True)
ds.to_netcdf(OUT)
print(f"wrote {OUT}: {dict(ds.sizes)}")
