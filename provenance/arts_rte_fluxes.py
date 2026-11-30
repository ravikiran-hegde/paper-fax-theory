"""High-resolution ARTS or FAX fluxes through one and the same pipeline.

artsfax/examples/rte_example.py --gas-optics fax-highres, with the gas optics either the trained FAX
model or ARTS line by line on the species and tags FAX was trained on. Frequency grid, quadrature
weights, solar spectrum, Rayleigh cross section, layer optics and RTE solver are shared, so any
difference between the two is the fit itself.

ARTS is slow on 2 x 1e5 frequencies, so the cluster runs it in column slices (cluster/*.sh):

    python arts_rte_fluxes.py --gas-optics arts --case rfmip --variant 0 --columns 0:10
    python arts_rte_fluxes.py --gas-optics fax --case rce --stride 50   # quick test on every 50th frequency
"""

import argparse
import importlib.util
import os
import time
from pathlib import Path

import xarray as xr
from artsfax.gas_optics import GasOptics

ARTSFAX = Path(os.environ.get("ARTSFAX", Path(__file__).resolve().parent.parent / "artsfax"))
spec = importlib.util.spec_from_file_location("rte_example", ARTSFAX / "examples" / "rte_example.py")
rte_example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rte_example)
rte_example.CASE_FILES["moist"] = Path(__file__).resolve().parent.parent / "data" / "states" / "moist-adiabat-states.nc"  # make_moist_adiabats.py

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gas-optics", choices=("arts", "fax"), default="arts")
parser.add_argument("--case", choices=sorted(rte_example.CASE_FILES), default="rfmip")
parser.add_argument("--variant", type=int, default=None)
parser.add_argument("--columns", type=str, default=None, help="index or start:stop")
parser.add_argument("--frequency-chunk", type=int, default=10000)
parser.add_argument("--stride", type=int, default=1, help="every n-th frequency only, for tests")
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "fluxes")
args = parser.parse_args()
rte_example.setup_logging()

atm = xr.open_dataset(rte_example.CASE_FILES[args.case])
if args.variant is not None:
    atm = atm.isel(variant=args.variant)
if args.columns is not None:
    atm = atm.isel(col=rte_example.parse_columns(args.columns))
atm = atm.load()

start = time.time()
fluxes = []
for band in ("LW", "SW"):
    fax, aux = rte_example.build_highres_gas_optics(band)  # grid, weights, sun and Rayleigh of the FAX run
    if args.stride > 1:
        every = slice(None, None, args.stride)
        fax = rte_example.frequency_chunk_gas_optics(fax, every)
        aux = aux.isel(frequency=every)
        aux["weights_hz"] = aux["weights_hz"] * args.stride
    tags = rte_example.build_species_tag_map(band)
    total = None
    for i in range(0, aux.sizes["frequency"], args.frequency_chunk):
        chunk = slice(i, i + args.frequency_chunk)
        aux_chunk = aux.isel(frequency=chunk)
        if args.gas_optics == "arts":  # ARTS absorbers cannot be sliced, so one per chunk
            gas_optics = GasOptics.from_arts_tags(tags, frequency_grid=aux_chunk["frequency"].values)
        else:
            gas_optics = rte_example.frequency_chunk_gas_optics(fax, chunk)
        part = rte_example.compute_fluxes(atm, band, gas_optics, aux_chunk, aux_chunk.sizes["frequency"])
        part = part.drop_dims("frequency", errors="ignore")  # broadband only
        total = part if total is None else total + part
        print(band, i, aux.sizes["frequency"], f"{time.time() - start:.0f} s", flush=True)
    fluxes.append(total)
fluxes = xr.merge(fluxes, compat="equals", join="outer")
rte_example.add_net_flux(fluxes)
fluxes.attrs.update(gas_optics=args.gas_optics, stride=args.stride, seconds=time.time() - start)
print(f"fluxes in {time.time() - start:.0f} s")

name = f"fluxes_{args.gas_optics}-highres_{args.case}"
if args.variant is not None:
    name += f"_v{args.variant:03d}"
if args.columns is not None:
    name += f"_c{args.columns.replace(':', '-')}"
if args.stride > 1:
    name += f"_s{args.stride}"
args.out.mkdir(parents=True, exist_ok=True)
fluxes.to_netcdf(args.out / f"{name}.nc")
print(f"wrote {args.out / name}.nc")
