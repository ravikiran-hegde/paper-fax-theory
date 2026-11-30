import numpy as np
import typhon as ty
import xarray as xr


def _get_quadratic_pgrid(surface_pressure=1000e2, top_pressure=1.0, num=128):
    r"""Return a pressure grid with quadratically spaced levels.
    The pressure for every level ``i`` ([0, N]) is given by:

    .. math::
      ln(p/p_\mathrm{t}) = -\frac{\ln(p_\mathrm{s}/p_\mathrm{t})}{2}
        \left(\frac{i^2}{N^2} + \frac{i}{N}\right)
        + \ln(p_\mathrm{s}/p_\mathrm{t})

    Parameters:
        surface_pressure (float): Pressure of the lowest first grid point [Pa].
        top_pressure (float): Pressure at the highest last grid point [Pa].
        num (int): Number of grid points.

    Returns:
        ndarray: Pressure grid [Pa].
    """
    i = np.linspace(0, 1, num)
    lnp = np.log(surface_pressure / top_pressure)

    return np.exp(-lnp / 2 * (i**2 + i) + lnp) * top_pressure


def _get_log_linear_pgrid(surface_pressure=1000e2, top_pressure=1.0, num=128):
    """Uniform spacing in log-pressure space."""
    ln_p = np.linspace(np.log(surface_pressure), np.log(top_pressure), num)
    return np.exp(ln_p)


def _get_stretched_pgrid(
    surface_pressure=1000e2, top_pressure=1.0, num=128, surface_stretch=1.5
):
    """Log-linear with optional stretching near surface."""
    # Tanh stretching: more points near surface, but gentler than quadratic
    s = np.tanh(np.linspace(0, 1, num) * np.pi / 2) ** surface_stretch
    ln_p = np.log(top_pressure) + s * (np.log(surface_pressure) - np.log(top_pressure))
    return np.exp(ln_p)


def _calc_rcemip_ozone(plev, g1=3.6478, g2=0.83209, g3=11.3515):
    r"""Compute the ozone volumetric mixing ratio from pressure.

    .. math::
        O_3 = g_1 \cdot p^{g_2} e^\frac{-p}{g_3}

    Parameters:
        plev (ndarray): Atmospheric pressure [Pa].
        g1, g2, g3 (float): Fitting parameters for gamma distribution
            according to Wing et al. (2017).

    Returns:
          ndarray: Ozone profile [VMR].

    Reference:
        Wing et al., 2017, Radiative-Convective Equilibrium Model
        Intercomparison Project

    """
    p = plev / 100
    return g1 * p**g2 * np.exp(-p / g3) * 1e-6


def _calc_rcemip_humidity(z, q0=18.65, qt=1e-11, zt=15000, zq1=4000, zq2=7500):
    r"""Compute the water vapor volumetric mixing ratio as function of height.

    .. math::
        \mathrm{H_2O} = q_0
          \exp\left(-\frac{z}{z_{q1}}\right)
          \exp\left[\left(-\frac{z}{z_{q2}}\right)^2\right]

    Parameters:
        z (ndarray): Height [m].
        q0 (float): Specific humidity at the surface [g/kg].
        qt (float): Specific humidity in the stratosphere [g/kg].
        zt (float): Troposphere height [m].
        zq1, zq2 (float): Shape parameters.

    Returns:
        ndarray: Absolute humidity [VMR].

    Reference:
        Wing et al., 2017, Radiative-Convective Equilibrium Model
        Intercomparison Project

    """
    q = q0 * np.exp(-z / zq1) * np.exp(-((z / zq2) ** 2))

    q[z > zt] = qt

    return ty.physics.specific_humidity2vmr(q * 1e-3)


def _calc_standard_t(z, coordinates="height"):
    """International Standard Atmosphere (ISA) temperature profile.

    The temperature profile is defined between 0-85 km (1089 h-0.004 hPa).
    Values exceeding this range are linearly interpolated.

    Parameters:
        z (float or ndarray): Geopotential height above MSL [m]
            or pressure [Pa] (see ``coordinates``).
        coordinates (str): Either 'height' or 'pressure'.

    Returns:
        ndarray: Atmospheric temperature [K].
    """
    from scipy.interpolate import PchipInterpolator as interp

    h = np.array([-610, 11000, 20000, 32000, 47000, 51000, 71000, 84852])
    p = np.array([108_900, 22_632, 5474.9, 868.02, 110.91, 66.939, 3.9564, 0.3734])
    temp = np.array([+19.0, -56.5, -56.5, -44.5, -2.5, -2.5, -58.5, -86.28])

    if coordinates == "height":
        z_ref = h
    elif coordinates == "pressure":
        z_ref = np.log(p)
        z = np.log(z)
    else:
        raise ValueError(
            f'"{coordinates}" coordinate is unsupported. ' 'Use "height" or "pressure".'
        )

    # Use interpolator with extrapolation for smoother profiles
    return interp(z_ref, temp + 273.15, extrapolate=True)(z)


def moist_adiabatic_atmosphere(
    T_s=290.0,
    T_cp=200.0,
    RH=0.8,
    specs=None,
    nlev=128,
    p_surf=1000e2,
    p_top=10.0,
    strat_lapse_rate=0.0,
):
    """Return a single-column moist-adiabatic atmosphere dataset.

    Parameters:
        T_s (float): Surface temperature [K].
        T_cp (float): Cold point temperature [K] (tropopause).
        RH (float): Relative humidity (0-1).
        specs (dict): Gas VMRs (e.g. {"CO2": 4e-4}). Defaults to RCEMIP/Standard if None.
        strat_lapse_rate (float): Stratospheric lapse rate [K/m]. Defaults to 0 (isothermal).
    """
    atm = Atmosphere.from_grid(p_surf, p_top, nlev)
    atm.set_temperature(
        "moist_adiabat", T_s=T_s, T_strat=T_cp, strat_lapse_rate=strat_lapse_rate
    )

    # Defaults include H2O from RH; user-provided specs are respected as-is.
    if specs is None:
        specs = {
            "H2O": ("relative_humidity", {"rh": RH, "p_limit": True}),
            "CO2": 4e-4,
            "O3": "rcemip",
            # "CH4": 1.7e-6,
            # "N2O": 3.2e-7,
        }
    else:
        specs = dict(specs)

    # Convenience: allow "H2O": "relative_humidity" while still using RH argument.
    if specs.get("H2O") == "relative_humidity":
        specs["H2O"] = ("relative_humidity", {"rh": RH, "p_limit": True})

    for s, val in specs.items():
        if isinstance(val, (int, float)):
            atm.add_species(s, "constant", vmr=val)
        elif isinstance(val, str):
            atm.add_species(s, val)
        elif isinstance(val, tuple):
            # Allow passing (strategy, kwargs)
            strategy, kwargs = val
            atm.add_species(s, strategy, **kwargs)

    return atm.to_dataset()


def isa_atmosphere(nlev=128, p_surf=1000e2, p_top=10.0, specs=None):
    """Return a standard atmosphere (ISA) dataset with default gases."""
    atm = Atmosphere.from_grid(p_surf, p_top, nlev)
    atm.set_temperature("standard")

    if specs is None:
        # Standard composition estimates
        specs = {
            "H2O": "rcemip",  # Reasonable profile
            "O3": "rcemip",
            "CO2": 4e-4,
            "CH4": 1.8e-6,
            "N2O": 3.2e-7,
        }

    for s, val in specs.items():
        if isinstance(val, (int, float)):
            atm.add_species(s, "constant", vmr=val)
        elif isinstance(val, str):
            atm.add_species(s, val)
        elif isinstance(val, tuple):
            strategy, kwargs = val
            atm.add_species(s, strategy, **kwargs)

    return atm.to_dataset()


class Atmosphere:
    """Builder for atmospheric states (P, T, Z, Composition)."""

    def __init__(self, pressure, height=None):
        self.p = pressure
        self.z = height if height is not None else ty.physics.pressure2height(pressure)
        self.t = None
        self.vmr = {}

    @classmethod
    def from_grid(cls, p_surf=1000e2, p_top=1.0, nlev=128):
        return cls(_get_log_linear_pgrid(p_surf, p_top, nlev))

    def set_temperature(self, strategy="standard", **kwargs):
        """Set temperature profile using a named strategy or callable."""
        strategies = {
            "standard": lambda p, z, offset=0: _calc_standard_t(z) + offset,
            "isothermal": lambda p, z, t: np.full_like(p, t),
            "moist_adiabat": _calc_moist_adiabat,
            "lapse_rate": _calc_lapse_rate,
        }

        func = strategy if callable(strategy) else strategies.get(strategy)
        if not func:
            raise ValueError(f"Unknown T strategy: {strategy}")

        self.t = func(self.p, self.z, **kwargs)
        return self

    def add_species(self, species, strategy, **kwargs):
        """Add gas concentration profile."""
        strategies = {
            "constant": lambda p, t, z, vmr=0, **kw: np.full_like(p, vmr),
            "rcemip": _calc_rcemip,
            "relative_humidity": _calc_rh,
        }

        func = strategy if callable(strategy) else strategies.get(strategy)
        if not func:
            raise ValueError(f"Unknown species strategy: {strategy}")

        self.vmr[species] = func(self.p, self.t, self.z, species=species, **kwargs)
        return self

    def to_dataset(self):
        """Convert to xarray Dataset."""
        ds = xr.Dataset(
            {"t": (("alt",), self.t), "p": (("alt",), self.p)},
            coords={"alt": self.z, "lat": 0, "lon": 0},
        )
        for s, data in self.vmr.items():
            ds[s] = (("alt",), data)
            ds[s].attrs = {"units": "mol/mol"}

        ds.t.attrs = {"units": "K", "long_name": "Temperature"}
        ds.p.attrs = {"units": "Pa", "long_name": "Pressure"}
        ds.alt.attrs = {"units": "m", "long_name": "Geometric altitude"}
        return ds


# --- Strategy Implementations ---


def _calc_moist_adiabat(p, z, T_s=300.0, T_strat=200.0, strat_lapse_rate=0.0):
    t = np.full_like(p, T_s, dtype=float)
    t[0] = T_s

    # State tracking to avoid oscillation
    in_stratosphere = T_s <= T_strat

    for i in range(len(p) - 1):
        dz = z[i + 1] - z[i]

        if not in_stratosphere:
            # Troposphere: Moist adiabat
            lapse = ty.physics.moist_lapse_rate(p[i], t[i])
            t_next = t[i] - lapse * dz

            # Check for tropopause crossing
            if t_next <= T_strat:
                t_next = T_strat
                in_stratosphere = True

            t[i + 1] = t_next
        else:
            # Stratosphere
            # User request: positive lapse rate should INCREASE temp
            t_next = t[i] + strat_lapse_rate * dz

            # Cap at 275 K
            if t_next > 275.0:
                t_next = 275.0

            t[i + 1] = t_next

    # Keep the bottom boundary pinned to the requested surface temperature.
    t[0] = T_s
    return t


def _calc_lapse_rate(p, z, T_s=290.0, lapse_rate=6.5e-3, T_strat=None):
    t = T_s - lapse_rate * z
    if T_strat is not None:
        t[t < T_strat] = T_strat
    return t


def _calc_rh(p, t, z, rh=0.8, p_limit=False, species=None):
    if t is None:
        raise ValueError("Temperature required for RH.")
    vmr = ty.physics.relative_humidity2vmr(rh, p, t)
    # Simple stratospheric limiter: keep value constant above tropopause (cold point)
    if p_limit:
        i_cp = np.argmin(t)
        vmr[i_cp:] = vmr[i_cp]
    return vmr


def _calc_rcemip(p, t, z, species=None, **kwargs):
    if species == "O3":
        return _calc_rcemip_ozone(p, **kwargs)
    elif species == "H2O":
        return _calc_rcemip_humidity(z, **kwargs)
    raise ValueError(f"RCEMIP not supported for {species}")
