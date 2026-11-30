from dataclasses import dataclass

import numpy as np
import pyarts3 as pyarts
from scipy.special import wofz

pyarts.data.download()
VMR = 1e-9  # trace absorber; broadening is essentially all air-broadening


# ----------------------------------------------------------------------
# constants. spectral unit: kaysers (cm^-1). pressure: Pa. temperature: K.
# ----------------------------------------------------------------------
k_B = 1.380649e-23  # J/K
h_planck = 6.62607015e-34  # J s
c_light = 2.99792458e10  # cm/s, pairs with cm^-1 wavenumbers (c2 below)
c_light_ms = 2.99792458e8  # m/s, SI-consistent with k_B (J) and M (kg) for v/c ratios
amu = 1.66053906660e-27  # kg
Pa_per_atm = 101325.0
c2 = h_planck * c_light / k_B  # second radiation constant, cm K

# rigid-rotor rotational partition function, Q(T) ~ T^qexp: linear molecule
# (CO2) ~ T^1, asymmetric top (H2O) ~ T^1.5. Ignores vibrational partition
# sum growth, but is a reasonable approximation over atmospheric T ranges.
ROTOR_QEXP = {"CO2": 1.0, "H2O": 1.5}


# ----------------------------------------------------------------------
# base line-shape functions, unit area, x = wavenumber offset from center
# ----------------------------------------------------------------------
def gaussian(x, sigma):

    return np.exp(-(x**2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))


def lorentzian(x, gamma):
    return (gamma / np.pi) / (x**2 + gamma**2)


def voigt(x, sigma, gamma):
    z = (x + 1j * gamma) / (sigma * np.sqrt(2))
    return np.real(wofz(z)) / (sigma * np.sqrt(2 * np.pi))


SHAPES = {"gaussian": gaussian, "lorentzian": lorentzian, "voigt": voigt}


def _g0_hwhm_atm(single_models, perturber):
    """Air/self-broadened HWHM (cm^-1/atm) and its T-exponent from a T0/T1
    G0 model. ARTS X0 is Hz/Pa, so no separate reference-pressure divisor
    is needed once converted to cm^-1/atm."""
    if perturber not in single_models.keys():
        return 0.0, 0.0
    model = single_models[perturber].data["G0"]
    X0 = model.data[0]
    X1 = model.data[1] if str(model.type) == "T1" else 0.0
    return X0 * Pa_per_atm / c_light, X1


# ----------------------------------------------------------------------
# a single HITRAN-style line: its p, T-dependent shape and its optional
# construction from the ARTS line catalogue (all pyarts3 units are SI:
# frequency in Hz, energy in J, pressure in Pa)
# ----------------------------------------------------------------------
@dataclass
class Line:
    nu0: float  # line center, cm^-1
    S: float  # line strength, cm^-1/(molecule cm^-2) at T_ref
    mass: float  # absorber molar mass, amu
    gamma_air: float = 0.04  # air-broadened HWHM, cm^-1/atm @ T_ref
    gamma_self: float = 0.0  # self-broadened HWHM, cm^-1/atm @ T_ref
    n_air: float = 0.75
    n_self: float = 0.75
    T_ref: float = 296.0
    elower: float = 1000.0  # lower-state energy, cm^-1 (for S(T) scaling)
    qexp: float = (
        1.0  # partition-function power law: Q(T) ~ T^qexp (1.0 for a linear molecule)
    )

    def doppler_sigma(self, T):
        """Gaussian std dev from thermal Doppler broadening, cm^-1."""
        M = self.mass * amu
        return self.nu0 * np.sqrt(k_B * T / (M * c_light_ms**2))

    def lorentz_gamma(self, p, T, vmr=VMR):
        """Pressure-broadened Lorentzian HWHM, cm^-1. p in Pa."""
        p_atm = p / Pa_per_atm
        air = (1 - vmr) * self.gamma_air * (self.T_ref / T) ** self.n_air
        self_ = vmr * self.gamma_self * (self.T_ref / T) ** self.n_self
        return p_atm * (air + self_)

    def strength(self, T):
        """HITRAN temperature scaling of line intensity, S(T_ref) -> S(T)."""
        Q_ratio = (self.T_ref / T) ** self.qexp
        boltzmann_ratio = np.exp(-c2 * self.elower / T) / np.exp(
            -c2 * self.elower / self.T_ref
        )
        stim_emission_ratio = (1 - np.exp(-c2 * self.nu0 / T)) / (
            1 - np.exp(-c2 * self.nu0 / self.T_ref)
        )
        return self.S * Q_ratio * boltzmann_ratio * stim_emission_ratio

    def profile(self, nu, p, T, shape="voigt", vmr=VMR, use_S_T=True):
        x = nu - self.nu0
        S = self.strength(T) if use_S_T else self.S
        if shape == "gaussian":
            return S * gaussian(x, self.doppler_sigma(T))
        if shape == "lorentzian":
            return S * lorentzian(x, self.lorentz_gamma(p, T, vmr))
        if shape == "voigt":
            return S * voigt(x, self.doppler_sigma(T), self.lorentz_gamma(p, T, vmr))
        raise ValueError(shape)

    @classmethod
    def from_arts(cls, arts_line, isot, T_ref=None):
        """Convert a pyarts3 AbsorptionLine + its SpeciesIsotope into a Line."""
        T_ref = arts_line.ls.T0 if T_ref is None else T_ref
        nu0 = arts_line.f0 / c_light
        elower = arts_line.e0 / (h_planck * c_light)
        S = (
            arts_line.hitran_s(isot, T_ref) * 1e4 / c_light
        )  # Hz m^2 -> cm^-1/(molec cm^-2)

        single_models = arts_line.ls.single_models
        gamma_air, n_air = _g0_hwhm_atm(single_models, pyarts.arts.SpeciesEnum("AIR"))
        gamma_self, n_self = _g0_hwhm_atm(single_models, isot.spec)

        return cls(
            nu0=nu0,
            S=S,
            mass=isot.mass,
            gamma_air=gamma_air,
            gamma_self=gamma_self,
            n_air=n_air,
            n_self=n_self,
            T_ref=T_ref,
            elower=elower,
            qexp=ROTOR_QEXP.get(str(isot.spec), 1.0),
        )


# ----------------------------------------------------------------------
# a line-by-line model: a collection of Lines, their summed cross section,
# and its p/T sensitivity
# ----------------------------------------------------------------------
class LBL:
    def __init__(self, lines):
        self.lines = list(lines)

    def __len__(self):
        return len(self.lines)

    def __iter__(self):
        return iter(self.lines)

    @classmethod
    def from_arts_catalog(
        cls, species_name, kayser_min=-np.inf, kayser_max=np.inf, cutoff=750e9
    ):
        """All catalogue lines of `species_name` in a wavenumber range."""
        absorption = pyarts.recipe.SingleSpeciesAbsorption(
            species=species_name, cutoff=cutoff
        )
        lines = []
        for qi, band in absorption.ws.abs_bands.items():
            if species_name not in qi.isot.name:
                continue
            for arts_line in band.lines:
                if kayser_min <= arts_line.f0 / c_light <= kayser_max:
                    lines.append(Line.from_arts(arts_line, qi.isot))
        return cls(sorted(lines, key=lambda ln: ln.nu0))

    def xsec(self, nu, p, T, shape="voigt", vmr=VMR, use_S_T=True):
        """Summed per-molecule absorption cross section, m^2 (S is cm/molecule,
        the shape profile is cm, so their product is cm^2/molecule)."""
        cm2 = sum(ln.profile(nu, p, T, shape, vmr, use_S_T) for ln in self.lines)
        np.clip(cm2, 1e-64, None, out=cm2)  # avoid -inf in log10
        return cm2 * 1e-4

    def log10_xsec(self, nu, p, T, shape="voigt", vmr=VMR, use_S_T=True):
        return np.log10(self.xsec(nu, p, T, shape, vmr, use_S_T))

    def pressure_derivative(
        self, nu, p, T, shape="voigt", vmr=VMR, use_S_T=True, dlog10p=1e-3
    ):
        """d(log10 xsec)/d(log10 p) via finite difference, following basic_plots.py."""
        log10p = np.log10(p)
        x0 = self.log10_xsec(nu, p, T, shape, vmr, use_S_T)
        x1 = self.log10_xsec(nu, 10 ** (log10p + dlog10p), T, shape, vmr, use_S_T)
        return (x1 - x0) / dlog10p

    def temperature_derivative(
        self, nu, p, T, shape="voigt", vmr=VMR, use_S_T=True, dT=1e-1
    ):
        """d(log xsec)/dT via finite difference, following basic_plots.py."""
        x0 = self.log10_xsec(nu, p, T, shape, vmr, use_S_T) * np.log(10)
        x1 = self.log10_xsec(nu, p, T + dT, shape, vmr, use_S_T) * np.log(10)
        return (x1 - x0) / dT
