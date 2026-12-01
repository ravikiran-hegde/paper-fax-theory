# %%
"""Figures for the FAX paper."""

from dataclasses import fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pyarts3 as pyarts
import xarray as xr
from artsfax.arts import ARTSAbsorber
from artsfax.constants import BOLTZMANN
from artsfax.forms import functional_form_registry
from artsfax.functional import NoLogFunctionalAbsorber
from artsfax.utils import COLUMN_VMR, hz_to_kayser, kayser_to_hz, xsec_relevance_floor
from matplotlib import ticker
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from scipy.optimize import least_squares
from scipy.special import erfcx
from scipy.stats import gaussian_kde

from linebyline import LBL, SHAPES, Line, voigt

pyarts.data.download()
plt.style.use("style.mplstyle")

OUT = Path("figures")
OUT.mkdir(parents=True, exist_ok=True)

# inputs: trained FAX models, atmospheric states and flux runs
HIGHRES = Path("data/fax_models")  # FAX trained on 1e5 frequencies per band
ZOOM = Path("data/fax_models")  # FAX trained the same way on two 5 cm^-1 windows
CASES = {"rfmip": Path("data/states/rfmip-states.nc"), "moist": Path("data/states/moist-adiabat-states.nc")}
FLUXES = Path("data/fluxes")  # ARTS and FAX fluxes from provenance/arts_rte_fluxes.py

P_REF, T_REF = 100e2, 240.0  # reference state of the pressure and temperature forms
SPECIES = ["H2O", "CO2", "O3", "CH4"]
SPECIES_LABELS = {"H2O": "H$_2$O", "CO2": "CO$_2$", "O3": "O$_3$", "CH4": "CH$_4$"}
SPECIES_COLORS = dict(zip(SPECIES, ["#0173b2", "#de8f05", "#029e73", "#cc78bc"]))
SPECIES_MARKERS = dict(zip(SPECIES, ["o", "s", "^", "D"]))
OFFSET_COLORS = ["#67000d", "#cb181d", "#fb6a4a"]  # line centre -> wing, dark to light red

NU_LABEL = r"Wavenumber / cm$^{-1}$"
LOG_XSEC_LABEL = r"log$_{10}$($\sigma$ / m$^2$)"
LN2 = np.sqrt(
    2 * np.log(2)
)  # Gaussian standard deviation -> half width at half maximum


def offset_axis(ax, pts=8):
    ax.spines["bottom"].set_position(("outward", pts))
    ax.spines["left"].set_position(("outward", pts))


def panel_label(ax, letter, x=0.03, y=0.94):
    ax.text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        fontweight="bold",
        ha="left" if x < 0.5 else "right",
        va="top" if y > 0.5 else "bottom",
    )


def save(fig, name):
    for axis in (a for ax in fig.axes for a in (ax.xaxis, ax.yaxis)):  # few ticks wherever left automatic
        if type(axis.get_major_locator()) is ticker.AutoLocator:
            axis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    # The saved file is cropped to its content; stretch the canvas until that crop is exactly the
    # figsize width, so every figure scales by the same factor on the page and text stays one size.
    width, pad = fig.get_figwidth(), 0.05
    for _ in range(5):
        cropped = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * pad
        if abs(width - cropped) < 0.005:
            break
        fig.set_figwidth(fig.get_figwidth() + width - cropped)
    for suffix in (".pdf", ".png"):  # pdf for the paper, png for a quick look
        fig.savefig((OUT / name).with_suffix(suffix), bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print(f"wrote {(OUT / name).with_suffix('.pdf')}")


# %% Figure 1: where a Gaussian or Lorentzian is enough (a), and four line profiles placed on that map (b-e)
# One H2O-like line at 250 K throughout. Shape errors are line-centre values relative to the Voigt;
# they depend only on gamma / alpha_D, so a change in T moves a line like a change in p.
S_LINE, MASS = 2.5e-20, 18.0
HALF_RANGE = 0.12
ref = dict(nu0=20000, p=200e2, T=250.0)
states = [ref, {**ref, "p": 700e2}, {**ref, "nu0": 2000}, {**ref, "T": 200.0}]
colors = dict(zip(SHAPES, ["#6a51a3", "#8c510a", "#000000"]))  # outside the species colours
styles = dict(zip(SHAPES, ["-", "-", "--"]))

fig = plt.figure(figsize=(11.5, 4.75))
gs = fig.add_gridspec(
    1,
    2,
    width_ratios=[1, 1.2],
    wspace=0.25,
    left=0.08,
    right=0.99,
    bottom=0.14,
    top=0.84,
)
ax = fig.add_subplot(gs[0])
grid = gs[1].subgridspec(2, 2, wspace=0.2, hspace=0.6)
axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(2)] for i in range(2)])
for ax_shape in axes.flat[1:]:
    ax_shape.sharey(axes[0, 0])
for ax_shape in axes[:, 1]:
    ax_shape.tick_params(labelleft=False)

# (a) the regime map, filled at 250 K, with the 10% boundaries at 120 K and 360 K dotted
nu0 = np.geomspace(10, 30000, 300)
p = np.geomspace(1e-2, 1100, 300) * 100
p_hpa = p / 100
map_line = Line(nu0=nu0[None, :], S=1.0, mass=MASS)
ratios = {}
for T_map in (120.0, 250.0, 360.0):
    sigma = map_line.doppler_sigma(T_map)  # Gaussian standard deviation
    gamma = map_line.lorentz_gamma(p[:, None], T_map)
    y = gamma / (sigma * np.sqrt(2))
    ratios[T_map] = (1 / erfcx(y), np.sqrt(2 / np.pi) * sigma / gamma / erfcx(y))
gauss_over_voigt, lorentz_over_voigt = ratios[250.0]

for ratio, shape in (
    (gauss_over_voigt, "gaussian"),
    (lorentz_over_voigt, "lorentzian"),
):
    ax.contourf(
        nu0,
        p_hpa,
        ratio,
        levels=[1, 1.01, 1.1],
        colors=colors[shape],
        alpha=[0.45, 0.2],
    )
    ax.contour(
        nu0, p_hpa, ratio, levels=[1.01, 1.1], colors=colors[shape], linewidths=1
    )
for T_map in (120.0, 360.0):
    for ratio, shape in zip(ratios[T_map], ("gaussian", "lorentzian")):
        ax.contour(
            nu0,
            p_hpa,
            ratio,
            levels=[1.1],
            colors=colors[shape],
            linewidths=1,
            linestyles=":",
        )
ax.set(
    xscale="log",
    yscale="log",
    xlim=(nu0[0], nu0[-1]),
    ylim=(p_hpa[-1], p_hpa[0]),
    xlabel=NU_LABEL,
    ylabel="Pressure / hPa",
)

# label each band at one wavenumber, halfway (in log p) between its contour lines;
# lines of constant gamma / alpha_D follow p ~ nu, so the labels are rotated to match
i_label = np.argmin(np.abs(nu0 - 300))
p_g1, p_g10 = [
    np.interp(np.log(lv), np.log(gauss_over_voigt[:, i_label]), np.log(p_hpa))
    for lv in (1.01, 1.1)
]
p_l10, p_l1 = [
    np.interp(-np.log(lv), -np.log(lorentz_over_voigt[:, i_label]), np.log(p_hpa))
    for lv in (1.1, 1.01)
]
bands = [
    (np.log(p_hpa[0]), p_g1, "Gaussian, error < 1%"),
    (p_g1, p_g10, "Gaussian, error < 10%"),
    (p_g10, p_l10, "Voigt needed"),
    (p_l10, p_l1, "Lorentzian, error < 10%"),
    (p_l1, np.log(p_hpa[-1]), "Lorentzian, error < 1%"),
]
(x0, y0), (x1, y1) = ax.transData.transform([(100, 1), (1000, 10)])
angle = np.degrees(np.arctan2(y1 - y0, x1 - x0))
for lo, hi, text in bands:
    ax.text(
        nu0[i_label],
        np.exp((lo + hi) / 2),
        text,
        ha="center",
        va="center",
        rotation=angle,
        rotation_mode="anchor",
        fontsize="small",
    )
i_temp = np.argmin(np.abs(nu0 - 8000))
for T_map in (120.0, 360.0):
    for ratio, sign in zip(ratios[T_map], (1, -1)):
        log_p = np.interp(
            sign * np.log(1.1), sign * np.log(ratio[:, i_temp]), np.log(p_hpa)
        )
        ax.text(
            nu0[i_temp],
            np.exp(log_p),
            f"{T_map:.0f} K",
            ha="center",
            va="bottom",
            rotation=angle,
            rotation_mode="anchor",
            fontsize="x-small",
        )

# the four profiles as points on the map; (e) differs from (b) only in temperature, so they share a point
for s, letter in zip(states[:3], ["b, e", "c", "d"]):
    ax.plot(s["nu0"], s["p"] / 100, "o", color="k", ms=6, zorder=5)
    above = letter == "b, e"  # clear of the 120 K label to its left
    ax.annotate(
        letter,
        (s["nu0"], s["p"] / 100),
        xytext=(0, 6) if above else (-6, 0),
        textcoords="offset points",
        ha="center" if above else "right",
        va="bottom" if above else "center",
        fontweight="bold",
    )
offset_axis(ax)
panel_label(ax, "a")

# (b-e) the profiles themselves
peak = -np.inf
for ax_shape, s, letter in zip(axes.flat, states, "bcde"):
    line = Line(nu0=s["nu0"], S=S_LINE, mass=MASS)
    nu = np.linspace(s["nu0"] - HALF_RANGE, s["nu0"] + HALF_RANGE, 2000)
    for shape in SHAPES:
        log_xsec = np.log10(LBL([line]).xsec(nu, s["p"], s["T"], shape))
        ax_shape.plot(
            nu - s["nu0"],
            log_xsec,
            color=colors[shape],
            ls=styles[shape],
            lw=1.6,
            label=shape.capitalize(),
        )
        peak = max(peak, log_xsec.max())
    alpha_d, gamma = LN2 * line.doppler_sigma(s["T"]), line.lorentz_gamma(s["p"], s["T"])
    for sign in (-1, 1):
        ax_shape.axvline(sign * alpha_d, color="k", ls=":", lw=1, alpha=0.3)
        ax_shape.axvline(sign * gamma, color="k", ls="--", lw=1, alpha=0.15)

    values = dict(nu0=f"{s['nu0']:.0f}", p=f"{s['p'] / 100:.0f}", T=f"{s['T']:.0f}")
    for key in values:
        if s[key] != ref[key]:
            values[key] = rf"$\mathbf{{{values[key]}}}$"
    ax_shape.set_title(
        rf"$\nu_0$={values['nu0']} cm$^{{-1}}$, p={values['p']} hPa, T={values['T']} K",
        fontsize="small",
    )
    ax_shape.set_xlim(-HALF_RANGE, HALF_RANGE)
    ax_shape.xaxis.set_major_locator(
        ticker.MaxNLocator(nbins=3, steps=[1, 2, 4, 5, 10])
    )
    ax_shape.yaxis.set_major_locator(
        ticker.MaxNLocator(nbins=2, steps=[1, 2, 4, 5, 10])
    )
    offset_axis(ax_shape)
    ax_shape.spines[["bottom", "left"]].set_linewidth(0.5)
    panel_label(ax_shape, letter)

ylim = (peak - 3.2, peak + 0.3)
axes[0, 0].set_ylim(ylim)
line = Line(nu0=ref["nu0"], S=S_LINE, mass=MASS)
alpha_d, gamma = LN2 * line.doppler_sigma(ref["T"]), line.lorentz_gamma(ref["p"], ref["T"])
axes[0, 0].text(
    -alpha_d, ylim[0], r"$-\alpha_D$ ", fontsize="x-small", ha="right", va="bottom"
)
axes[0, 0].text(
    alpha_d, ylim[0], r" $+\alpha_D$", fontsize="x-small", ha="left", va="bottom"
)
axes[0, 0].text(
    -gamma, ylim[0] + 0.3, r"$-\gamma$", fontsize="x-small", ha="right", va="bottom"
)
axes[0, 0].text(
    gamma, ylim[0] + 0.3, r"$+\gamma$", fontsize="x-small", ha="left", va="bottom"
)
top, bottom = axes[0, 0].get_position(), axes[1, 1].get_position()
fig.text((top.x0 + bottom.x1) / 2, 0.02, r"$\nu - \nu_0$ / cm$^{-1}$", ha="center")
fig.text(
    top.x0 - 0.06,
    (top.y1 + bottom.y0) / 2,
    LOG_XSEC_LABEL,
    rotation=90,
    ha="center",
    va="center",
)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="upper center",
    ncol=3,
    bbox_to_anchor=((top.x0 + bottom.x1) / 2, 1.0),
)
save(fig, "line_shapes_and_regimes.png")


# %% Figures 2 and 3: the pressure and temperature forms fitted to single lines, with local slopes
def form_figure():
    """Spectrum on the left, centred; the sweep above its local slope on the right."""
    fig = plt.figure(figsize=(11.5, 6.4))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1, 1.3], height_ratios=[2, 1], hspace=0.12, wspace=0.28
    )
    ax_spec = fig.add_subplot(
        gs[:, 0].subgridspec(3, 1, height_ratios=[0.5, 2, 0.5])[1]
    )
    ax = fig.add_subplot(gs[0, 1])
    ax_slope = fig.add_subplot(gs[1, 1], sharex=ax)
    ax.tick_params(labelbottom=False)
    return fig, ax_spec, ax, ax_slope


def spectrum_panel(ax, species, nu0, half_window, offsets):
    nu_window = np.linspace(nu0 - half_window, nu0 + half_window, 1500)
    log_xsec = np.log10(
        ARTSAbsorber(species, kayser_to_hz(nu_window)).cross_section(
            np.array([P_REF]), np.array([T_REF]), np.array([1e-9])
        )[0]
    )
    ax.plot(nu_window, log_xsec, color="0.35", lw=1.2)
    for offset, color in zip(offsets, OFFSET_COLORS):
        label = (
            "Line centre" if offset == 0 else rf"$\Delta\nu$ = {offset:g} cm$^{{-1}}$"
        )
        ax.plot(
            nu0 + offset,
            np.interp(nu0 + offset, nu_window, log_xsec),
            "o",
            ms=7,
            mfc=color,
            mec="white",
            mew=1.2,
            label=label,
        )
    ax.legend(loc="upper left", fontsize="small", handletextpad=0.2, borderpad=0)
    ax.ticklabel_format(axis="x", useOffset=False, style="plain")
    ax.set_xlim(nu_window[0], nu_window[-1])
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=2, steps=[1, 2, 4, 5, 10]))
    ax.set(xlabel=NU_LABEL, ylabel=LOG_XSEC_LABEL)


def sweep_xsec(species, nu_points, p, T):
    arts = ARTSAbsorber(species, kayser_to_hz(nu_points))
    xsec = arts.cross_section(p, T, np.full_like(p, 1e-9))
    return (
        xsec
        / arts.cross_section(np.array([P_REF]), np.array([T_REF]), np.array([1e-9]))[0]
    )


# Pressure: an H2O line at three distances from its centre. The dotted lines mark where the
# Lorentz half width, from the catalogue, reaches alpha_D / sqrt(pi ln2), where the Lorentz and Gaussian
# peaks are equal (alpha_D the Doppler half width at half maximum), or the offset.
NU0, OFFSETS = 5856.1794, [0.0, 0.023, 0.160]
p = np.geomspace(1.0, 1100e2, 120)
x = p / P_REF
p_hpa = p / 100
y = sweep_xsec("H2O", NU0 + np.array(OFFSETS), p, np.full_like(p, T_REF))
slope_data = np.gradient(np.log(y), np.log(p), axis=0)

the_line = min(
    LBL.from_arts_catalog("H2O-161", NU0 - 0.01, NU0 + 0.01).lines,
    key=lambda ln: abs(ln.nu0 - NU0),
)
gamma_per_pa = the_line.lorentz_gamma(1.0, T_REF)
p_equal = [LN2 * the_line.doppler_sigma(T_REF) / np.sqrt(np.pi * np.log(2)) / gamma_per_pa] + [
    o / gamma_per_pa for o in OFFSETS[1:]
]


def pressure_form(x, ell, c0, s):
    w = (x + s) / (1 + s)
    return ell * x + (1 - ell) / (c0 / w + (1 - c0) * w)


def fit_pressure_form(y, start, free):
    """Least squares in log space at each frequency, holding non-free coefficients fixed."""
    coeffs = []
    for y_col in y.T:
        c = np.array(start, dtype=float)

        def residual(c_free):
            c[free] = c_free
            return np.log(np.maximum(pressure_form(x, *c), 1e-300) / y_col)

        c[free] = least_squares(residual, c[free], bounds=(0, 1)).x
        coeffs.append(c.copy())
    return coeffs


pressure_variants = {
    "reciprocal_only": (
        [0.0, 0.5, 1e-3],
        [1, 2],
        r"$\mathcal{P} = \dfrac{1}{c_0/w + (1-c_0)\,w}$",
    ),
    # "full": ([0.5, 0.5, 1e-3], [0, 1, 2],
    #          r"$\mathcal{P} = \ell\,x + \dfrac{1-\ell}{c_0/w + (1-c_0)\,w}$"),
}
for name, (start, free, formula) in pressure_variants.items():
    model = np.stack(
        [pressure_form(x, *c) for c in fit_pressure_form(y, start, free)], axis=1
    )
    slope_model = np.gradient(np.log(model), np.log(p), axis=0)

    fig, ax_spec, ax, ax_slope = form_figure()
    spectrum_panel(ax_spec, "H2O", NU0, 0.25, OFFSETS)
    for j, color in enumerate(OFFSET_COLORS):
        ax.scatter(
            p_hpa[::4],
            y[::4, j],
            s=26,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        ax.plot(p_hpa, model[:, j], color=color, lw=2, zorder=4)
        ax_slope.scatter(
            p_hpa[::4],
            slope_data[::4, j],
            s=26,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        ax_slope.plot(p_hpa, slope_model[:, j], color=color, lw=2, zorder=4)
        if p_equal[j] < p[-1]:
            for a in (ax, ax_slope):
                a.axvline(p_equal[j] / 100, color=color, lw=1, ls=":", zorder=1)
            left = OFFSETS[j] == 0
            ax.annotate(
                r"$\gamma = \alpha_D / \sqrt{\pi \ln 2}$" if left else r"$\gamma = \Delta\nu$",
                (p_equal[j] / 100, 1),
                xycoords=("data", "axes fraction"),
                xytext=(-3 if left else 3, -8),  # clear of the formula above
                textcoords="offset points",
                ha="right" if left else "left",
                va="top",
                fontsize="small",
                color=color,
            )
    for level in (-1, 0, 1):
        ax_slope.axhline(level, color="0.8", lw=1, zorder=0)

    ax.set(
        xscale="log",
        yscale="log",
        xlim=(p_hpa[0] * 0.9, p_hpa[-1] * 1.1),
        ylim=(y.min() * 0.12, y.max() * 3),
        ylabel=r"$\sigma(p)\, /\, \sigma(p_0)$",
        title=formula,
    )
    ax.yaxis.set_major_locator(ticker.LogLocator(numticks=3))
    ax_slope.set(
        ylim=(-1.4, 1.4),
        yticks=[-1, 0, 1],
        xlabel="Pressure / hPa",
        ylabel=r"$d \ln\sigma\, /\, d \ln p$",
    )
    for a, letter, y_label in (
        (ax_spec, "a", 0.94),
        (ax, "b", 0.06),
        (ax_slope, "c", 0.06),
    ):
        offset_axis(a)
        panel_label(a, letter, x=0.97, y=y_label)
    save(fig, f"sw_pressure_{name}.png")


# Temperature: a CO2 line whose sigma(T) turns over near the line centre.
NU0, OFFSETS = 14049.5441, [0.0, 0.03, 0.3]
T = np.unique(np.append(np.linspace(120.0, 360.0, 120), T_REF))
dT = T - T_REF
rational = functional_form_registry["Rational"]
y = sweep_xsec("CO2", NU0 + np.array(OFFSETS), np.full_like(T, P_REF), T)
model = rational.evaluate(dT, rational.fit(dT, y, 1 / y**2, x_ref=0.0))
slope_data = 1e3 * np.gradient(np.log(y), T, axis=0)  # per 1000 K
slope_model = 1e3 * np.gradient(np.log(model), T, axis=0)

fig, ax_spec, ax, ax_slope = form_figure()
spectrum_panel(ax_spec, "CO2", NU0, 0.6, OFFSETS)
for j, color in enumerate(OFFSET_COLORS):
    ax.scatter(
        T[::4],
        y[::4, j],
        s=26,
        color=color,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
    )
    ax.plot(T, model[:, j], color=color, lw=2, zorder=4)
    ax_slope.scatter(
        T[::4],
        slope_data[::4, j],
        s=26,
        color=color,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
    )
    ax_slope.plot(T, slope_model[:, j], color=color, lw=2, zorder=4)
ax_slope.axhline(0, color="0.8", lw=1, zorder=0)

ax.set(
    xlim=(T[0], T[-1]),
    ylim=(0, y.max() * 1.12),
    ylabel=r"$\sigma(T)\, /\, \sigma(T_0)$",
    title=r"$\mathcal{T} = \dfrac{1 + a_1\,\Delta T + a_2\,\Delta T^2}"
    r"{1 + b_1\,\Delta T + b_2\,\Delta T^2}$",
)
ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
ax_slope.set(xlabel="Temperature / K", ylabel=r"$d \ln\sigma\, /\, dT$ / 10$^{-3}$ K$^{-1}$")
ax_slope.xaxis.set_major_locator(ticker.MultipleLocator(40))  # 120-360 K in 40 K steps
ax_slope.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))
for a, letter in ((ax_spec, "a"), (ax, "b"), (ax_slope, "c")):
    offset_axis(a)
    panel_label(a, letter, x=0.97)
save(fig, "co2_temperature_rational.png")


# %% FAX model vs ARTS line-by-line, using the pretrained high-resolution model (Figures 4 and D1)
BANDS = {  # file, wavenumber range shown / cm^-1, 5 cm^-1 zoom
    "LW": (
        HIGHRES / "gas_optics_Highres_LW_100000.nc",
        (500.0, 1500.0),
        (720.0, 725.0),
    ),
    "SW": (
        HIGHRES / "gas_optics_Highres_SW_100001.nc",
        (4500.0, 9500.0),
        (5200.0, 5205.0),
    ),
}
# ARTS computed exactly as for training: CO2 lines come with the MT_CKD CO2 continuum
ARTS_TAGS = {"CO2": ("CO2", "CO2-CKDMT252")}
STATES = {  # pressure / Pa, temperature / K
    "stratosphere": (3e2, 250.0),
    "upper troposphere": (250e2, 220.0),
    "lower troposphere": (950e2, 280.0),
}
STATE_COLORS = dict(zip(STATES, ["#253494", "#2c7fb8", "#41b6c4"]))  # top to bottom, navy to teal
p_states = np.array([p for p, _ in STATES.values()])
T_states = np.array([t for _, t in STATES.values()])

# the zooms use models trained the same way on a 0.0005 cm^-1 grid (train_zoom.py)
FILES = {band: path for band, (path, _, _) in BANDS.items()}
FILES.update(
    {
        f"{band} zoom": ZOOM / f"gas_optics_Zoom_{band}_{lo:g}_{hi:g}.nc"
        for band, (_, _, (lo, hi)) in BANDS.items()
    }
)

nu, xsec_model, xsec_lbl = {}, {}, {}  # per file; per species, (state, nu)
for band, path in FILES.items():
    with xr.open_datatree(path) as dt:
        ds = dt["ShiftedReciprocalLaurent_Rational"].to_dataset().load()
    nu[band] = hz_to_kayser(ds.frequency.values)
    xsec_model[band], xsec_lbl[band] = {}, {}
    for sp in SPECIES:
        vmr = np.full_like(p_states, COLUMN_VMR[sp])
        model = NoLogFunctionalAbsorber.from_dataset(ds.sel(species=sp))
        xsec_model[band][sp] = model.cross_section(p_states, T_states, vmr)
        xsec_lbl[band][sp] = ARTSAbsorber(
            sp, ds.frequency.values, ARTS_TAGS.get(sp)
        ).cross_section(p_states, T_states, vmr)

n_air = p_states / (BOLTZMANN * T_states)
absorption = {
    band: {
        source: sum(xsec[band][sp] * COLUMN_VMR[sp] for sp in SPECIES) * n_air[:, None]
        for source, xsec in (("model", xsec_model), ("lbl", xsec_lbl))
    }
    for band in FILES
}
shown = {
    band: (nu[band] >= lo) & (nu[band] <= hi)
    for band, (_, (lo, hi), _) in BANDS.items()
}


# %% Figure 4: total absorption from ARTS and the error of FAX, with a 5 cm^-1 zoom in each band
# panels left to right: LW zoom, LW, SW, SW zoom, error distribution
panels = [("LW", True), ("LW", False), ("SW", False), ("SW", True)]
fig = plt.figure(figsize=(11.5, 5.5))
gs = fig.add_gridspec(
    2,
    len(panels) + 1,
    width_ratios=[0.35, 1, 1, 0.35, 0.28],
    height_ratios=[2, 1],
    hspace=0.12,
    wspace=0.05,
    left=0.1,
    right=0.99,
    bottom=0.15,
    top=0.88,
)
data_axes = [fig.add_subplot(gs[0, i]) for i in range(len(panels))]
resid_axes = [fig.add_subplot(gs[1, i]) for i in range(len(panels))]
for ax in data_axes[1:]:
    ax.sharey(data_axes[0])
for ax in resid_axes[1:]:
    ax.sharey(resid_axes[0])
ax_dist = fig.add_subplot(gs[1, len(panels)], sharey=resid_axes[0])

# matplotlib's broken-axis marks, shifted down onto the outward-offset bottom spine
break_mark = dict(
    marker=[(-0.6, -1), (0.6, 1)],
    markersize=9,
    linestyle="none",
    color="k",
    mec="k",
    mew=1,
    clip_on=False,
)
spine_shift = mtransforms.ScaledTranslation(0, -8 / 72, fig.dpi_scale_trans)

log_errors = []
for i, (band, is_zoom) in enumerate(panels):
    ax_data, ax_resid = data_axes[i], resid_axes[i]
    _, wide, zoom = BANDS[band]
    lo, hi = zoom if is_zoom else wide
    key = f"{band} zoom" if is_zoom else band
    keep = (nu[key] >= lo) & (nu[key] <= hi)
    x = nu[key][keep]
    lbl = absorption[key]["lbl"][:, keep]
    log_error = np.log10(absorption[key]["model"][:, keep] / lbl)
    for j, state in enumerate(STATES):
        ax_data.scatter(x, lbl[j], s=0.015, alpha=0.7, color=STATE_COLORS[state])
        ax_resid.scatter(x, log_error[j], s=0.03, alpha=0.5, color=STATE_COLORS[state])
    if is_zoom:
        for ax in (ax_data, ax_resid):
            ax.set_facecolor("0.95")
    else:
        log_errors.append(log_error)
        for ax in (ax_data, ax_resid):
            ax.axvspan(*zoom, color="0.85", zorder=0)
    ax_resid.axhline(0, color="0.7", lw=1, zorder=1)

    ax_data.set_yscale("log")
    ax_data.tick_params(labelbottom=False)
    for ax in (ax_data, ax_resid):
        offset_axis(ax)
        ax.set_xlim(lo, hi)
        if is_zoom:
            ax.set_xticks([lo, hi], [f"{lo:g}", f"{hi:g}"])
        else:
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=3))
        if i > 0:
            ax.spines["left"].set_visible(False)
            ax.tick_params(left=False, labelleft=False)
            ax.plot([0], [0], transform=ax.transAxes + spine_shift, **break_mark)
        if i < len(panels) - 1:
            ax.plot([1], [0], transform=ax.transAxes + spine_shift, **break_mark)

data_axes[0].set_ylabel(r"Absorption / m$^{-1}$")
resid_axes[0].set_ylabel(r"$\log_{10}$(FAX / ARTS)")
data_axes[0].yaxis.set_major_locator(ticker.LogLocator(numticks=4))
resid_axes[0].yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
fig.supxlabel(NU_LABEL, x=0.47, y=0.01)
fig.align_ylabels(data_axes[:1] + resid_axes[:1])

log_errors = np.concatenate(log_errors, axis=1)
for state, e in zip(STATES, log_errors):
    print(f"Fig 4 {state}: |log10 error| <= 0.05 for {np.mean(np.abs(e) <= 0.05):.0%}, "
          f"< -1 for {np.mean(e < -1):.1%}, median {np.median(e):+.3f}")
log_errors = log_errors.ravel()
iqr = np.subtract(*np.percentile(log_errors, [75, 25]))
grid = np.linspace(log_errors.min(), log_errors.max(), 300)
density = gaussian_kde(log_errors, bw_method=max(0.2 * iqr, 1e-3) / log_errors.std())(
    grid
)
ax_dist.plot(density, grid, color="0.3", lw=1.5)
ax_dist.fill_betweenx(grid, 0, density, color="0.3", alpha=0.15)
ax_dist.axhline(0, color="0.7", lw=1, zorder=1)
ax_dist.axis("off")

fig.legend(
    handles=[
        Line2D([], [], marker="o", ls="none", ms=5, color=STATE_COLORS[s],
               label=f"{s.capitalize()} ({p_s / 100:g} hPa, {T_s:g} K)")
        for s, (p_s, T_s) in STATES.items()
    ],
    loc="upper center",
    ncol=len(STATES),
    bbox_to_anchor=(0.47, 1.0),
)
save(fig, "fax_accuracy_lw_sw.png")


# # %% Model vs LBL cross section, all frequencies, states and species (not in the paper)
# log_lbl = {sp: np.log10(np.concatenate([xsec_lbl[b][sp][:, shown[b]] for b in BANDS], axis=1))
#            for sp in SPECIES}
# log_model = {sp: np.log10(np.concatenate([xsec_model[b][sp][:, shown[b]] for b in BANDS], axis=1))
#              for sp in SPECIES}
# LIMITS = (-30, -20.5)
# PARITY_X, PARITY_Y = r"log$_{10}$($\sigma_\mathrm{LBL}$ / m$^2$)", r"log$_{10}$($\sigma_\mathrm{model}$ / m$^2$)"

# fig, ax = plt.subplots(figsize=(6, 6))
# for sp in SPECIES:
#     for j, state in enumerate(STATES):
#         ax.scatter(log_lbl[sp][j], log_model[sp][j], s=2, alpha=0.15, edgecolors="none",
#                    color=STATE_COLORS[state], marker=SPECIES_MARKERS[sp])
# ax.plot(LIMITS, LIMITS, color="0.5", lw=1, zorder=0)
# ax.set(xlim=LIMITS, ylim=LIMITS, aspect="equal", xlabel=PARITY_X, ylabel=PARITY_Y)
# offset_axis(ax)
# species_legend = ax.legend(
#     handles=[Line2D([], [], marker=SPECIES_MARKERS[sp], ls="none", ms=5, color="k",
#                     label=SPECIES_LABELS[sp]) for sp in SPECIES], loc="upper left", fontsize="small")
# ax.add_artist(species_legend)
# ax.legend(handles=[Line2D([], [], marker="o", ls="none", ms=5, color=STATE_COLORS[s], label=s)
#                    for s in STATES], loc="lower right", fontsize="small")
# save(fig, "fax_xsec_parity_combined.png")


# %% Fluxes: FAX against ARTS line by line, both at high spectral resolution (Figures 5, 6 and E1)
# Both from arts_rte_fluxes.py (the same RTE pipeline, only the gas optics differ). The reference (ARTS)
# is drawn as dots, the model (FAX) as a grey line; error statistics in black, bias solid and RMS dashed.
PRESENT, PRE_INDUSTRIAL, QUADRUPLED = 0, 1, 2  # RFMIP variants
GRAVITY, CP_AIR = 9.80665, 1004.0  # m s-2, J kg-1 K-1
P_TOP = 10.0  # Pa, highest level shown
FLUX_BANDS = {"lw": "Longwave", "sw": "Shortwave"}
FLUX_UNIT, HEATING_UNIT = r"W m$^{-2}$", r"K day$^{-1}$"
DENSITY_NORM = LogNorm(1, 100)
MODEL_LINE_COLOR = "0.6"  # FAX as a light grey line under black ARTS dots


def net_fluxes(case, model, atm):
    """Net (down - up) flux per band, variant x column x level / W m-2, at the case's solar irradiance."""
    ds = xr.open_dataset(FLUXES / f"fluxes_{model}-highres_{case}.nc").transpose("variant", "col", "level")
    tsi_scale = float(atm["total_solar_irradiance"]) / 1361.0  # the pipeline runs at a fixed 1361 W m-2
    return {b: (tsi_scale if b == "sw" else 1.0) * (ds[f"{b}_flux_down"] - ds[f"{b}_flux_up"]).values for b in FLUX_BANDS}


def heating_rate(net_flux, p_level):
    """K day-1 on layers, from net (down - up) flux on levels."""
    return -np.diff(net_flux, axis=-1) / np.diff(p_level, axis=-1) * GRAVITY / CP_AIR * 86400


def density_profile(ax, values, p, p_edges, symmetric, cmap="Blues"):
    """Per-layer histogram of values over columns, each layer normalised to 100 %."""
    keep = p.mean(0) > P_TOP
    values, p = values[:, keep], p[:, keep]
    if symmetric:
        lim = np.percentile(np.abs(values), 99.5)
        bins = np.linspace(-lim, lim, 41)
    else:
        bins = np.linspace(*np.percentile(values, [0.5, 99.5]), 41)
    y_edges = np.concatenate([[p.mean(0)[0] / 1.2], p_edges[keep[1:] & keep[:-1]], [p.mean(0)[-1] * 1.05]])
    counts = np.array([np.histogram(v, bins)[0] for v in values.T]).T  # bin x layer
    share = 100 * counts / counts.sum(0, keepdims=True)
    mesh = ax.pcolormesh(bins, y_edges / 100, np.ma.masked_equal(share, 0).T, cmap=cmap,
                         norm=DENSITY_NORM, rasterized=True)  # fmt: skip
    ax.axvline(0, color="0.6", lw=1, zorder=1)
    ax.set(yscale="log", ylim=(y_edges[-1] / 100, y_edges[0] / 100))
    offset_axis(ax)
    return mesh, values, p.mean(0) / 100


def error_profile(ax, error, p, p_edges):
    """Error histogram with the bias (solid) and RMS error (dashed) on top."""
    mesh, error, p_mean = density_profile(ax, error, p, p_edges, symmetric=True)
    ax.plot(error.mean(0), p_mean, color="k", lw=1.6, label="Bias")
    ax.plot(np.sqrt((error**2).mean(0)), p_mean, color="k", lw=1.6, ls="--", label="RMS error")
    ax.set_xlabel("FAX $-$ ARTS")
    return mesh


def profile_stats(name, error, p, unit):
    """Print where the bias and RMS error peak, over all levels and below 10 and 100 hPa."""
    keep = p.mean(0) > P_TOP
    e, p = error[:, keep], p.mean(0)[keep] / 100
    bias, rms = e.mean(0), np.sqrt((e**2).mean(0))
    for label, m in (("all", p > 0), ("p > 10 hPa", p > 10), ("p > 100 hPa", p > 100)):
        i, j = np.argmax(rms * m), np.argmax(np.abs(bias) * m)
        print(f"{name} {label}: max RMS {rms[i]:.3f} at {p[i]:.3g} hPa, max |bias| {bias[j]:+.3f} at {p[j]:.3g} hPa, "
              f"max |error| {np.abs(e[:, m]).max():.3f} {unit}")
    print(f"{name} top / surface: bias {bias[0]:+.3f} / {bias[-1]:+.3f}, RMS {rms[0]:.3f} / {rms[-1]:.3f} {unit}")


# %% RFMIP fluxes, variant x column x level, top level first
atm = xr.open_dataset(CASES["rfmip"])
p_level = atm["pres_level"].transpose("col", "level").values
p_layer = atm["pres_layer"].transpose("col", "layer").values
assert (p_level[:, 0] < p_level[:, -1]).all()
p_edges_level = np.sqrt(p_level.mean(0)[1:] * p_level.mean(0)[:-1])
p_edges_layer = np.sqrt(p_layer.mean(0)[1:] * p_layer.mean(0)[:-1])

flux = {model: net_fluxes("rfmip", model, atm) for model in ("arts", "fax")}
forcing = {m: sum(f[QUADRUPLED] - f[PRE_INDUSTRIAL] for f in fb.values()) for m, fb in flux.items()}  # net
heating = {m: {b: heating_rate(f[PRESENT], p_level) for b, f in fb.items()} for m, fb in flux.items()}


# %% Figure 5: net flux errors (present day) and net 4xCO2 forcing errors through the column
error_panels = [
    ("Longwave net flux", flux["fax"]["lw"][PRESENT] - flux["arts"]["lw"][PRESENT]),
    ("Shortwave net flux", flux["fax"]["sw"][PRESENT] - flux["arts"]["sw"][PRESENT]),
    (r"4$\times$CO$_2$ forcing, $F_{4\times}$", forcing["fax"] - forcing["arts"]),
]
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6), sharey=True)
for ax, letter, (title, error) in zip(axes, "abc", error_panels):
    profile_stats(f"Fig 5{letter}", error, p_level, "W m-2")
    mesh = error_profile(ax, error, p_level, p_edges_level)
    ax.set_title(f"{title} / {FLUX_UNIT}", fontsize="medium")
    panel_label(ax, letter, y=0.06)
axes[0].set_ylabel("Pressure / hPa")
axes[0].legend(loc="upper left", fontsize="small")
fig.colorbar(mesh, ax=axes, label="Columns / %", shrink=0.8, pad=0.02)
save(fig, "flux_and_forcing_errors.png")


# %% Figure 6: heating rates of ARTS beside the FAX errors, present day
fig, axes = plt.subplots(1, 4, figsize=(11.5, 4.6), sharey=True)
for j, band in enumerate(FLUX_BANDS):
    reference = heating["arts"][band]
    mesh_reference, values, p_mean = density_profile(
        axes[2 * j], reference, p_layer, p_edges_layer, symmetric=False, cmap="Greys"
    )
    axes[2 * j].plot(values.mean(0), p_mean, color="k", lw=1.6)
    axes[2 * j].set_xlabel("ARTS")
    print(f"Fig 6 {band} ARTS mean heating: {values.mean(0)[np.argmin(np.abs(p_mean - 1))]:.1f} near 1 hPa, "
          f"{values.mean(0)[0]:.1f} at {p_mean[0]:.2g} hPa K day-1")
    profile_stats(f"Fig 6 {band} heating", heating["fax"][band] - reference, p_layer, "K day-1")
    mesh_error = error_profile(axes[2 * j + 1], heating["fax"][band] - reference, p_layer, p_edges_layer)
    axes[2 * j].set_title(f"{FLUX_BANDS[band]} heating rate / {HEATING_UNIT}", fontsize="medium", x=1.1)
    for k in range(2):
        panel_label(axes[2 * j + k], "abcd"[2 * j + k], y=0.06)
axes[0].set_ylabel("Pressure / hPa")
axes[1].legend(loc="upper left", fontsize="small")
# one bar per colour map, side by side, sharing the ticks and label of the outer one
box = axes[-1].get_position()
for k, mesh in enumerate((mesh_reference, mesh_error)):
    cax = fig.add_axes([box.x1 + 0.03 + 0.025 * k, box.y0 + 0.1 * box.height, 0.015, 0.8 * box.height])
    colorbar = fig.colorbar(mesh, cax=cax)
    if k == 0:
        colorbar.ax.tick_params(right=False, labelright=False)
colorbar.set_label("Columns / %")
save(fig, "heating_rate_errors.png")


# %% Significant lines for Figure B1, and how isolated they are in Doppler and Lorentz widths
# (the isolation figures are not in the paper and are commented out)
# A line is significant if it reaches optical depth 1e-4 through the whole air column
# at its gas's typical maximum VMR (1000 hPa, 300 K).
T_ISO, P_ISO = 300.0, 1000e2
AIR_COLUMN = 2.15e25  # molecules / cm^2
VMR_MAX = {"H2O": 0.04, "CO2": 420e-6, "O3": 10e-6, "CH4": 1.9e-6}
ISOTOPOLOGUES = {"H2O": "H2O-161", "CO2": "CO2-626", "O3": "O3-666", "CH4": "CH4-211"}

lines = {}
for sp, isotopologue in ISOTOPOLOGUES.items():
    catalog = LBL.from_arts_catalog(isotopologue).lines
    peak = np.array([ln.profile(np.array([ln.nu0]), P_ISO, T_ISO)[0] for ln in catalog])
    keep = peak * VMR_MAX[sp] * AIR_COLUMN > 1e-4
    lines[sp] = sorted((ln for ln, k in zip(catalog, keep) if k), key=lambda ln: ln.nu0)
    print(f"{sp}: {len(lines[sp])}/{len(catalog)} significant lines")

# widths = {
#     "doppler": ("Doppler width", r"$\alpha_D$, 300 K", lambda ln: ln.doppler_sigma(T_ISO)),
#     "lorentz": ("Lorentz width", r"$\gamma$, 1000 hPa & 300 K",
#                 lambda ln: ln.lorentz_gamma(P_ISO, T_ISO)),
# }
# for key, (name, symbol, width_of) in widths.items():
#     fig, (ax_count, ax_gap) = plt.subplots(1, 2, figsize=(11, 4.5))
#     for sp in SPECIES:
#         nu0 = np.array([ln.nu0 for ln in lines[sp]])
#         width = np.array([width_of(ln) for ln in lines[sp]])
#
#         n_neighbours = (np.searchsorted(nu0, nu0 + width, side="right")
#                         - np.searchsorted(nu0, nu0 - width, side="left") - 1)
#         ax_count.hist(n_neighbours, bins=np.arange(-0.5, max(n_neighbours.max(), 6) + 1.5),
#                       density=True, cumulative=True, histtype="step", lw=2,
#                       color=SPECIES_COLORS[sp], label=SPECIES_LABELS[sp])
#
#         gap = np.minimum(np.diff(nu0, prepend=-np.inf), np.diff(nu0, append=np.inf)) / width
#         gap = np.sort(gap[gap >= 1e-3])  # smaller gaps are duplicate catalogue entries
#         ax_gap.plot(gap, np.arange(1, len(gap) + 1) / len(gap), color=SPECIES_COLORS[sp], lw=2)
#
#     ax_count.set_xlim(-0.5, 5.5)
#     ax_count.set_ylim(0, 1.02)
#     ax_count.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=6))
#     ax_count.set_xlabel(f"neighbours within one {name} ({symbol})")
#     ax_count.set_ylabel("cumulative fraction of lines")
#     ax_count.legend(loc="lower right")
#
#     ax_gap.axvline(1.0, color="0.7", lw=1.1, ls=(0, (4, 3)), zorder=1)
#     ax_gap.annotate(f"1 {name}", (1.0, 1.0), xytext=(5, -12), textcoords="offset points",
#                     fontsize="small", color="0.45")
#     ax_gap.set_xscale("log")
#     ax_gap.set_xlim(10**-3.3, 10**3.5)
#     ax_gap.set_ylim(0, 1.02)
#     ax_gap.set_xlabel(f"nearest-neighbour gap / {name} ({symbol})")
#     ax_gap.set_ylabel("cumulative fraction of lines")
#
#     for ax, letter in ((ax_count, "a"), (ax_gap, "b")):
#         offset_axis(ax)
#         panel_label(ax, letter)
#     fig.tight_layout()
#     save(fig, f"line_isolation_{key}.png")


# %% Figure B1: mean number of neighbours within one Voigt half width, against pressure
# Shading spans the 25-75 % range over lines of the neighbour count averaged in each line's 50 cm^-1
# window: how much crowding varies across the spectrum. Its mean is the line drawn.
WINDOW = 50.0  # cm^-1
p_iso = np.geomspace(0.1, 1000, 40) * 100
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for sp in SPECIES:
    nu0 = np.array([ln.nu0 for ln in lines[sp]])
    alpha_hwhm = LN2 * np.array([ln.doppler_sigma(T_ISO) for ln in lines[sp]])
    gamma_per_pa = np.array([ln.lorentz_gamma(1.0, T_ISO) for ln in lines[sp]])
    mean_neighbours, quartiles = [], []
    for p_i in p_iso:
        gamma = gamma_per_pa * p_i
        width = 0.5346 * gamma + np.sqrt(
            0.2166 * gamma**2 + alpha_hwhm**2
        )  # Voigt half width
        n_neighbours = (
            np.searchsorted(nu0, nu0 + width, side="right")
            - np.searchsorted(nu0, nu0 - width, side="left")
            - 1
        )
        mean_neighbours.append(n_neighbours.mean())
        window = np.floor(nu0 / WINDOW)
        _, index, size = np.unique(window, return_inverse=True, return_counts=True)
        window_mean = np.bincount(index, n_neighbours) / size
        quartiles.append(np.percentile(window_mean[index], [25, 75]))
    mean = np.array(mean_neighbours)
    print(f"Fig B1 {sp}: mean neighbours {mean[p_iso < 10e2].min():.2f}-{mean[p_iso < 10e2].max():.2f} below 10 hPa, "
          f"reaches 1 at {10 ** np.interp(0, np.log10(mean), np.log10(p_iso / 100), right=np.nan):.3g} hPa")
    low, high = np.maximum(np.array(quartiles).T, 0.03)
    ax.fill_betweenx(p_iso / 100, low, high, color=SPECIES_COLORS[sp], alpha=0.15, lw=0)
    ax.plot(
        mean_neighbours,
        p_iso / 100,
        color=SPECIES_COLORS[sp],
        lw=2,
        label=SPECIES_LABELS[sp],
    )
ax.axvline(1, color="0.7", lw=1.1, ls=(0, (4, 3)), zorder=1)
ax.set(
    xscale="log",
    yscale="log",
    ylim=(1000, 0.1),
    xlim=(0.03, 30),
    xlabel="Mean number of neighbours\nwithin one Voigt half width",
    ylabel="Pressure / hPa",
)
ax.legend(loc="upper right")
offset_axis(ax)
save(fig, "line_isolation_vs_pressure.png")


# %% Figure D1: FAX error against the ARTS cross section (a-c) and against position within the
# line that dominates the cross section there (d-f). Whole files, keeping only cross sections above
# both the relevance floor used in training and SIGMA_MIN. Position is the distance from the dominant
# line's centre in its own Voigt half widths: < 1 is the core, 1-10 the near wing, > 10 the far wing.
SIGMA_MIN = 1e-30  # m^2, smallest cross section shown
N_CANDIDATES = 8  # nearest catalogue lines on each side considered for the dominant one
nu_all = np.concatenate([nu[b] for b in BANDS])
log_lbl, log_error, log_distance = {}, {}, {}
for sp in SPECIES:
    lbl = np.concatenate([xsec_lbl[b][sp] for b in BANDS], axis=1)
    model = np.concatenate([xsec_model[b][sp] for b in BANDS], axis=1)
    lbl = np.where(lbl > max(xsec_relevance_floor(sp), SIGMA_MIN), lbl, np.nan)
    log_lbl[sp], log_error[sp] = np.log10(lbl), np.log10(model / lbl)

    catalog = LBL.from_arts_catalog(sp).lines
    lines_sp = Line(
        **{
            f.name: np.array([getattr(ln, f.name) for ln in catalog])
            for f in fields(Line)
        }
    )
    nearest = np.searchsorted(lines_sp.nu0, nu_all)[:, None] + np.arange(
        -N_CANDIDATES, N_CANDIDATES
    )
    nearest = np.clip(nearest, 0, len(catalog) - 1)
    log_distance[sp] = np.empty_like(lbl)
    for j, (p_j, T_j) in enumerate(zip(p_states, T_states)):
        sigma, gamma = lines_sp.doppler_sigma(T_j), lines_sp.lorentz_gamma(p_j, T_j)
        contribution = lines_sp.strength(T_j)[nearest] * voigt(
            nu_all[:, None] - lines_sp.nu0[nearest], sigma[nearest], gamma[nearest]
        )
        dominant = nearest[np.arange(len(nu_all)), contribution.argmax(axis=1)]
        half_width = 0.5346 * gamma + np.sqrt(
            0.2166 * gamma**2 + (LN2 * sigma) ** 2
        )  # Voigt
        log_distance[sp][j] = np.log10(
            np.abs(nu_all - lines_sp.nu0[dominant]) / half_width[dominant]
        )

for j, state in enumerate(STATES):
    e, d = (np.concatenate([v[sp][j] for sp in SPECIES]) for v in (log_error, log_distance))
    for region, m in (("core", d < 0), ("near wing", (d >= 0) & (d < 1)), ("far wing", d >= 1)):
        m &= np.isfinite(e)
        print(f"Fig D1 {state} {region}: median {np.median(e[m]):+.3f}, "
              f"5-95% {np.percentile(e[m], 5):+.3f} to {np.percentile(e[m], 95):+.3f}")

rows = [
    (
        log_lbl,
        np.arange(np.log10(SIGMA_MIN), -19.5, 0.5),
        (np.log10(SIGMA_MIN), -20.5),
        r"log$_{10}$($\sigma_\mathrm{ARTS}$ / m$^2$)",
    ),
    (
        log_distance,
        np.arange(-2, 4.1, 0.2),
        (-2, 4),
        r"log$_{10}$($|\nu - \nu_0|\, /\, \Gamma_V$)",
    ),
]
fig, axes = plt.subplots(2, len(STATES), figsize=(11.5, 7.7), sharey=True)
for row, (x_values, bins, xlim, xlabel) in enumerate(rows):
    for j, state in enumerate(STATES):
        ax = axes[row, j]
        for sp in SPECIES:
            ax.scatter(
                x_values[sp][j],
                log_error[sp][j],
                s=1,
                alpha=0.1,
                color=SPECIES_COLORS[sp],
                edgecolors="none",
                rasterized=True,
            )
        x_all = np.concatenate([x_values[sp][j] for sp in SPECIES])
        e_all = np.concatenate([log_error[sp][j] for sp in SPECIES])
        finite = np.isfinite(x_all) & np.isfinite(e_all)
        which = np.digitize(x_all[finite], bins)
        centre, percentiles = [], []
        for b in range(1, len(bins)):
            if (which == b).sum() >= 200:
                centre.append((bins[b - 1] + bins[b]) / 2)
                percentiles.append(
                    np.percentile(e_all[finite][which == b], [5, 50, 95])
                )
        lo, med, hi = np.array(percentiles).T
        ax.plot(centre, med, color="k", lw=1.5)
        ax.plot(centre, lo, color="k", lw=1, ls="--")
        ax.plot(centre, hi, color="k", lw=1, ls="--")
        ax.axhline(0, color="0.6", lw=1, zorder=1)
        if row == 1:
            for x in (0, 1):
                ax.axvline(x, color="0.7", lw=1.1, ls=(0, (4, 3)), zorder=1)
        ax.set(xlim=xlim, ylim=(-0.5, 0.5), xlabel=xlabel)
        if row == 0:
            ax.set_title(
                f"{state.capitalize()} ({p_states[j] / 100:g} hPa, {T_states[j]:g} K)",
                fontsize="medium",
            )
        offset_axis(ax)
        panel_label(ax, "abcdef"[row * len(STATES) + j], y=0.06)
    axes[row, 0].set_ylabel(r"$\log_{10}$(FAX / ARTS)")
for x, text in ((-1, "Core"), (0.5, "Near\nwing"), (2.5, "Far wing")):
    axes[1, 0].text(x, 0.48, text, ha="center", va="top", fontsize="small", color="0.4")
fig.subplots_adjust(hspace=0.35)
fig.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            ms=5,
            color=SPECIES_COLORS[sp],
            label=SPECIES_LABELS[sp],
        )
        for sp in SPECIES
    ],
    loc="upper center",
    ncol=len(SPECIES),
    bbox_to_anchor=(0.5, 0.97),
)
save(fig, "fax_error_vs_cross_section_and_line_position.png")


# %% Figure E1: 2xCO2 forcing, clear-sky feedback parameter and climate sensitivity against Ts
# Tropical moist adiabats at fixed relative humidity (make_moist_adiabats.py), from the net downward TOA
# flux N (longwave + shortwave): F2x = N(2xCO2) - N(1xCO2), lambda = dN/dTs at 1xCO2, ECS = -F2x / lambda.
moist = xr.open_dataset(CASES["moist"])
Ts = moist["surface_temperature"].isel(variant=0).values
toa_level = int(np.argmin(moist["pres_level"].isel(col=0).values))  # the file runs surface first
toa = {m: sum(net_fluxes("moist", m, moist).values())[..., toa_level] for m in ("arts", "fax")}
quantities = {  # title: (function of N, axis label)
    r"2$\times$CO$_2$ forcing": (lambda n: n[1] - n[0], rf"$F_{{2\times}}$ / {FLUX_UNIT}"),
    "Feedback parameter": (lambda n: np.gradient(n[0], Ts), r"$\lambda$ / W m$^{-2}$ K$^{-1}$"),
    "Equilibrium climate sensitivity": (lambda n: -(n[1] - n[0]) / np.gradient(n[0], Ts), "ECS / K"),
}
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharex=True, gridspec_kw={"wspace": 0.35})
for ax, letter, (title, (func, unit)) in zip(axes, "abc", quantities.items()):
    ax.plot(Ts, func(toa["fax"]), color=MODEL_LINE_COLOR, lw=2, label="FAX", zorder=1)
    ax.plot(Ts, func(toa["arts"]), color="k", ls="none", marker="o", ms=3.5, label="ARTS")
    ax.set(title=title, xlabel=r"$T_\mathrm{s}$ / K", ylabel=unit)
    offset_axis(ax)
    panel_label(ax, letter, x=-0.2, y=1.12)
axes[1].legend(loc="lower right")
save(fig, "moist_adiabat_forcing_feedback.png")
for name, (func, _) in zip(("F2x", "lambda", "ECS"), quantities.values()):
    diff = func(toa["fax"]) - func(toa["arts"])
    i = np.argmax(np.abs(diff))
    print(f"Fig E1 {name}: max |FAX - ARTS| {diff[i]:+.3f} at Ts {Ts[i]:g} K")
ecs = quantities["Equilibrium climate sensitivity"][0](toa["arts"])
print(f"Fig E1 ARTS ECS max {ecs.max():.2f} K at Ts {Ts[ecs.argmax()]:g} K")

# %%
