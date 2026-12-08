"""Regenerate M4 figures, numerical samples, and exact window-count tables."""

import csv
from fractions import Fraction
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_numerics import save_audit
from scripts.certify import save_certificate
from src.closures import response
from src.coefficient_bounds import coefficient_bounds
from src.error_propagation import band_count_on_cell
from src.independent_bvp import delta_inner_bvp, growing_root_bvp
from src.spectral_objects import delta_inner, growing_root, outer_jump


KINDS = ("kinetic", "fluid", "landau", "pade")
LABELS = ("Maxwellian", "Isothermal fluid", "Landau fluid", "Gauss–Hermite (8)")
COLORS = ("#18293b", "#bf512f", "#18766e", "#70549c")
MARKERS = ("o", "s", "^", "D")
LINESTYLES = ("-", "--", "-.", ":")
PHASE_COLORS = ("#f3f1e9", "#a7d2c6", "#bd532f", "#365889", "#929097")
WINDOW = (Fraction(3, 10), Fraction(9, 20))
PANELS, DEPTH = 256, 64


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure_heading(fig, title, detail):
    fig.text(.072, .965, title, va="top", fontsize=16, fontweight="semibold")
    fig.text(.072, .872, detail, va="top", fontsize=9.5, color="#394859")


def save_figure(fig, path, stem):
    fig.savefig(path/f"{stem}.pdf")
    fig.savefig(path/f"{stem}.png", dpi=320)
    plt.close(fig)


def response_figure(path):
    # Positive imaginary part avoids the boundary poles of the finite closures.
    x = np.linspace(-3, 3, 241)
    y = np.geomspace(.015, 2.5, 81)
    z = x[None, :] + 1j*y[:, None]
    values = [response(z, kind, order=8) for kind in KINDS]
    errors = [abs(r-values[0])/abs(values[0]) for r in values[1:]]
    with (path/"response_error.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = ["evidence", "Re_z", "Im_z", "kinetic_real", "kinetic_imag"]
        for kind in ("fluid", "landau", "GH8"):
            columns.extend([f"{kind}_real", f"{kind}_imag", f"{kind}_abs_rel_error"])
        writer.writerow(columns)
        for j, height in enumerate(y):
            for i, position in enumerate(x):
                ref = values[0][j, i]
                row = ["numerical", position, height, ref.real, ref.imag]
                for r, error in zip(values[1:], errors):
                    row.extend([r[j, i].real, r[j, i].imag, error[j, i]])
                writer.writerow(row)

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 4.45), sharey=True)
    fig.subplots_adjust(left=.078, right=.98, bottom=.29, top=.71, wspace=.14)
    figure_heading(fig, "Electron response error in the upper half-plane",
                   r"Numerical comparison with the Maxwellian response. The black contour marks 10% relative error.")
    levels = np.geomspace(1e-6, 1e1, 29)
    for ax, error, label, letter in zip(axes, errors, LABELS[1:], "abc"):
        field = ax.contourf(x, y, error, levels=levels, norm=LogNorm(levels[0], levels[-1]),
                            cmap="viridis", extend="both")
        ax.contour(x, y, error, levels=[.1], colors="#15191c", linewidths=.8)
        ax.set_yscale("log")
        ax.set_yticks([.02, .1, .5, 2], labels=["0.02", "0.1", "0.5", "2"])
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
        ax.set(xlabel=r"$\mathrm{Re}\,z$", xlim=(-3, 3), ylim=(y[0], y[-1]))
        ax.set_title(f"({letter})  {label}", loc="left")
    axes[0].set_ylabel(r"$\mathrm{Im}\,z$")
    bar_ax = fig.add_axes([.23, .117, .56, .027])
    bar = fig.colorbar(field, cax=bar_ax, orientation="horizontal",
                       ticks=10.**np.arange(-6, 2), spacing="proportional")
    bar.set_label(r"Relative response error  $|R_{\rm closure}-R_{\rm kin}|\,/\,|R_{\rm kin}|$")
    save_figure(fig, path, "response_error")


def comparison(reference, count):
    """Return CSV status and color index for a whole-cell comparison."""
    if reference is None or count is None:
        return "uncertain", 4
    if reference == count:
        return "equal", count
    return ("missed", 2) if reference > count else ("surplus", 3)


def phase_figure(path):
    k_edges = [Fraction(3, 5) + Fraction(i, 240) for i in range(73)]
    tau_edges = [Fraction(i, 20) for i in range(21)]
    kinds = KINDS[:3]
    bounds = {(tau, kind): coefficient_bounds(tau, kind, panels=PANELS, depth=DEPTH)
              for tau in tau_edges for kind in kinds}
    grids = {kind: np.empty((len(tau_edges)-1, len(k_edges)-1), int) for kind in kinds[1:]}
    rows = []
    for j, (tlo, thi) in enumerate(zip(tau_edges, tau_edges[1:])):
        for i, (klo, khi) in enumerate(zip(k_edges, k_edges[1:])):
            row = dict(method="exact_rational_enclosure", K_low=klo, K_high=khi,
                       tau_low=tlo, tau_high=thi, band_left=WINDOW[0], band_right=WINDOW[1],
                       panels=PANELS, depth=DEPTH, fluid_a=1)
            counts = {}
            for kind in kinds:
                # Screening decreases C in tau. Each extreme is rounded outwards.
                clo, chi = bounds[thi, kind][0], bounds[tlo, kind][1]
                count = band_count_on_cell(klo, khi, clo, chi, WINDOW)
                row[f"{kind}_C_low"], row[f"{kind}_C_high"] = clo, chi
                row[f"{kind}_window_count"] = "uncertain" if count is None else count
                counts[kind] = count
            for kind in kinds[1:]:
                status, grids[kind][j, i] = comparison(counts["kinetic"], counts[kind])
                row[f"{kind}_vs_kinetic"] = status
            rows.append(row)
    write_table(path/"phase_map.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.75), sharey=True)
    fig.subplots_adjust(left=.078, right=.978, bottom=.23, top=.70, wspace=.15)
    figure_heading(fig, "Mode counts in a finite growth window",
                   r"Whole-cell certificates for $0.30<g<0.45$,  $g=sL/(b d_e^2)$.  Each model has one unstable mode throughout this domain.")
    cmap = ListedColormap(PHASE_COLORS)
    norm = BoundaryNorm(np.arange(-.5, 5), cmap.N)
    for ax, kind, label, letter in zip(axes, kinds[1:], LABELS[1:], "ab"):
        ax.pcolormesh(np.array(k_edges, float), np.array(tau_edges, float), grids[kind],
                      shading="flat", cmap=cmap, norm=norm, edgecolors="face", linewidth=.1)
        ax.set(xticks=np.arange(.6, .91, .05), yticks=np.arange(0, 1.01, .2),
               xlabel=r"Harris wavenumber  $K=k_y L$")
        ax.set_title(f"({letter})  {label} vs. Maxwellian", loc="left")
    axes[0].set_ylabel(r"Temperature ratio  $\tau=T_i/T_e$")
    labels = ["Equal (0, 0)", "Equal (1, 1)", "Missed (1, 0)", "Surplus (0, 1)", "Uncertain"]
    fig.legend([Patch(facecolor=c, edgecolor="#686d70", linewidth=.45) for c in PHASE_COLORS],
               labels, loc="lower center", bbox_to_anchor=(.5, .064), ncols=5,
               columnspacing=1.8, handlelength=1.3, frameon=False)
    fig.text(.5, .036, "Window counts are ordered (Maxwellian, closure). Gray cells lack a whole-cell decision.",
             ha="center", fontsize=8.6, color="#394859")
    save_figure(fig, path, "phase_map")


def curve_figures(path):
    # s=gamma for the positive real eigenvalue; omega=i*gamma. L=1 throughout.
    K, tau, b, de, length = .75, .1, 1., .1, 1
    gammas = np.linspace(.0004, .0064, 41)
    eigenvalues = []
    for k_value in (.65, K, .85):
        load = outer_jump(k_value)
        for temperature in (0., tau, .5, 1.):
            kinetic = growing_root(load, b, de, temperature)
            for kind in KINDS:
                root = growing_root(load, b, de, temperature, kind, order=8)
                direct = growing_root_bvp(k_value, b, de, temperature, kind, order=8)
                eigenvalues.append(dict(evidence="numerical", K=k_value, tau=temperature, b=b,
                                        de=de, L=1, kind=kind, GH_order=8 if kind=="pade" else "",
                                        fluid_a=1 if kind=="fluid" else "", outer_jump=load,
                                        gamma_spectral=root, gamma_bvp=direct, g=root/(b*de**2),
                                        omega_real=0., omega_imag=root, gamma_kinetic=kinetic,
                                        signed_rel_to_kinetic=(root-kinetic)/kinetic,
                                        abs_rel_bvp_to_spectral=abs(direct-root)/root))
    write_table(path/"eigenvalues.csv", eigenvalues)

    fig, (curves, discrepancies) = plt.subplots(1, 2, figsize=(9.8, 4.9))
    fig.subplots_adjust(left=.083, right=.976, bottom=.23, top=.70, wspace=.36)
    figure_heading(fig, "Inner jump and matched growth rate",
                   r"Numerical benchmark at $K=0.75$,  $\tau=0.10$,  $b=L=1$,  $d_e=0.10$.  Circles on the Harris load mark matched eigenvalues.")
    load = outer_jump(K)
    curves.axhline(load, color="#666e73", linestyle=(0, (4, 3)), linewidth=.9)
    curves.text(.03, load+.06, "Harris load", fontsize=8, color="#46525b",
                transform=curves.get_yaxis_transform())
    rows = []
    kinetic = np.array([delta_inner(gamma, b, de, tau) for gamma in gammas])
    for kind, color, marker, style in zip(KINDS, COLORS, MARKERS, LINESTYLES):
        jumps = np.array([delta_inner(g, b, de, tau, kind, order=8) for g in gammas])
        # Fix the physical mesh scale across gamma for an independent quadrature.
        direct = np.array([delta_inner_bvp(g, b, de, tau, kind, order=8, scale=de**2)
                           for g in gammas])
        error = abs(direct-jumps)/abs(jumps)
        signed_gap = length*(jumps-kinetic)
        samples = zip(gammas, jumps, direct, kinetic, signed_gap, error)
        for g, jump, evaluated, ref, gap, discrepancy in samples:
            rows.append(dict(evidence="numerical", K=K, tau=tau, b=b, de=de, L=length,
                             kind=kind, GH_order=8 if kind=="pade" else "",
                             fluid_a=1 if kind=="fluid" else "", gamma=g, g=g/(b*de**2),
                             outer_jump=load, delta_spectral=jump, delta_bvp=evaluated,
                             delta_kinetic=ref, signed_rel_to_kinetic=(jump-ref)/ref,
                             abs_rel_bvp_to_spectral=discrepancy, signed_L_delta_to_kinetic=gap))
        curves.plot(gammas*1000, jumps, color=color, linestyle=style, lw=1.85)
        root = next(row["gamma_spectral"] for row in eigenvalues
                    if row["K"] == K and row["tau"] == tau and row["kind"] == kind)
        curves.plot(1000*root, load, "o", color=color, mec="white", mew=.65, ms=6)
        discrepancies.plot(gammas*1000, signed_gap, color=color, linestyle=style, lw=1.85,
                           marker=marker, markevery=(5, 10), mfc="white", mew=.9, ms=4.3)
    write_table(path/"delta_curves.csv", rows)
    curves.set_title("(a)  Two-sided matching", loc="left")
    curves.set_ylabel(r"Normalized slope jump  $L\Delta'(\gamma)$")
    curves.set_ylim(bottom=0.)
    discrepancies.set_title("(b)  Signed closure discrepancy", loc="left")
    discrepancies.set_ylabel(r"$L\,[\Delta'_q(\gamma)-\Delta'_{\rm kin}(\gamma)]$")
    discrepancies.margins(y=.10)
    for ax in (curves, discrepancies):
        ax.set(xlabel=r"Growth rate  $\gamma$  ($10^{-3}$)", xlim=(.2, 6.6),
               xticks=range(1, 7))
        ax.grid(axis="y", color="#e0e5e7", linewidth=.6)
        ax.set_axisbelow(True)
    handles = [Line2D([], [], color=c, marker=m, markerfacecolor="white", linestyle=l, ms=4)
               for c, m, l in zip(COLORS, MARKERS, LINESTYLES)]
    fig.legend(handles, LABELS, loc="lower center", ncols=4, bbox_to_anchor=(.5, .045),
               columnspacing=2.1, frameon=False)
    save_figure(fig, path, "delta_curves")


def main():
    results_path = Path(__file__).resolve().parents[1]/"results"
    results_path.mkdir(exist_ok=True)
    save_certificate(results_path)
    save_audit(results_path)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10.5, "axes.labelsize": 9.5, "axes.titlepad": 7,
                         "axes.edgecolor": "#515d64", "axes.linewidth": .65,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        response_figure(results_path)
        phase_figure(results_path)
        curve_figures(results_path)


if __name__ == "__main__":
    main()
