"""Locally resolved energy integration for narrow mixed-channel line shapes."""
import numpy as np
from numpy.polynomial.legendre import leggauss


_NODES, _WEIGHTS = leggauss(16)
HALF_WIDTH_SWITCH = 0.06  # GeV for the 0.025 GeV uniform baseline grid.


def narrow_in_window(detuning, half_width, lower, upper):
    """Identify narrow positive half-widths inside or close to the energy window."""
    half_width = np.asarray(half_width)
    return ((0 < half_width) & (half_width < HALF_WIDTH_SWITCH)
            & (lower - HALF_WIDTH_SWITCH <= detuning)
            & (detuning <= upper + HALF_WIDTH_SWITCH))


def signed_spectrum_integral(kernel, source, detuning, coupling, extra_width,
                             lower, upper, weight, *, breakpoints=()):
    """Fold the signed spectrum, using geometric Gauss panels around the resonance.

    Energies and detuning use the common pole offset E-2*delta_m. The supplied
    weight may be scalar or bin-valued with the energy nodes on its last axis.
    A supplied breakpoint marks any derivative discontinuity of that weight.
    """
    shift = 2 * kernel.shift
    mix = kernel.coupling(coupling)
    at_peak = kernel.green(detuning + shift)
    half_width = extra_width / 2 + mix * at_peak.imag

    # The half-width sets the first panel scale. Geometric outer panels
    # resolve the tails while avoiding a uniformly tiny step across the window.
    span = max(abs(lower - detuning), abs(upper - detuning))
    n_panels = max(1, int(np.ceil(np.log2(span / half_width))))
    offsets = half_width * np.exp2(np.arange(n_panels + 1))
    internal = np.r_[detuning - offsets, detuning, detuning + offsets, breakpoints]
    edges = np.r_[lower, np.unique(internal[(lower < internal) & (internal < upper)]), upper]
    centers = (edges[1:] + edges[:-1]) / 2
    radii = (edges[1:] - edges[:-1]) / 2
    energy = (centers[:, None] + radii[:, None] * _NODES).ravel()
    quadrature = (radii[:, None] * _WEIGHTS).ravel()

    green = kernel.green(energy + shift)
    denominator = energy - detuning + .5j * extra_width + mix * (green - at_peak.real)
    correction = mix * (source - green) / denominator
    signed_density = (2 * correction.real + abs(correction)**2) * green.imag
    return np.sum(weight(energy) * (quadrature * signed_density), axis=-1)
