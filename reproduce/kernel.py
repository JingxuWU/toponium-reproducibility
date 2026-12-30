"""Reduced threshold kernel, PS conversion, and one static-potential insertion."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.optimize import root
from scipy.special import digamma

CF, NC = 4 / 3, 3
BETA0, A1 = 23 / 3, 43 / 9
M_POLE, WIDTH, ALPHA0, SCALE0, HARD_ALPHA = 172.5, 1.42, 0.1415, 30, 0.0992
HARD_SOURCE = -M_POLE**2 / 16
EULER = np.euler_gamma


def running(alpha, start, stop):
    return alpha / (1 + alpha * BETA0 / (2 * np.pi) * np.log(stop / start))


def ps_shift(alpha, scale, mu_f, nlo):
    if mu_f == 0:
        return 0.0
    correction = alpha / (4 * np.pi) * (A1 + 2 * BETA0 * (1 + np.log(scale / mu_f)))
    return CF * alpha * mu_f / np.pi * (1 + nlo * correction)


@dataclass(frozen=True)
class Kernel:
    mu_f: float = 20
    scale: float = SCALE0
    subtraction_scale: float = SCALE0
    hard_scale: float = 2 * M_POLE
    width: float = WIDTH
    nlo: bool = False
    pole_kinetic: bool = False
    hard_current: bool = True
    insertion_weight: float = 1.0

    @property
    def alpha(self):
        return running(ALPHA0, SCALE0, self.scale)

    @property
    def shift(self):
        return ps_shift(self.alpha, self.scale, self.mu_f, self.nlo)

    @property
    def mass(self):
        return M_POLE - self.shift

    @property
    def kinetic(self):
        return M_POLE if self.pole_kinetic else self.mass

    def coupling(self, g):
        alpha_h = running(HARD_ALPHA, 2 * M_POLE, self.hard_scale)
        current = 1 - 1.5 * CF * alpha_h / np.pi
        return NC * g**2 * (current if self.hard_current else 1)**2 / (2 * M_POLE)

    def green(self, energy):
        """Energy is measured from twice m_PS, with the residual mass inside H."""
        z = np.asarray(energy) - 2 * self.shift + 1j * self.width
        value = coulomb(z, self.kinetic, self.alpha, self.subtraction_scale)
        if self.nlo and self.insertion_weight:
            if z.ndim:
                correction = np.array([insertion(complex(w), self.kinetic, self.alpha, self.scale)
                                       for w in z.flat]).reshape(z.shape)
            else:
                correction = insertion(complex(z), self.kinetic, self.alpha, self.scale)
            value = value + self.insertion_weight * correction
        return value

    def denominator(self, energy, detuning, g, extra):
        q = self.coupling(g)
        return energy - detuning + 0.5j * extra + q * (
            self.green(energy) - self.green(detuning).real
        )

    def transmission(self, energy, detuning, g, extra, source=HARD_SOURCE):
        q = self.coupling(g)
        if q == 0:
            return np.ones_like(energy, dtype=complex)
        green = self.green(energy)
        denominator = self.denominator(energy, detuning, g, extra)
        return 1 + q * (source - green) / denominator


def coulomb(z, mass, alpha, scale):
    strength = CF * alpha
    kappa = np.sqrt(-mass * z + 0j)
    lam = mass * strength / (2 * kappa)
    return -mass / (4 * np.pi) * (kappa + mass * strength * (
        np.log(2 * kappa / scale) + digamma(1 - lam) + 2 * EULER - 0.5
    ))


@lru_cache(maxsize=8192)
def insertion(z, mass, alpha, scale, *, scan_points=1001, r_min=1e-9,
              subtraction_scale=30, constant_only=False):
    """-G_C dV G_C with an energy-independent real radial subtraction."""
    kappa = np.sqrt(-mass * z + 0j)
    lam = mass * CF * alpha / (2 * kappa)
    r_max = 18 / kappa.real
    s_max = 2 * kappa * r_max
    term, series, derivative = 1, 1, 0
    for n in range(1, 13):
        term *= -(n - lam) * (n - 1 - lam) / (n * s_max)
        series += term
        derivative -= n * term / r_max
    radii = np.geomspace(r_min, r_max, scan_points)

    def radial(radius, state):
        value, slope = state
        return (slope, (kappa**2 - mass * CF * alpha / radius) * value)

    sol = solve_ivp(radial, (r_max, r_min),
                    np.array([1, -kappa + lam / r_max + derivative / series]),
                    t_eval=radii[::-1], rtol=1e-10, atol=1e-11, method='DOP853')
    if not sol.success:
        raise RuntimeError(sol.message)
    wave, slope = sol.y[:, ::-1]
    origin = wave[0] * (1 - mass * CF * alpha * r_min) - r_min * slope[0]
    difference = (wave / origin)**2 - np.exp(-2 * subtraction_scale * radii)
    coefficient = 1 if constant_only else A1 + 2 * BETA0 * (np.log(scale * radii) + EULER)
    integral = simpson(coefficient * difference, x=np.log(radii))
    return mass**2 / (4 * np.pi) * (CF * alpha**2 / (4 * np.pi)) * integral


def derivative(function, energy, step=2e-4):
    return (function(energy - 2 * step) - 8 * function(energy - step)
            + 8 * function(energy + step) - function(energy + 2 * step)) / (12 * step)


def solve_ep(kernel, extra=0.1, seed=None):
    def residual(values):
        x, y, d, g = values
        energy = x + 1j * y
        denominator = kernel.denominator(energy, d, g, extra)
        slope = 1 + kernel.coupling(g) * derivative(kernel.green, energy)
        return denominator.real, denominator.imag, slope.real, slope.imag

    shift = 2 * kernel.shift

    if seed is None:
        binding = kernel.kinetic * (CF * kernel.alpha)**2 / 4
        initial = [shift - binding, -0.82, shift - binding + .05, 0.21]
    else:
        e = seed['M'] - 2 * kernel.mass
        initial = [e.real, e.imag, seed['m_a'] - 2 * kernel.mass, seed['g']]
    sol = root(residual, initial, tol=5e-9, options={'eps': 1e-8, 'maxfev': 125})
    res = np.linalg.norm(residual(sol.x), ord=np.inf)
    if res > 1e-7:
        raise RuntimeError(f"EP solve failed for {kernel}: {res}")
    x, y, d, g = sol.x
    energy = complex(x, y)
    slope = kernel.coupling(g) * derivative(
        lambda e: derivative(kernel.green, e), energy, step=1e-3
    )
    return {'e_ps': energy, 'detuning_ps': d, 'g': g, 'M': 2 * kernel.mass + energy,
            'm_a': 2 * kernel.mass + d, 'slope2': slope, 'residual': res}


def find_pole(kernel, detuning, g, extra, start):
    def residual(values):
        value = kernel.denominator(complex(*values), detuning, g, extra)
        return value.real, value.imag

    sol = root(residual, [start.real, start.imag], tol=1e-10)
    if np.linalg.norm(residual(sol.x), ord=np.inf) > 1e-7:
        raise RuntimeError(f"Pole not found from {start}")
    return complex(*sol.x)


def follow(kernel, start, controls):
    poles = []
    previous = start
    for d, g, extra in controls:
        previous = find_pole(kernel, d, g, extra, previous)
        poles.append(previous)
    return np.array(poles)


def fixed_order_benchmark(energy, mass=M_POLE):
    """Ratio of pole residue to width times projected Born in the elastic channel."""
    beta = np.sqrt(1 - 4 * mass**2 / np.asarray(energy)**2)
    logarithm = 2 * np.arctanh(beta)
    triangle = -(logarithm - 1j * np.pi)**2 / 4
    return -triangle / triangle.imag


def momentum_green(energy, momentum, kernel, nodes=96, free=False):
    from scipy.special import roots_legendre
    kappa = np.sqrt(-kernel.kinetic * (np.asarray(energy) - 2 * kernel.shift + 1j * kernel.width))
    k2, p2 = kappa**2, np.asarray(momentum)**2
    if free:
        return kernel.kinetic / (k2 + p2)
    lam = (kernel.kinetic * CF * kernel.alpha / (2 * kappa))[..., None]
    if np.max(lam.real) >= 3:
        raise ValueError("Two endpoint subtractions require Re(lambda) < 3")
    t, weight = roots_legendre(nodes)
    t, weight = (t + 1) / 2, weight / 2
    u = t**2
    a, b = (k2 + p2)[..., None], (2 * (k2 - p2))[..., None]
    k2 = k2[..., None]
    ratio = b / a
    h0 = 4 * k2 / a**2
    h1 = -2 * ratio * h0
    # Rational expression for h(u)-h(0)-u h'(0), with the common u^2 explicit.
    d = 1 + ratio * u + u**2
    remainder = h0 * u**2 * ((3 * ratio**2 - 3) +
                (2 * ratio + 2 * ratio**3) * u +
                (4 * ratio**2 - 1) * u**2 + 2 * ratio * u**3) / d**2
    return kernel.kinetic * (np.sum(weight * 2 * t * u**(-lam) * remainder, axis=-1)
                             + (h0 / (1 - lam) + h1 / (2 - lam))[..., 0])
