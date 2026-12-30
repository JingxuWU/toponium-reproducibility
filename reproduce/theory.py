"""Generate the revised threshold tables and theory figures."""
import csv
import json
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator
from scipy.integrate import simpson
from scipy.optimize import minimize_scalar

from plot_style import BLUE, RUST, TEAL, PURPLE, INK, MUTED, DATA, prepare_output_dirs, paper_axes, panel_label, save

from kernel import (CF, HARD_SOURCE, M_POLE, Kernel, coulomb, derivative, find_pole,
                    fixed_order_benchmark, follow, insertion, momentum_green, solve_ep)

def ep_table():
    rows = {}
    for name, kernel in [
        ('Pole, Coulomb', Kernel(mu_f=0)),
        ('PS, Coulomb', Kernel()),
        ('Pole, one insertion', Kernel(mu_f=0, nlo=True)),
        ('PS, one insertion', Kernel(nlo=True)),
        *[(f'PS scale {f}', Kernel(mu_f=f, nlo=True)) for f in (10, 15, 25, 30)],
        *[(f'Soft scale {s}', Kernel(scale=s, nlo=True)) for s in (15, 20, 40, 60)],
        *[(f'Hard scale {s}', Kernel(hard_scale=s, nlo=True)) for s in (172.5, 690)],
        *[(f'Top width {w}', Kernel(width=w, nlo=True)) for w in (1.27, 1.61)],
        ('PS, one insertion, pole kinetic', Kernel(nlo=True, pole_kinetic=True)),
    ]:
        if kernel.scale == 30:
            ep = solve_ep(kernel)
        else:
            ep = solve_ep(replace(kernel, scale=30))
            for scale in np.geomspace(30,kernel.scale,9)[1:]:
                ep = solve_ep(replace(kernel,scale=float(scale)),seed=ep)
        print(name, round(ep['M'].real,5), round(ep['g'],5), flush=True)
        rows[name] = [name, kernel.mass, 2 * kernel.shift, ep['g'], ep['detuning_ps'],
                      ep['e_ps'].real, ep['e_ps'].imag, ep['M'].real, ep['m_a'],
                      ep['residual'], abs(ep['slope2']), control_jacobian(kernel, ep)]
    with (DATA / 'ep_scan.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['input', 'mPS', '2dm', 'g_ep', 'delta_A', 'ReEps', 'ImEps', 'ReM',
                         'mA', 'max_residual', 'abs_D_EE', 'control_jacobian_GeV'])
        writer.writerows(rows.values())
    with (DATA / 'ep_table.tex').open('w') as out:
        for row in rows.values():
            name, mass, shift, coupling, detuning, ere, eim, mre = row[:8]
            if name in ('PS scale 15', 'PS scale 25', 'Soft scale 20', 'Soft scale 40',
                        'PS, one insertion, pole kinetic'):
                continue
            out.write(f'{name} & {mass:.3f} & {shift:.3f} & {coupling:.4f} & '
                      f'{detuning:.3f} & {ere:.3f} & {eim:.3f} & {mre:.3f} ' + chr(92)*2 + '\n')
        out.write(r'\bottomrule' + '\n')
    np.testing.assert_allclose(rows['Pole, one insertion'][3:4],
                              rows['PS, one insertion, pole kinetic'][3:4], atol=3e-8)
    np.testing.assert_allclose(rows['Pole, one insertion'][7], rows['PS, one insertion, pole kinetic'][7],
                              atol=3e-8, rtol=0)
    return rows


def control_jacobian(kernel, ep, extra=0.1):
    # Coordinates are (g_t, delta_A); rows are (Re D, Im D).
    g, e, d = ep['g'], ep['e_ps'], ep['detuning_ps']
    d_delta = -1 - kernel.coupling(g)*derivative(kernel.green,d).real
    imag_d_g = -2*(e.imag+extra/2)/g
    determinant = -d_delta*imag_d_g
    if abs(determinant) < 1e-4:
        raise RuntimeError('EP controls are not transverse')
    return float(determinant)


def verify_insertion():
    kernel = Kernel(nlo=True)
    z = -1.5 + .61j
    m, a, mu = kernel.kinetic, kernel.alpha, kernel.scale
    ref = -3 + 1.2j
    measured = insertion(z, m, a, mu, constant_only=True) - insertion(ref, m, a, mu, constant_only=True)
    h = 1e-5
    expected = a*a/(4*np.pi) * (
        coulomb(z, m, a+h, mu) - coulomb(z, m, a-h, mu)
        - coulomb(ref, m, a+h, mu) + coulomb(ref, m, a-h, mu)
    ) / (2*h)
    central = insertion(z, m, a, mu)
    refined = insertion(z, m, a, mu, scan_points=2001, r_min=1e-10)
    shifted = insertion(z, m, a, mu, subtraction_scale=60) - central
    error = abs(measured/expected - 1)
    quadrature_error = abs(central-refined)/max(1, abs(refined))
    assert error < 5e-6 and quadrature_error < 5e-6 and abs(shifted.imag) < 1e-8
    return [error, quadrature_error, abs(shifted.imag)]


def pole_plots(kernel, ep):
    shift, d, g, energy = 2 * kernel.shift, ep['detuning_ps'], ep['g'], ep['e_ps']
    e1 = shift - kernel.kinetic * (CF * kernel.alpha)**2 / 4 - 1j * kernel.width
    coupling = np.linspace(.002, g - .00002, 190)
    starts = [e1 + 1e-5, d - .05j]
    branches = [follow(kernel, start, [(d, value, .1) for value in coupling]) for start in starts]
    fig, ax = plt.subplots(figsize=(6.0, 3.45), layout='constrained')
    paper_axes(ax)
    for branch in branches:
        points = np.column_stack((branch.real-shift+2*M_POLE, branch.imag))
        segments = np.stack((points[:-1], points[1:]), axis=1)
        collection = LineCollection(segments, cmap='cividis', norm=plt.Normalize(0, g), linewidth=2.65)
        collection.set_array((coupling[1:] + coupling[:-1]) / 2)
        ax.add_collection(collection)
        ax.scatter(*points[0], facecolors='white', edgecolors=INK, s=35, linewidths=1.15, zorder=5)
    ax.scatter(ep['M'].real, ep['M'].imag, marker='*', s=155, color=RUST, edgecolors='white', linewidths=.5, label='Exceptional point', zorder=6)
    ax.autoscale()
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set(xlabel=r'$\mathrm{Re}\,M_p$ [GeV]', ylabel=r'$\mathrm{Im}\,M_p$ [GeV]')
    ax.margins(x=.10, y=.12)
    bar = fig.colorbar(collection, ax=ax, label=r'$g_t$', fraction=.050, pad=.035)
    bar.set_ticks([0, .05, .10, .15, .20])
    ax.legend(loc='upper left')
    save(fig, 'poles')

    dg = np.geomspace(1e-7, 1e-3, 17)
    q = kernel.coupling(g)
    cg = -4 * q / g * (kernel.green(energy)-kernel.green(d).real) / ep['slope2']
    delta = np.sqrt(cg * dg)
    roots = np.array([[find_pole(kernel, d, g+x, .1, energy+s*y) for s in (-1, 1)]
                      for x, y in zip(dg, delta)])
    split = abs(roots[:, 1] - roots[:, 0])
    fig, ax = plt.subplots(figsize=(5.9, 3.3), layout='constrained')
    paper_axes(ax)
    ax.loglog(dg, 2*abs(delta), c=BLUE, label=r'Leading $\sqrt{\Delta g_t}$ term')
    ax.loglog(dg, split, 'o', mfc='white', mec=RUST, mew=1.15, ms=4.8, label='Continued roots')
    ax.margins(x=.045, y=.10)
    ax.set(xlabel=r'$\Delta g_t$', ylabel=r'$|M_+-M_-|$ [GeV]')
    ax.legend(loc='upper left')
    save(fig, 'splitting')
    phase = np.linspace(0, 4*np.pi, 257)
    controls = list(zip(d+.02*np.sin(phase), g+.002*np.cos(phase), np.full(len(phase), .1)))
    start_delta = np.sqrt(cg*.002)
    loop = np.array([follow(kernel, energy+s*start_delta, controls) for s in (-1, 1)])
    np.testing.assert_allclose(loop[:, 128], loop[::-1, 0], atol=1e-7)
    np.testing.assert_allclose(loop[:, -1], loop[:, 0], atol=1e-7)
    return {'prefactor': float(2*abs(np.sqrt(cg))), 'exponent': float(np.polyfit(np.log(dg), np.log(split), 1)[0]),
            'exchange_mismatch_GeV': float(max(abs(loop[:, 128]-loop[::-1, 0])))}


def line_plots():
    lo, nlo = Kernel(), Kernel(nlo=True)
    x = np.linspace(-7, 10, 161)
    fig, ax = plt.subplots(figsize=(6.25, 3.45), layout='constrained')
    paper_axes(ax)
    ax.axvline(0, c=MUTED, lw=.7, ls=':', alpha=.65)
    ax.plot(x, coulomb(x+1j*lo.width, lo.kinetic, 0, lo.scale).imag, '--', c=MUTED, label='Free')
    ax.plot(x, lo.green(x+2*lo.shift).imag, c=BLUE, label='Coulomb')
    ax.plot(x, nlo.green(x+2*nlo.shift).imag, c=TEAL, label='Coulomb + one static insertion')
    ax.set(xlabel=r'$M-2m_{\mathrm{pole}}$ [GeV]', ylabel=r'$\mathrm{Im}\,G$ [GeV$^2$]')
    ax.legend(loc='lower center',bbox_to_anchor=(.50,1.015),ncols=3,columnspacing=1.25)
    save(fig, 'green')

    lo = Kernel(hard_current=False)
    s, da, g = 2*lo.shift, 2*lo.shift-1.2, .30
    x = np.linspace(-7, 10, 551)
    e = x+s
    baseline = lo.green(e).imag
    T = lo.transmission(e, da, g, .1)
    fig, ax = plt.subplots(figsize=(6.55, 3.7), layout='constrained')
    paper_axes(ax)
    ax.axhline(0, color=MUTED, lw=.7)
    for val, label, style, color, weight in [
        (abs(T)**2*baseline, 'Coherent total', '-', BLUE, 2.25),
        (baseline, 'QCD singlet', '--', MUTED, 1.55),
        (abs(T-1)**2*baseline, 'Squared correction', ':', TEAL, 1.85),
        (2*(T-1).real*baseline, 'Interference', '-.', RUST, 1.75),
        (abs(lo.transmission(e, da, g, .1, source=0))**2*baseline,
          'Continuum source only', (0,(6,2.0,1.1,2.0)), PURPLE, 1.45)]:
        ax.plot(x+2*M_POLE, val, ls=style, c=color, lw=weight, label=label)
    ax.set(xlabel=r'$M$ [GeV]', ylabel=r'$\rho_{tt}$ [GeV$^2$]')
    ax.legend(loc='lower center', bbox_to_anchor=(.5,1.015), ncols=3, columnspacing=1.2)
    save(fig, 'interference')

    widths = np.linspace(0, .8, 81)
    g = .16
    e1 = s-lo.kinetic*(CF*lo.alpha)**2/4-1j*lo.width
    initials = [s-1.65-1.05j, s-1.05-.35j]
    traces = [follow(lo, initial, [(da, g, w) for w in widths]) for initial in initials]
    assert min(abs(traces[0]-traces[1])) > .05, (e1, traces)
    zeros = da + lo.coupling(g)*(lo.green(da).real-HARD_SOURCE) - .5j*widths
    fig, (left, right) = plt.subplots(1,2,figsize=(8.7,3.6), layout='constrained')
    for ax in (left, right):
        paper_axes(ax)
    for curve, name, color, style in zip([*traces, zeros],
            ['Pole branch 1', 'Pole branch 2', 'Amplitude zero'],
            [BLUE,TEAL,RUST], ['-','--','-.']):
        real = curve.real-s+2*M_POLE
        left.plot(real, curve.imag, c=color, ls=style, label=name)
        left.plot(real[0], curve.imag[0], 'o', mfc='white', mec=color, ms=4.5)
        left.plot(real[-1], curve.imag[-1], 'o', mfc=color, mec=color, ms=3.4)
    for width,color,style in zip((0,.1,.4,.8),[INK,BLUE,TEAL,RUST],[':', '-','--','-.']):
        right.plot(x+2*M_POLE, abs(lo.transmission(e, da, g, width))**2,
                   c=color, ls=style, label=f'{width:.1f} GeV')
    right.axhline(1, c=MUTED, lw=.7, ls=':')
    right.set_xlim(342.5, 345.5)
    left.margins(x=.08, y=.10)
    panel_label(left,'a')
    panel_label(right,'b')
    left.set(xlabel=r'$\mathrm{Re}\,M$ [GeV]', ylabel=r'$\mathrm{Im}\,M$ [GeV]')
    right.set(xlabel=r'$M$ [GeV]', ylabel=r'$|T|^2$')
    left.legend(loc='lower right')
    right.legend(loc='upper right', ncols=2, columnspacing=1.0, fontsize=8.5)
    save(fig, 'zeros_and_poles')
    minima = {}
    for width in (0, .1, .4, .8):
        dip = minimize_scalar(lambda w: abs(lo.transmission(w+s, da, g, width))**2,
                              bounds=(-2.2,.5), method='bounded')
        minima[str(width)] = [float(dip.x+2*M_POLE), float(dip.fun)]
    return minima


def recoil_plot():
    kernel = Kernel()
    p = np.linspace(0, 100, 2001)
    e = 2*kernel.shift-2
    fig, ax = plt.subplots(figsize=(5.9, 3.3), layout='constrained')
    paper_axes(ax)
    rows = {}
    for free, label, color, style in ((False,'Coulomb',BLUE,'-'), (True,'Free',RUST,'--')):
        density = p**2 * abs(momentum_green(e, p, kernel, free=free))**2
        p50 = p <= 50
        normalized = density[p50]/simpson(density[p50], x=p[p50])
        ax.plot(p[p50], normalized, c=color, ls=style, label=label)
        if not free:
            ax.fill_between(p[p50], normalized, color=BLUE, alpha=.075)
        rows[label] = [float(simpson(p[p <= cut]*density[p <= cut], x=p[p <= cut])
                            / simpson(density[p <= cut], x=p[p <= cut])) for cut in (30, 50, 70, 100)]
    ax.set(xlabel=r'$p^*$ [GeV]', ylabel=r'Normalized density [GeV$^{-1}$]',ylim=(0,None))
    ax.legend(loc='upper right')
    save(fig, 'recoil')
    return rows


if __name__ == '__main__':
    prepare_output_dirs()
    central_rows = ep_table()
    result = {
        'static_insertion_error_checks': verify_insertion(),
        'topology': pole_plots(Kernel(), solve_ep(Kernel())),
        'dip_mass_and_ratio': line_plots(),
        'recoil_means_cut_30_50_70_100': recoil_plot(),
        'DE_benchmark': [[float(a.real), float(a.imag)] for a in fixed_order_benchmark([350,365,380])],
    }
    (DATA / 'theory_checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
