"""Numerical cross-checks of threshold matching and identifiability."""
import json
from dataclasses import replace

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from kernel import CF, HARD_SOURCE, Kernel, M_POLE, solve_ep
from plot_style import DATA, prepare_output_dirs
from shape_analysis import ENERGY, LO, NORM, THETA, jacobian, mean, nuisance, profiled, signal
from rate_geometry import yield_change
from theory import control_jacobian


def single_pole():
    kernel = Kernel()
    binding = kernel.kinetic*(CF*kernel.alpha)**2/4
    residue = (kernel.kinetic*CF*kernel.alpha/2)**3/np.pi
    gamma = .05
    q = (kernel.width-gamma)**2/(4*residue)
    g = np.sqrt(q/kernel.coupling(1.))
    full = solve_ep(kernel)
    return {'mass_1S_GeV': 2*M_POLE-binding, 'imag_1S_GeV': -(kernel.width+gamma)/2,
            'g_1S': g, 'g_full': full['g'], 'control_jacobian_GeV': control_jacobian(kernel,full)}


def subtraction_invariance():
    kernel = Kernel()
    shifted = replace(kernel,subtraction_scale=60.)
    energies = np.linspace(-6,8,161)+2*kernel.shift
    delta = shifted.green(energies)-kernel.green(energies)
    constant = kernel.kinetic**2*CF*kernel.alpha/(4*np.pi)*np.log(2)
    np.testing.assert_allclose(delta,constant,atol=6e-12)
    d = 2*kernel.shift-1.2
    np.testing.assert_allclose(kernel.transmission(energies,d,.3,.1),
                               shifted.transmission(energies,d,.3,.1,HARD_SOURCE+constant),
                               atol=3e-14)
    return float(constant)


def check_narrow():
    shift = 2*LO.shift
    lower, upper = ENERGY[[0,-1]]
    rows=[]
    for d,g,w in [(-6.325,.03,0),(-6.33,.03,0),(-3.1,.04,0),(-2.282,.05,0)]:
        mix = LO.coupling(g)
        anchor = LO.green(d+shift)
        half = w/2+mix*anchor.imag
        points = [d+k*half for k in (-16,-4,-1,0,1,4,16)]
        def weight(e):
            green = LO.green(e+shift)
            delta = mix*(HARD_SOURCE-green)/(e-d+.5j*w+mix*(green-anchor.real))
            return float(NORM*np.exp(-.025*(e+8))*(2*delta.real+abs(delta)**2)*green.imag)
        expected = quad(weight,lower,upper,points=[x for x in points if lower<x<upper],
                        epsabs=1e-9,limit=180)[0]
        from_63 = signal((d,g,w)).sum()
        from_rate = yield_change(d,g,w).item()
        np.testing.assert_allclose([from_63,from_rate],expected,atol=5e-7,rtol=0)
        rows.append([d,g,w,expected,from_63,from_rate])
    return rows


def fisher(counts, jac, cols):
    return jac.T @ np.linalg.solve(np.diag(counts)+cols@cols.T,jac)


def shape_controls():
    projection = np.kron(np.eye(7),np.ones((1,9)))
    counts = mean(THETA)
    j = jacobian(.002)
    cols = np.column_stack(nuisance(THETA))
    stats = {'63': np.linalg.eigvalsh(fisher(counts,j,cols))[::-1].tolist(),
             '7': np.linalg.eigvalsh(fisher(projection@counts,projection@j,projection@cols))[::-1].tolist()}
    target = signal(THETA).sum()
    partner_g = brentq(lambda g: signal((1.5,g,.5)).sum()-target,.25,.5)
    partner = (1.5,partner_g,.5)
    partner_counts = mean(partner)
    partner_cols = np.column_stack(nuisance(partner))
    signed_cols = partner_cols.copy()
    signed_cols[:,2:] -= np.column_stack(nuisance((1.5,0,.5)))[:,2:]
    output = {}
    for name, obs, pred, variations in (
            ('63', counts, partner_counts, partner_cols),
            ('7', projection@counts,projection@partner_counts,projection@partner_cols),
            ('63_signed_variations', counts,partner_counts,signed_cols)):
        output[name] = [float(np.sqrt(profiled(f*obs,f*pred,f*variations))) for f in (1,3000/138)]
    ep = solve_ep(LO)
    ep_rows = []
    for shift in (-.002,0,.002):
        theta = (ep['m_a']-2*M_POLE,ep['g']+shift,.1)
        vals = np.linalg.eigvalsh(fisher(mean(theta),jacobian(.002,theta),
                                        np.column_stack(nuisance(theta))))
        ep_rows.append([theta[1],*vals[::-1].tolist()])
    return {'fisher_eigenvalues':stats,'fixed_fraction_Z':output,
            'fisher_near_ep':ep_rows,'m_a_at_ep_GeV':ep['m_a']}


if __name__ == '__main__':
    prepare_output_dirs()
    info={'single_pole':single_pole(),'additive_subtraction_GeV2':subtraction_invariance(),
          'narrow_reference_and_tests':check_narrow(),'shapes':shape_controls()}
    (DATA/'review_checks.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))
