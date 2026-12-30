"""Linearized EP displacement, spectral checks, and statistical boundary checks."""
import json

import numpy as np

from kernel import (HARD_SOURCE, Kernel, derivative, insertion, momentum_green, solve_ep)
from plot_style import DATA, prepare_output_dirs
from shape_analysis import BASE, SCALES, THETA, jacobian, mean, nuisance, profiled


def perturbative_check():
    kernel = Kernel(nlo=True)
    # Keep the NLO PS mass definition while varying insertion strength.
    from dataclasses import replace
    lo = replace(kernel,insertion_weight=0)
    leading, inserted = solve_ep(lo), solve_ep(kernel)
    continued = leading
    path = []
    for weight in np.linspace(0,1,21):
        continued = solve_ep(replace(kernel,insertion_weight=float(weight)),seed=continued)
        path.append([float(weight),continued['M'].real,continued['M'].imag,continued['g']])
    np.testing.assert_allclose(continued['M'],inserted['M'],atol=2e-7,rtol=0)
    np.testing.assert_allclose(continued['g'],inserted['g'],atol=2e-7,rtol=0)
    e,d,g = leading['e_ps'],leading['detuning_ps'],leading['g']
    q = lo.coupling(g)
    dm = 2*lo.shift
    delta = lambda e: insertion(e-dm+1j*lo.width,lo.kinetic,lo.alpha,lo.scale)
    d1 = -1-q*derivative(lo.green,d).real
    g1 = (2*q/g)*(lo.green(e)-lo.green(d).real)
    source = q*(delta(e)-delta(d).real)
    dd,dg = np.linalg.solve(np.array([[d1,g1.real],[0,g1.imag]]),[-source.real,-source.imag])
    de = -(q*derivative(delta,e)+(2*q/g)*derivative(lo.green,e)*dg)/leading['slope2']
    return {"unperturbed": [leading['M'].real,leading['M'].imag,g],
            "linearized": [leading['M'].real+de.real,leading['M'].imag+de.imag,g+dg],
            "resolved_after_insertion": [inserted['M'].real,inserted['M'].imag,inserted['g']],
            "linear_delta_detuning_GeV": float(dd),"continued_path":path}


def response_check():
    kernel = Kernel(hard_current=False)
    x = np.linspace(-8,10,401)+2*kernel.shift
    d,g,w = 2*kernel.shift-1.2,.30,.1
    G = kernel.green(x)
    q = kernel.coupling(g)
    D = kernel.denominator(x,d,g,w)
    R = kernel.green(d).real
    a = D-q*G
    T = (a+q*HARD_SOURCE)/D
    dg = 2*q/g
    slope = 2*G.imag*np.real(np.conj(T)*dg*((HARD_SOURCE-R)*D-(a+q*HARD_SOURCE)*(G-R))/D**2)
    eval_density = lambda value: G.imag*abs(kernel.transmission(x,d,value,w))**2
    error = max(abs((eval_density(g+1e-5)-eval_density(g-1e-5))/2e-5-slope))/max(abs(slope))
    cuts = []
    nu = np.sqrt(q)
    for ct,ca in [(1,0),(1j,.7),(1.1-.2j,1+.5j), (1,nu*HARD_SOURCE)]:
        exact = (np.conj(ct)*(a*G*ct+nu*G*ca)+np.conj(ca)*(nu*G*ct-ca))/D
        exclusive = G.imag*abs((a*ct+nu*ca)/D)**2 + w/2*abs((nu*G*ct-ca)/D)**2
        cuts.append(float(max(abs(exact.imag-exclusive))/max(1,max(exclusive))))
    p = np.linspace(0,70,151)
    e = 2*kernel.shift-2
    momentum_error = max(abs(momentum_green(e,p,kernel,192)/momentum_green(e,p,kernel,96)-1))
    assert error < 1e-7 and max(cuts) < 2e-13 and momentum_error < 1e-7
    return {"coupling_derivative_error":float(error),"exclusive_identity_error":max(cuts),
            "momentum_quadrature_error":float(momentum_error)}


def boundary_examples():
    rng = np.random.default_rng(1228)
    widths = np.linspace(0,2,401)
    means = np.array([mean((THETA[0],THETA[1],w)) for w in widths])
    result = {}
    for index in (0,100):
        draws = rng.poisson(means[index],size=(1200,63))
        objective = 2*(means.sum(axis=1)[None,:]-draws @ np.log(means).T)
        q = objective[:,index]-objective.min(axis=1)
        result[str(widths[index])] = {"q95": float(np.quantile(q,.95)),
                                      "fraction_below_3p84": float(np.mean(q<=3.8414588)),
                                      "best_fit_at_boundary": float(np.mean(np.argmin(objective,axis=1)==0))}
    np.testing.assert_array_equal(mean((-4,0,0)),BASE)
    np.testing.assert_array_equal(mean((3,0,2)),BASE)
    return result


def compare_local_fisher():
    counts = mean(THETA)
    columns = np.column_stack(nuisance(THETA))
    jac = jacobian(.001)
    fisher = jac.T @ np.linalg.solve(np.diag(counts)+columns@columns.T,jac)
    shifts = np.array([[0,1,0],[1,0,0],[0,0,1]])*.02
    results = []
    for direction in shifts:
        exact = profiled(counts,mean(THETA+SCALES*direction),columns)
        quadratic = direction @ fisher @ direction
        results.append(float(exact/quadratic))
    assert max(abs(np.asarray(results)-1))<.04
    return results


if __name__=='__main__':
    prepare_output_dirs()
    result = {"perturbation":perturbative_check(),"response":response_check(),"boundaries":boundary_examples(),
              "local_poisson_to_fisher_ratios":compare_local_fisher()}
    (DATA/'additional_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
