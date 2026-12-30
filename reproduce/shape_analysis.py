"""Public-table replay and an independent signed 63-bin Asimov model."""
import argparse
import csv
import json
from dataclasses import replace

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr, xlogy

from kernel import HARD_SOURCE, Kernel, M_POLE
from threshold_quadrature import narrow_in_window, signed_spectrum_integral
from plot_style import BLUE, RUST, TEAL, INK, MUTED, GRID, PALE, DATA, INPUT_DATA, ROOT, prepare_output_dirs, paper_axes, panel_label, save
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import chi2


def table(number):
    blocks = []
    with (INPUT_DATA / f't{number}.csv').open(encoding='utf-8-sig', newline='') as file:
        for row in csv.reader(file):
            if not row or row[0].startswith('#'):
                continue
            try:
                values = [float(value) for value in row]
            except ValueError:
                blocks.append([])
            else:
                blocks[-1].append(values)
    return [np.array(block) for block in blocks]


def public_plots():
    obs, exp = table(8)
    rate = PchipInterpolator(*obs.T, extrapolate=False)
    x_min = obs[np.argmin(obs[:,1]), 0]
    intervals = [[brentq(lambda x: rate(x)-q, obs[0,0], x_min),
                  brentq(lambda x: rate(x)-q, x_min, obs[-1,0])] for q in [1, 3.84145882]]
    fig, ax = plt.subplots(figsize=(6.0,3.4), layout='constrained')
    paper_axes(ax)
    for values, label, style, color in ((obs,'Observed','-',BLUE),(exp,'Expected','--',RUST)):
        ax.plot(*values.T, ls=style, label=label, c=color)
    for q in (1,3.84145882):
        ax.axhline(q, c=MUTED, ls=':', lw=.85)
    ax.scatter(x_min,rate(x_min),s=23,c=BLUE,zorder=5,clip_on=False)
    ax.set(xlabel=r'Simplified $\eta_t$ template cross section [pb]',
           ylabel=r'$-2\Delta\ln L$', xlim=(0,10), ylim=(0,12))
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncols=2)
    save(fig,'cms_rate')

    pre, post = table(6), table(7)
    np.testing.assert_array_equal(pre[5],post[5])
    np.testing.assert_array_equal(post[5][:,9],np.round(post[5][:,9]))
    model, data, bins = post[4], post[5], np.arange(1,64)
    b0,n0 = model[:,9], data[:,9]
    fig,(top,bottom)=plt.subplots(2,1,sharex=True,figsize=(8.7,4.45),
                           gridspec_kw={'height_ratios':[2.45,1]},layout='constrained')
    for ax,scale in ((top,np.ones(63)),(bottom,b0)):
        paper_axes(ax,grid=False)
        for start in (0,2,4,6):
            ax.axvspan(9*start+.5,9*(start+1)+.5,color=PALE,alpha=.73,lw=0)
        for edge in np.arange(9.5,63,9):
            ax.axvline(edge,c=GRID,lw=.65,zorder=1)
        ax.step(bins,b0/scale,where='mid',c=BLUE,lw=1.35,label='Published post-fit model')
        ax.fill_between(bins,(b0+model[:,11])/scale,(b0+model[:,10])/scale,step='mid',
                        color=BLUE,alpha=.20,lw=0,label='Marginal model uncertainty',zorder=2)
        ax.errorbar(bins,n0/scale,yerr=np.vstack((-data[:,11],data[:,10]))/scale,
                    fmt='o',c=INK,ms=2.45,elinewidth=.66,label='Published counts',zorder=3)
    top.set(ylabel='Events per bin',yscale='log')
    bottom.set(xlabel=r'Unrolled reconstructed $(\beta_t^*,c_\mathrm{hel},c_\mathrm{han})$ bin',
               ylabel='Data/model', xlim=(.5,63.5), xticks=[1,9,18,27,36,45,54,63])
    ratio_errors=np.concatenate(((n0+data[:,11])/b0,(n0+data[:,10])/b0))
    bottom.set_ylim(min(.86, min(ratio_errors)-.018),max(1.14,max(ratio_errors)+.018))
    handles, labels = top.get_legend_handles_labels()
    order = [2,0,1]
    top.legend([handles[i] for i in order],[labels[i] for i in order], loc='lower center',
               bbox_to_anchor=(.5,1.02),ncols=3,columnspacing=1.6)
    save(fig,'cms_postfit')
    return {'minimum_pb': float(x_min), 'intervals_pb': intervals}


THETA = np.array([-1.2, .30, .10])  # first coordinate is m_A-2*m_pole
SCALES = np.array([1, .1, .1])
EDGES = np.array([0,.4,.6,.75,.9,.95,.98,1])
ENERGY = np.linspace(-8, 12, 801)
WEIGHT = np.exp(-.025*(ENERGY+8)) * (ENERGY[1]-ENERGY[0])
WEIGHT[[0,-1]] *= .5
LO = Kernel(hard_current=False)
T6 = table(6)
BASE = T6[4][:,9]
ETA_TEMPLATE = T6[3][:,9]
SPIN = table(9)[1][:,9].reshape(7,9)
SPIN = SPIN / SPIN.sum(axis=1, keepdims=True)


def response(e=ENERGY, resolution=.068, purity=.72):
    v = np.sqrt(np.maximum(e+2.4,.12) / M_POLE)
    beta = 2 * v / (1+v**2)
    probability = np.diff(ndtr((EDGES[:,None]-beta)/resolution), axis=0)
    probability /= probability.sum(axis=0)
    angles = purity * SPIN + (1-purity)/9
    result = (probability[:, None, :] * angles[:,:,None]).reshape(63, -1)
    np.testing.assert_allclose(result.sum(axis=0), 1, atol=1e-12)
    return result


RESPONSE = response()
BASELINE = LO.green(ENERGY+2*LO.shift).imag
NORM = .5 * ETA_TEMPLATE.sum()/(WEIGHT @ BASELINE)


def spectrum(theta, kernel=LO, mass_shift=0):
    da, coupling, extra = theta
    s = 2*kernel.shift
    e, d = ENERGY+s-2*mass_shift, da+s-2*mass_shift
    green = kernel.green(e)
    q = kernel.coupling(coupling)
    if q == 0:
        return green.imag
    a = e-d + .5j*extra - q*kernel.green(d).real
    transmission = (a+q*HARD_SOURCE)/(a+q*green)
    return abs(transmission)**2 * green.imag


def signal(theta):
    detuning, coupling, width = theta
    half_width = width/2 + LO.coupling(coupling)*LO.green(detuning+2*LO.shift).imag
    if coupling and narrow_in_window(detuning,half_width,ENERGY[0],ENERGY[-1]):
        weight = lambda e: NORM*np.exp(-.025*(e+8))*response(e)
        return signed_spectrum_integral(LO,HARD_SOURCE,detuning,coupling,width,
                                        ENERGY[0],ENERGY[-1],weight,breakpoints=(-2.28,))
    return NORM * RESPONSE @ (WEIGHT * (spectrum(theta)-BASELINE))


def mean(theta):
    return BASE + signal(theta)


def nuisance(theta):
    signal_density = spectrum(theta)
    def fold(delta):
        return NORM * RESPONSE @ (WEIGHT * delta)
    exp = np.column_stack([
        .01 * BASE,
        .01 * BASE * (np.repeat(np.arange(7),9)-2)/4,
        NORM * (response(resolution=.075)-RESPONSE) @ (WEIGHT*signal_density),
        NORM * (response(purity=.77)-RESPONSE) @ (WEIGHT*signal_density),
    ])
    theory = np.column_stack([
        (fold(spectrum(theta, mass_shift=.25)-spectrum(theta, mass_shift=-.25)))/2,
        (fold(spectrum(theta, replace(LO,width=1.57))-spectrum(theta, replace(LO,width=1.27))))/2,
        fold(.05 * (ENERGY/12) * signal_density),
        (fold(spectrum(theta, replace(LO,scale=40))-spectrum(theta, replace(LO,scale=22.5))))/2,
    ])
    return exp, theory


def poisson(asimov, mu):
    return max(0, float(2*np.sum(mu-asimov+xlogy(asimov,asimov/mu))))


def profiled(asimov, nominal, columns):
    if columns.shape[1] == 0:
        return poisson(asimov, nominal)
    u = np.zeros(columns.shape[1])
    prior = np.eye(u.size)
    mu = nominal.copy()
    for _ in range(15):
        gradient = columns.T @ (1-asimov/mu)+u
        if np.max(abs(gradient)) < 2e-7:
            break
        hessian = (columns.T * (asimov/mu**2)) @ columns + prior
        shift = np.linalg.solve(hessian, gradient)
        projection = columns @ shift
        decreasing_bins = projection > 0
        if np.any(decreasing_bins):
            shift *= min(1, .9*np.min(mu[decreasing_bins]/projection[decreasing_bins]))
        old = poisson(asimov,mu)+u@u
        while np.max(abs(shift)) > 1e-9:
            candidate = u-shift
            new_mu = nominal+columns@candidate
            if poisson(asimov,new_mu)+candidate@candidate <= old + 1e-10:
                u, mu = candidate, new_mu
                break
            shift *= .5
        else:
            break
    return poisson(asimov, mu) + float(u@u)


def jacobian(step, theta=THETA):
    basis = np.eye(3) * SCALES * step
    return np.column_stack([(signal(theta+dx)-signal(theta-dx))/(2*step) for dx in basis])


def model_plots():
    exp, theory = nuisance(THETA)
    columns = np.column_stack([exp, theory])
    central = mean(THETA)
    jac = jacobian(.002)
    covariance = np.diag(central)+columns@columns.T
    fisher = jac.T @ np.linalg.solve(covariance, jac)
    vals, vectors = np.linalg.eigh(fisher)
    vals, vectors = vals[::-1], vectors[:,::-1]
    for col in vectors.T:
        col *= np.sign(col[np.argmax(abs(col))])
    step_variation = max(np.max(abs(np.linalg.eigvalsh(
        j.T @ np.linalg.solve(covariance,j))/vals[::-1]-1)) for j in [jacobian(.001),jacobian(.004)])
    rate = np.outer(jac.sum(axis=0),jac.sum(axis=0))/covariance.sum()
    assert np.linalg.matrix_rank(rate) == 1 and np.all(vals > 0)

    # Find two distinct equal-yield parameter points inside the threshold window.
    target = signal(THETA).sum()
    partner = None
    for d in [1.5,.5,0.,-2.5,-3.5,-4.5]:
        for width in [.5,.8,.3,.1]:
            def difference(g):
                return signal((d,g,width)).sum()-target
            scan = np.linspace(.02,.75,65)
            for a,b in zip(scan[:-1],scan[1:]):
                if difference(a)*difference(b) < 0:
                    partner = (d,brentq(difference,a,b),width)
                    break
            if partner is not None:
                break
        if partner is not None:
            break
    if partner is None:
        raise RuntimeError('No equal-yield benchmark')
    alternate = mean(partner)
    exp_alt,theory_alt = nuisance(partner)
    luminosities = (138,3000)
    scenarios = {}
    for name in ['Statistics only','Fixed fractions','Improved experimental','Theory dominated']:
        z = []
        for luminosity in luminosities:
            factor = luminosity/138
            experimental = exp_alt * (0.5 if name=='Improved experimental' and factor>1 else 1)
            variations = {
                'Statistics only': np.zeros((63,0)),
                'Fixed fractions': np.column_stack([experimental,theory_alt]),
                'Improved experimental': np.column_stack([experimental,theory_alt]),
                'Theory dominated': 2*theory_alt,
            }[name]
            z.append(np.sqrt(profiled(factor*central,factor*alternate,factor*variations)))
        scenarios[name] = z
    np.testing.assert_allclose(scenarios['Statistics only'][1],
                               scenarios['Statistics only'][0]*np.sqrt(3000/138), rtol=1e-8)

    plot_degeneracy(partner)

    d_grid = np.linspace(-6,5,46)
    g_grid = np.linspace(.03,.64,46)
    shape_q = np.empty((2,len(g_grid),len(d_grid)))
    rate_q = np.empty_like(shape_q[0])
    for i,g in enumerate(g_grid):
        for j,d in enumerate(d_grid):
            objective = lambda w: profiled(central, mean((d,g,w)), columns)
            shape_q[0,i,j] = objective(THETA[2])
            fit = minimize_scalar(objective, bounds=(0,2), method='bounded', options={'xatol':.004})
            shape_q[1,i,j] = min(fit.fun,objective(0),objective(2))
            rate_q[i,j] = (signal((d,g,THETA[2])).sum()-target)**2/covariance.sum()
    fixed_fisher = fisher[:2,:2]
    profiled_fisher = fixed_fisher-np.outer(fisher[:2,2],fisher[:2,2])/fisher[2,2]
    plot_profiles(d_grid,g_grid,shape_q,rate_q,fixed_fisher,profiled_fisher)
    np.savez_compressed(DATA/'toy_contours.npz',m_A=d_grid+2*M_POLE,g_t=g_grid,
                        fixed=shape_q[0],width_profiled=shape_q[1],rate_fixed=rate_q)
    return {'reference': THETA.tolist(),'partner': [float(a) for a in partner],
            'equal_yield_residual': float(abs(central.sum()-alternate.sum())),
            'normalization_events': float(.5*ETA_TEMPLATE.sum()),
            'eigenvalues': vals.tolist(), 'eigenvectors_columns': vectors.tolist(),
            'fisher_fixed_width': fixed_fisher.tolist(),
            'fisher_width_profiled': profiled_fisher.tolist(),
            'eigen_step_fractional_variation': float(step_variation),
            'min_mean': float(min(central.min(),alternate.min())), 'Z_138_3000': scenarios,
            'min_and_max_signed_bin_counts': [float(signal(THETA).min()),float(signal(THETA).max())]}


def plot_profiles(d_grid,g_grid,shape_q,rate_q,fixed_fisher,profiled_fisher):
    fig, axes = plt.subplots(1,2,figsize=(8.7,3.8),sharey=True,layout='constrained')
    mass = d_grid+2*M_POLE
    dm,dg = np.meshgrid(d_grid-THETA[0],(g_grid-THETA[1])/SCALES[1])
    coords = np.stack((dm,dg),axis=-1)
    for ax, exact, quadratic, letter in zip(axes,shape_q,[fixed_fisher,profiled_fisher],'ab'):
        paper_axes(ax,grid=False)
        ax.contourf(mass,g_grid,exact,levels=[0,1,4,9],colors=[PALE,'#f1f5f7','#f8fafb'])
        ax.contour(mass,g_grid,exact,levels=[1,4],colors=[BLUE,BLUE],linewidths=[1.65,1.0])
        if rate_q.min() < 1 < rate_q.max():
            ax.contour(mass,g_grid,rate_q,levels=[1],colors=RUST,linestyles='--',linewidths=1.2)
        fisher_q = np.einsum('...i,ij,...j->...',coords,quadratic,coords)
        ax.contour(mass,g_grid,fisher_q,levels=[1],colors=TEAL,linestyles=':',linewidths=1.4)
        ax.plot(THETA[0]+2*M_POLE,THETA[1],marker='*',ls='none',c=INK,mec='white',mew=.55,ms=10)
        panel_label(ax,letter)
        ax.set(xlabel=r'$m_A$ [GeV]', xlim=(mass[0],mass[-1]))
    axes[0].set_ylabel(r'Coupling $g_t$')
    handles=[
        Line2D([],[],c=BLUE,lw=1.6,label=r'Poisson $q=1,4$'),
        Line2D([],[],c=TEAL,ls=':',label=r'Local Fisher, $q=1$'),
    ]
    if rate_q.min() < 1 < rate_q.max():
        handles.append(Line2D([],[],c=RUST,ls='--',label=r'Rate only, $q=1$'))
    axes[0].legend(handles=handles,loc='upper right',facecolor='white',frameon=True,edgecolor='none')
    save(fig,'shape_profile')


def plot_degeneracy(partner):
    """Original two-panel layout evaluated with the revised signed likelihood."""
    fig,(left,right) = plt.subplots(1,2,figsize=(9.15,4.10),layout='constrained')
    fig.get_layout_engine().set(w_pad=.06,h_pad=.055,wspace=.13)
    for ax in (left,right):
        paper_axes(ax, mirror=True)

    edges=np.arange(.5,28.5)
    left.axvspan(9.5,18.5,color=PALE,lw=0,zorder=0)
    for edge in (9.5,18.5):
        left.axvline(edge,c=MUTED,lw=.75,ls=':',alpha=.65)
    left.axhline(0,c=MUTED,lw=.75)
    for theta,label,color,style in (
            (THETA,'Reference',BLUE,'-'),(partner,'Equal-yield partner',RUST,'--')):
        left.stairs(100*signal(theta)[:27]/BASE[:27],edges,baseline=None,
                    color=color,ls=style,lw=2.05,label=label)
    ylo,yhi=left.get_ylim()
    left.set_ylim(ylo-.10*(yhi-ylo),yhi+.15*(yhi-ylo))
    for center,limits in zip((5,14,23),('[0,0.4)','[0.4,0.6)','[0.6,0.75)')):
        left.text(center,.95,'$'+limits+'$',transform=left.get_xaxis_transform(),
                  ha='center',va='top',fontsize=9,color=MUTED,
                  bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=1.2))
    panel_label(left,'a')
    left.set(xlabel=r'Threshold $(\beta_t^*,c_\mathrm{hel},c_\mathrm{han})$ bin',
             ylabel=r'Signed change $\Delta n_i/b_i$ [%]', xlim=(.5,27.5),
             xticks=[1,9,18,27])
    left.legend(loc='lower right',facecolor='white',frameon=True,edgecolor='none')

    masses=np.linspace(337,351,240)
    couplings=np.linspace(.04,.64,200)
    mass,g=np.meshgrid(masses,couplings)
    center_mass=THETA[0]+2*M_POLE
    coords=np.stack((mass-center_mass,(g-THETA[1])/SCALES[1]),axis=-1)
    jac=jacobian(.002)[:,:2]
    counts=mean(THETA)
    columns=np.column_stack(nuisance(THETA))
    c_run2=np.diag(counts)+columns@columns.T
    rate_gradient=jac.sum(axis=0)
    rate_q=(coords @ rate_gradient)**2/c_run2.sum()
    right.contourf(masses,couplings,rate_q,levels=[0,1],colors=[PALE],zorder=0)
    if rate_q.min() < 1 < rate_q.max():
        right.contour(masses,couplings,rate_q,levels=[1],colors=MUTED,linewidths=1,linestyles=':')
    for luminosity,levels,color,styles in (
            (138,[chi2.ppf(.683,2)],BLUE,['--']),
            (3000,[chi2.ppf(.683,2),chi2.ppf(.95,2)],RUST,['-',':'])):
        factor=luminosity/138
        nuisance_cov=(factor*columns) @ (factor*columns).T
        covariance=np.diag(factor*counts)+nuisance_cov
        j_scaled=factor*jac
        info=j_scaled.T @ np.linalg.solve(covariance,j_scaled)
        assert np.all(np.linalg.eigvalsh(info)>0)
        q=np.einsum('...i,ij,...j->...',coords,info,coords)
        assert q.min()<min(levels) and max(levels)<q.max()
        right.contour(masses,couplings,q,levels=levels,colors=color,linestyles=styles,
                      linewidths=1.8,zorder=2)
    right.scatter(center_mass,THETA[1],marker='*',s=112,c=INK,edgecolors='white',
                  linewidths=.65,zorder=4)
    panel_label(right,'b')
    right.set(xlabel=r'$m_A$ [GeV]',
              ylabel=r'Coupling $g_t$',xlim=(masses[0],masses[-1]),ylim=(couplings[0],couplings[-1]),
              xticks=[338,341,344,347,350])
    right.legend(handles=[
        Patch(facecolor=PALE,edgecolor=MUTED,linewidth=.65,label=r'Rate only, $q\leq1$'),
        Line2D([],[],c=BLUE,ls='--',label=r'$138\ \mathrm{fb}^{-1}$, 68%'),
        Line2D([],[],c=RUST,ls='-',label=r'$3000\ \mathrm{fb}^{-1}$, 68%'),
        Line2D([],[],c=RUST,ls=':',label=r'$3000\ \mathrm{fb}^{-1}$, 95%'),
        Line2D([],[],c=INK,ls='none',marker='*',ms=8,label='Reference'),
    ],loc='lower center',bbox_to_anchor=(.50,1.105),ncols=3,fontsize=8.7,
              columnspacing=.85,handletextpad=.38)
    save(fig,'shape_degeneracy')
    return float(rate_q.max())


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures-only',action='store_true',help='Reuse the archived Asimov scan')
    args=parser.parse_args()
    prepare_output_dirs()
    public=public_plots()
    if args.figures_only:
        reference=ROOT/'reference'/'data'
        with np.load(reference/'toy_contours.npz') as scan:
            asimov=json.loads((reference/'statistics.json').read_text())['asimov']
            plot_profiles(scan['m_A']-2*M_POLE,scan['g_t'],
                          [scan['fixed'],scan['width_profiled']],scan['rate_fixed'],
                          np.asarray(asimov['fisher_fixed_width']),
                          np.asarray(asimov['fisher_width_profiled']))
            print('Largest rate-only q on the Fig. 12 display:',plot_degeneracy(asimov['partner']))
    else:
        result={'public':public,'asimov':model_plots()}
        (DATA/'statistics.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
