"""Layered rate-only geometry using the signed Asimov counting model."""
import json

import numpy as np
from scipy.optimize import brentq

from kernel import HARD_SOURCE, M_POLE
from threshold_quadrature import narrow_in_window, signed_spectrum_integral
from plot_style import BLUE, PURPLE, INK, MUTED, DATA, prepare_output_dirs, save
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
from shape_analysis import BASE, BASELINE, ENERGY, LO, NORM, THETA, WEIGHT, signal


LUMINOSITY = 3000
FACTOR = LUMINOSITY / 138
REFERENCE = BASE.sum() + signal(THETA).sum()
WEIGHTED_SINGLET = NORM * WEIGHT * BASELINE
SHIFT = 2 * LO.shift
GREEN = LO.green(ENERGY+SHIFT)


def yield_change(mass_offset,couplings,widths):
    couplings = np.asarray(couplings)
    widths = np.atleast_1d(widths)
    q = LO.coupling(couplings)[...,None,None]
    half_width = widths[...,None]/2
    at_mass = LO.green(mass_offset+SHIFT)
    dispersive = ENERGY - mass_offset - q * at_mass.real
    numerator = (dispersive+q*HARD_SOURCE)**2 + half_width**2
    denominator = (dispersive+q*GREEN.real)**2 + (half_width+q*GREEN.imag)**2
    ratio = np.divide(numerator,denominator,out=np.ones_like(denominator),where=denominator!=0)
    result = ((ratio-1) * WEIGHTED_SINGLET).sum(axis=-1)
    half = half_width[...,0] + q[...,0,0][...,None]*at_mass.imag
    mask = (q[...,0,0][...,None] > 0) & narrow_in_window(mass_offset,half,ENERGY[0],ENERGY[-1])
    for row in np.argwhere(mask):
        index = tuple(row)
        result[index] = signed_spectrum_integral(
            LO,HARD_SOURCE,mass_offset,couplings[index[:-1]],widths[index[-1]],ENERGY[0],ENERGY[-1],
            lambda e: NORM*np.exp(-.025*(e+8)),breakpoints=(-2.28,)
        )
    return result


def count_deviance(rates):
    rel=(rates-REFERENCE)/REFERENCE
    return 2*FACTOR*REFERENCE*(rel-np.log1p(rel))


def sample():
    masses=np.linspace(337,352,73)
    couplings=np.linspace(.04,.72,69)
    widths=np.linspace(0,3,73)
    matched=np.full((len(couplings),len(masses)),np.nan)
    for j,mass in enumerate(masses):
        offset=mass-2*M_POLE
        width_residual=BASE.sum()+yield_change(offset,couplings,widths)-REFERENCE
        for i,coupling in enumerate(couplings):
            sign_change=np.flatnonzero(width_residual[i,1:] * width_residual[i,:-1]<0)
            if len(sign_change)==1:
                k=sign_change[0]
                root=brentq(lambda w:BASE.sum()+yield_change(offset,coupling,w).item()-REFERENCE,
                            widths[k],widths[k+1],xtol=1e-9)
                matched[i,j]=root
    for mass,coupling,width in [(341.,.2,0),(344.,.41,2),(347.,.5,.6)]:
        np.testing.assert_allclose(yield_change(mass-2*M_POLE,coupling,width).item(),
                                   signal((mass-2*M_POLE,coupling,width)).sum(),atol=1e-7,rtol=0)
    surface_mass=np.linspace(masses[0],masses[-1],121)
    surface_g=np.linspace(couplings[0],couplings[-1],130)
    slices=np.stack([(BASE.sum()+yield_change(mass-2*M_POLE,surface_g,[0,2])).T
                      for mass in surface_mass],axis=-1)
    q=count_deviance(slices)
    return masses,couplings,surface_mass,surface_g,np.exp(-q/2),matched,q


def outline(axis,x,y,z):
    axis.plot([x[0],x[-1],x[-1],x[0],x[0]],
              [y[0],y[0],y[-1],y[-1],y[0]],
              [z]*5,color=MUTED,lw=.75,zorder=0)


def plot(masses,couplings,surface_mass,surface_g,likelihood,matched):
    xx,yy=np.meshgrid(masses,couplings)
    fine_x,fine_y=np.meshgrid(surface_mass,surface_g)
    lower,middle,upper=-3.25,-1.62,0
    xs,ys=(masses[0],masses[-1]),(couplings[0],couplings[-1])
    fig=plt.figure(figsize=(7.05,6.4),facecolor='white')
    axis=fig.add_axes([.065,.095,.87,.84],projection='3d',computed_zorder=False)
    axis.set_box_aspect((1.4,1,1.47),zoom=1.02)
    axis.view_init(elev=21,azim=-57)
    axis.set_proj_type('ortho')
    axis.set(xlim=xs,ylim=ys,zlim=(lower,1.07))
    axis.set_axis_off()

    surface_colors=[
        LinearSegmentedColormap.from_list('violet_plane',['#eeebf5','#aaa2c9','#51407b']),
        LinearSegmentedColormap.from_list('blue_plane',['#e5f1f6','#70afcb','#125e8c']),
    ]
    for z in (lower,middle,upper):
        outline(axis,xs,ys,z)
    for m,g in [(340.75,.21),(344.5,.36),(348.75,.53)]:
        axis.plot([m,m],[g,g],[lower,middle],ls=':',lw=.75,c=MUTED,alpha=.60,zorder=0)
    for vals,cmap,priority in zip(likelihood,surface_colors,(4,3)):
        axis.plot_surface(fine_x,fine_y,vals,cmap=cmap,norm=Normalize(0,1),
                          rstride=1,cstride=1,linewidth=0,antialiased=False,
                          alpha=.84,shade=False,zorder=priority)
        axis.plot_wireframe(fine_x,fine_y,vals,rstride=8,cstride=8,
                            color='#243b59',lw=.28,alpha=.35,zorder=priority+.15)
    for vals,color in zip(likelihood,[PURPLE,BLUE]):
        axis.contour(fine_x,fine_y,vals,levels=[.20,.45,.65,.82,.94],zdir='z',offset=middle,
                     colors=color,linewidths=[.66,.78,.85,.95,1.12],zorder=2)

    levels=[.25,.5,1,1.5,2,2.5]
    contours=axis.contour(xx,yy,np.ma.masked_invalid(matched),levels=levels,zdir='z',offset=lower,
                           colors=INK,linewidths=[.78,.78,.95,.78,.95,.78],zorder=2)
    for level,curves in zip(contours.levels,contours.allsegs):
        candidates=[curve for curve in curves if len(curve)>9]
        if candidates:
            longest=max(candidates,key=len)
            index=int(len(longest)*(.25 if level in (.25,1,2) else .70))
            mx,gg=longest[index]
            axis.text(mx,gg,lower+.008,f'{level:g}',fontsize=7.6,ha='center',va='center',
                      bbox=dict(facecolor='white',edgecolor='none',pad=.7),zorder=6)
    for m in (338,342,346,350):
        axis.text(m,ys[0],lower-.10,f'{m}',fontsize=8,ha='center',va='top',color=MUTED)
    for g in (.1,.3,.5,.7):
        axis.text(xs[0]-.42,g,lower-.075,f'{g:.1f}',fontsize=8,ha='right',va='center',color=MUTED)
    fig.text(.39,.081,r'$m_A$ [GeV]',ha='center',fontsize=10.5)
    axis.text(xs[0]-1.19,.40,lower-.045,r'$g_t$',ha='center',fontsize=10.5)
    fig.legend(handles=[
        Patch(facecolor='#a195c6',edgecolor='#7163a1',label=r'$\Gamma_\mathrm{other}=0$ GeV'),
        Patch(facecolor='#6dabc9',edgecolor='#2477a4',label=r'$\Gamma_\mathrm{other}=2$ GeV'),
    ],loc='upper center',bbox_to_anchor=(.49,.96),ncols=2,fontsize=10,columnspacing=2.0)
    save(fig,'layered_likelihood')


if __name__=='__main__':
    prepare_output_dirs()
    m,g,surface_m,surface_g,likelihood,matched,q=sample()
    plot(m,g,surface_m,surface_g,likelihood,matched)
    np.savez_compressed(DATA/'layered_likelihood.npz',m_A=m,g_t=g,
                        surface_m_A=surface_m,surface_g_t=surface_g,relative_likelihood=likelihood,
                        matched_width=matched,lumi_fb=LUMINOSITY)
    summary={'lumi_fb':LUMINOSITY,'reference_yield_at_138_fb':float(REFERENCE),
             'relative_likelihood_range': [float(likelihood.min()),float(likelihood.max())],
             'matched_width_points':int(np.isfinite(matched).sum()),
             'grid_points':int(matched.size),
             'median_q_by_slice':np.median(q,axis=(1,2)).tolist()}
    (DATA/'layered_likelihood.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
