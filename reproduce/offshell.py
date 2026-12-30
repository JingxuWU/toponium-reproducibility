"""Importance-sampled double-resonance virtuality and recoil illustration."""
import json

import numpy as np

from kernel import Kernel, M_POLE, momentum_green
from plot_style import BLUE, RUST, TEAL, MUTED, DATA, prepare_output_dirs, save, paper_axes, panel_label
import matplotlib.pyplot as plt


def run():
    kernel = Kernel(hard_current=False)
    rng = np.random.default_rng(20261228)
    n = 240_000
    e = rng.uniform(-4,0,n)
    mass = M_POLE + .5*kernel.width*rng.standard_cauchy((2,n))
    total_m = e+2*M_POLE
    first, second = mass
    accepted = (mass.min(axis=0)>M_POLE-25)&(mass.max(axis=0)<M_POLE+25)&(first+second<total_m)
    total_m, e, first, second = [a[accepted] for a in (total_m,e,first,second)]
    p = np.sqrt((total_m**2-(first+second)**2)*(total_m**2-(first-second)**2))/(2*total_m)
    keep = p <= 50
    total_m,e,first,second,p = [a[keep] for a in (total_m,e,first,second,p)]
    kept = np.flatnonzero(accepted)[keep]
    energy = e+2*kernel.shift
    ratio = np.concatenate([
        abs(momentum_green(ev,pv,kernel) / momentum_green(ev,pv,kernel,free=True))**2
        for ev,pv in zip(np.array_split(energy,24),np.array_split(p,24))
    ])
    light, heavy = np.minimum(first,second),np.maximum(first,second)
    bw = p/total_m
    coulomb = bw*ratio
    mixed = coulomb*abs(kernel.transmission(energy,2*kernel.shift-1.2,.3,.1))**2
    signed = mixed-coulomb
    def average(value, weight):
        return float(np.average(value,weights=weight))
    averages = {case:[average(x,w) for x in (p,light,heavy)] for case,w in
                [('BW',bw),('Coulomb',coulomb),('Mixed',mixed)]}
    # Rejected draws count as zero in the variance of a fixed-size sample.
    stderr = np.sqrt((np.sum(signed**2)-np.sum(signed)**2/n)/(n*(n-1)))
    assert np.all(np.isfinite(mixed)) and len(kept)==len(signed) and len(kept)<n
    fig,(left,right)=plt.subplots(1,2,figsize=(8.7,3.55),layout='constrained')
    for ax in (left,right):
        paper_axes(ax)
    p_edges=np.linspace(0,50,36)
    for weight,label,color,style in (
            (bw,'Breit–Wigner',MUTED,':'),(coulomb,'Coulomb',BLUE,'-'),(mixed,'Mixed',RUST,'--')):
        density,_=np.histogram(p,bins=p_edges,weights=weight,density=True)
        left.stairs(density,p_edges,baseline=None,color=color,ls=style,lw=1.65,label=label)
    m_edges=np.linspace(150,187,43)
    for mass_value,weight,label,color,style in (
            (light,coulomb,'Lighter, Coulomb',BLUE,'-'),(heavy,coulomb,'Heavier, Coulomb',TEAL,':'),
            (light,mixed,'Lighter, mixed',RUST,'--')):
        density,_=np.histogram(mass_value,bins=m_edges,weights=weight,density=True)
        right.stairs(density,m_edges,baseline=None,color=color,ls=style,lw=1.65,label=label)
    panel_label(left,'a')
    panel_label(right,'b')
    left.set(xlabel=r'$p^*$ [GeV]',
             ylabel=r'Probability density [GeV$^{-1}$]',ylim=(0,None),xlim=(0,50))
    right.set(xlabel=r'Top virtual mass [GeV]',
              ylabel=r'Probability density [GeV$^{-1}$]',ylim=(0,None),xlim=(150,187))
    left.legend(loc='upper right',facecolor='white',frameon=True,edgecolor='none')
    right.legend(loc='upper left',facecolor='white',frameon=True,edgecolor='none')
    save(fig,'offshell')
    summary={'proposals':n,'accepted':len(kept),'mean_p_light_heavy':averages,
             'negative_fraction':float(np.mean(signed<0)),
             'signed_yield_per_proposal':float(np.sum(signed)/n),
             'mc_standard_error_signed_yield':float(stderr)}
    (DATA/'offshell.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    prepare_output_dirs()
    run()
