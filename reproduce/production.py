"""Color-singlet Born and top-triangle diagrams used in the manuscript."""
import numpy as np

from plot_style import BLUE, INK, RUST, panel_label, save
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


def segment(ax,start,end,*,gluon=False,pseudoscalar=False,arrow=False):
    left,right=np.asarray(start),np.asarray(end)
    direction=right-left
    if gluon:
        t=np.linspace(0,1,240)
        normal=np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
        phase=10*np.pi*t
        path=left[:,None]+direction[:,None]*(t-.038*np.sin(phase))
        path+=.045*normal[:,None]*(1-np.cos(phase))
        ax.plot(*path,c=BLUE,lw=1.15)
        return
    color=RUST if pseudoscalar else INK
    ax.plot([left[0],right[0]],[left[1],right[1]],'--' if pseudoscalar else '-',
            c=color,lw=1.32)
    if arrow:
        ax.add_patch(FancyArrowPatch(left+.36*direction,left+.63*direction,
                     arrowstyle='-|>',mutation_scale=10,lw=.8,color=color))


def vertex(ax,*points):
    ax.scatter(*np.asarray(points).T,s=7,c=INK,zorder=4)


def draw():
    fig,axes=plt.subplots(1,3,figsize=(8.7,2.05),layout='constrained')
    gl,gu,bl,bu=(.19,.26),(.19,.94),(1.88,.26),(1.88,.94)
    ll,uu=(.73,.37),(.73,.83)
    for ax,letter in zip(axes,'abc'):
        ax.set(xlim=(0,2.03),ylim=(.05,1.17),aspect='equal')
        panel_label(ax,letter)
        ax.axis('off')
        segment(ax,gu,uu,gluon=True)
        segment(ax,gl,ll,gluon=True)
        for x,y,label in [(*gu,r'$g$'),(*gl,r'$g$'),(*bu,r'$t$'),(*bl,r'$\bar t$')]:
            ax.text(x+(-.065 if x<1 else .06),y+.09,label,ha='center',fontsize=12)
        vertex(ax,ll,uu)
    segment(axes[0],uu,bu,arrow=True)
    segment(axes[0],bl,ll,arrow=True)
    segment(axes[0],ll,uu,arrow=True)
    segment(axes[1],ll,bu,arrow=True)
    segment(axes[1],bl,uu,arrow=True)
    segment(axes[1],uu,ll,arrow=True)
    r,decay=(1.12,.60),(1.60,.60)
    for a,b in ((ll,uu),(uu,r),(r,ll)):
        segment(axes[2],a,b,arrow=True)
    segment(axes[2],r,decay,pseudoscalar=True)
    axes[2].text(1.37,.69,r'$A$',ha='center',color=RUST,fontsize=12)
    segment(axes[2],decay,bu,arrow=True)
    segment(axes[2],bl,decay,arrow=True)
    vertex(axes[2],r,decay)
    save(fig,'production')


if __name__=='__main__':
    draw()
