"""Shared publication typography, colors and vector/raster export."""
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cycler import cycler

ROOT = Path(__file__).resolve().parents[1]
INPUT_DATA = ROOT / 'data' / 'hepdata'
OUTPUT_ROOT = Path(os.environ.get('TOPONIUM_OUTPUT_DIR', ROOT / 'build'))
DATA, FIG = OUTPUT_ROOT / 'data', OUTPUT_ROOT / 'figures'
INK, MUTED = '#202d39', '#566371'
BLUE, RUST, TEAL, PURPLE = '#245c85', '#b65532', '#23776f', '#79557a'
GRID, PALE = '#dce4ea', '#edf4f8'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10.5,
    'mathtext.fontset': 'stix',
    'text.color': INK,
    'axes.labelsize': 11.5,
    'axes.labelcolor': INK,
    'axes.labelpad': 5,
    'axes.linewidth': .75,
    'axes.edgecolor': MUTED,
    'axes.spines.top': True,
    'axes.spines.right': True,
    'axes.prop_cycle': cycler(color=[BLUE, RUST, TEAL, PURPLE]),
    'axes.axisbelow': True,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.color': INK,
    'ytick.color': INK,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'xtick.major.size': 3.6,
    'ytick.major.size': 3.6,
    'lines.linewidth': 1.75,
    'lines.dash_capstyle': 'butt',
    'legend.frameon': False,
    'legend.fontsize': 9,
    'legend.handlelength': 2.2,
    'legend.handletextpad': .55,
    'legend.labelspacing': .42,
    'pdf.fonttype': 42,
    'figure.dpi': 130,
    'savefig.facecolor': 'white',
})


def paper_axes(ax, *, grid=True, mirror=False):
    ax.margins(x=0)
    ax.tick_params(top=mirror, right=mirror, pad=4.5)
    if grid:
        ax.grid(axis='y', color=GRID, linewidth=.55)


def panel_label(ax, letter):
    ax.text(0, 1.025, '('+letter+')', transform=ax.transAxes, ha='left',
            va='bottom', fontsize=10.5, fontweight='bold')


def prepare_output_dirs():
    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / (name + '.pdf'), bbox_inches='tight', pad_inches=.06)
    fig.savefig(FIG / (name + '.png'), bbox_inches='tight', pad_inches=.06, dpi=300)
    plt.close(fig)
