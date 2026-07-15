"""
Distribution of Rg and Ree  —  ACS publication-quality
Clean x-axis labels, no overlap, wider Ree panel
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'font.family': 'Arial', 'font.size': 15, 'axes.labelsize': 15, 'axes.titlesize': 15, 'axes.linewidth': 0.8, 'xtick.direction': 'out', 'ytick.direction': 'in', 'xtick.major.size': 3.5, 'ytick.major.size': 3.5, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'ytick.minor.visible': True, 'ytick.minor.size': 2.0, 'ytick.minor.width': 0.6, 'xtick.minor.visible': False, 'legend.frameon': False, 'figure.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42})

def read_xvg(path, col=1):
    vals = []
    with open(path) as fh:
        for ln in fh:
            if ln.startswith(('#', '@')):
                continue
            fields = ln.split()
            if len(fields) > col:
                vals.append(float(fields[col]))
    return np.array(vals)
rg_ang = read_xvg('rg.xvg', col=1) * 10.0
ree_ang = read_xvg('ree.xvg', col=1) * 10.0
print(f'Rg  : {rg_ang.min():.1f}–{rg_ang.max():.1f} Å  n={len(rg_ang)}')
print(f'Ree : {ree_ang.min():.1f}–{ree_ang.max():.1f} Å  n={len(ree_ang)}')

def make_hist(data, bin_width):
    lo = int(np.floor(data.min() / bin_width)) * bin_width
    hi = int(np.ceil(data.max() / bin_width)) * bin_width + bin_width
    bins = np.arange(lo, hi + 1e-09, bin_width)
    counts, edges = np.histogram(data, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    pct = 100.0 * counts / counts.sum()
    return (centers, counts, pct)
rg_centers, rg_counts, rg_pct = make_hist(rg_ang, bin_width=1)
ree_centers, ree_counts, ree_pct = make_hist(ree_ang, bin_width=5)
COLOR_RG = '#1B3A6B'
COLOR_REE = '#0E6B5E'
COLOR_PEAK = '#D55E00'

def draw_panel(ax, centers, counts, pct, color, peak_color, xlabel, panel_label, title, bin_width, rotate_xticks=False, xtick_step=None):
    peak_idx = np.argmax(counts)
    bar_colors = [peak_color if i == peak_idx else color for i in range(len(centers))]
    bar_w = bin_width * 0.75
    ax.bar(centers, pct, width=bar_w, color=bar_colors, linewidth=0, zorder=2)
    y_top = pct.max()
    offset = y_top * 0.012
    for xc, cnt, yp in zip(centers, counts, pct):
        if cnt == 0:
            continue
        ax.text(xc, yp + offset, f'{cnt:,}', ha='center', va='bottom', fontsize=15, color='#333333', rotation=90, clip_on=False)
    x_lo = centers[0] - bin_width
    x_hi = centers[-1] + bin_width
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0, y_top * 1.38)
    n_bars = len(centers)
    if xtick_step is not None:
        step = xtick_step
    elif n_bars <= 20:
        step = 1
    elif n_bars <= 35:
        step = 2
    else:
        step = 5
    tick_pos = centers[::step]
    tick_labels = [f'{int(round(c))}' for c in tick_pos]
    ax.set_xticks(tick_pos)
    rotation = 45 if rotate_xticks else 0
    ha = 'right' if rotate_xticks else 'center'
    ax.set_xticklabels(tick_labels, fontsize=7.5, rotation=rotation, ha=ha)
    ax.set_xlabel(xlabel, labelpad=6 if rotate_xticks else 4, fontsize=15)
    ax.set_ylabel('% of Trajectory', labelpad=4, fontsize=15)
    pass
    ax.text(-0.18, 1.05, panel_label, transform=ax.transAxes, fontsize=15, fontweight='bold', va='top')
    peak_x = centers[peak_idx]
    peak_pct = pct[peak_idx]
    span = x_hi - x_lo
    arrow_dx = span * 0.18
    if peak_x > 0.6 * (x_lo + x_hi):
        arrow_dx = -span * 0.18
    ax.annotate(f'Peak: {int(round(peak_x))} Å\n({counts[peak_idx]:,} frames)', xy=(peak_x, peak_pct), xytext=(peak_x + arrow_dx, peak_pct * 0.78), fontsize=15, color=peak_color, fontweight='bold', arrowprops=dict(arrowstyle='-|>', color=peak_color, lw=0.9), bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
    ax.grid(axis='y', lw=0.4, color='#CCCCCC', zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.8), gridspec_kw={'wspace': 0.35, 'width_ratios': [1, 1.5]})
draw_panel(ax1, rg_centers, rg_counts, rg_pct, color=COLOR_RG, peak_color=COLOR_PEAK, xlabel='Radius of Gyration, $R_g$ (Å)', panel_label='(A)', title='Distribution of $R_g$', bin_width=1, rotate_xticks=False)
draw_panel(ax2, ree_centers, ree_counts, ree_pct, color=COLOR_REE, peak_color=COLOR_PEAK, xlabel='End-to-End Distance, $R_{ee}$ (Å)', panel_label='(B)', title='Distribution of $R_{ee}$', bin_width=5, rotate_xticks=True, xtick_step=1)
pass
fig.tight_layout()
for fmt in ('png', 'pdf'):
    fig.savefig(f'rg_ree_distribution.{fmt}', dpi=600 if fmt == 'png' else None, bbox_inches='tight')
    print(f'Saved → rg_ree_distribution.{fmt}')
plt.show()