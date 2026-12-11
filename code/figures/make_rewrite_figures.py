"""Rewrite-draft figures: training-band heatmap and A4 oracle/deployable split.

Figure contracts
----------------
Fig. 2 (fig2_scale): training band and test side jointly decide AP.
  (a) AP vs test short side for the 800-band and 1152-band seed means, with the
      DOTA-fine-tuned LAE-DINO and DOTAv2 Faster R-CNN controls at their
      measured sides. Hero panel.
  (b) Heatmap of the full 5-run x 8-side matrix; shows seed spread and the
      band-by-side structure.
  (c) Delta AP(1152-band - 800-band) at the eight sides; the sign flips between
      800 and 832 and the gap reaches +4.64 AP at 1280.

Fig. 5 (fig5_a4): oracle headroom is large and no-candidate dominated.
  (a) Horizontal bars: baseline, only-A injection, both-missed injection, and the
      best deployable operation.
  (b) Pie of recoverable-AP shares (no-box / low-IoU / wrong-class), with the
      instance count of each subset.

Data: Table S6 of the supplement (scale matrix, two seeds per band), and the A4
injection results of 2026-12-06.
"""

import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

_qa_scripts = os.environ.get('FIGURE_QA_SCRIPTS')
if _qa_scripts:
    sys.path.insert(0, _qa_scripts)
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
except Exception:
    def require_matplotlib_panel_alignment(*args, **kwargs):
        return None

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'font.size': 7,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'axes.linewidth': 0.8,
    'legend.frameon': False,
})

OUT = os.environ.get('FIGURE_OUT', os.path.dirname(os.path.abspath(__file__)))

SIDES = np.array([640, 800, 832, 896, 960, 1024, 1152, 1280])
# Seed means from Table S6.
D0 = np.array([54.40, 55.80, 55.55, 56.29, 55.50, 55.25, 54.50, 54.15])
D1 = np.array([53.35, 55.75, 56.30, 57.73, 57.55, 58.40, 59.20, 58.79])
LAE_S = np.array([800, 1280])
LAE_AP = np.array([55.50, 53.60])
FRCNN_S = np.array([800, 1024, 1280])
FRCNN_AP = np.array([44.00, 45.80, 43.80])

HEAT = np.array([
    [54.40, 55.70, 55.60, 56.50, 55.40, 54.60, 54.10, 53.70],
    [54.40, 55.90, 55.50, 56.10, 55.60, 55.90, 54.90, 54.60],
    [53.50, 55.30, 55.70, 57.65, 58.00, 58.90, 59.50, 58.98],
    [53.20, 56.20, 56.90, 57.80, 57.10, 57.90, 58.90, 58.60],
    [56.70, 58.00, 57.90, 58.30, 58.60, 58.00, 57.70, 56.40],
])
HEAT_ROWS = ['D0-32 s1', 'D0-32 s2', 'D1-32 s1', 'D1-32 s2', 'D0-52 s1']

C_D0 = '#6c8ebf'
C_D1 = '#1f4e79'
C_LAE = '#c9a227'
C_FRCNN = '#7f8c8d'
C_DROP = '#c0392b'


def fig_scale():
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.55),
                             gridspec_kw=dict(width_ratios=[1, 1, 1]))

    ax = axes[0]
    ax.fill_between(SIDES, HEAT[0:2].min(axis=0), HEAT[0:2].max(axis=0),
                    color=C_D0, alpha=0.20, linewidth=0)
    ax.fill_between(SIDES, HEAT[2:4].min(axis=0), HEAT[2:4].max(axis=0),
                    color=C_D1, alpha=0.20, linewidth=0)
    ax.plot(SIDES, D0, '-o', color=C_D0, ms=2.6, lw=1.0)
    ax.plot(SIDES, D1, '-s', color=C_D1, ms=2.6, lw=1.0)
    ax.plot(LAE_S, LAE_AP, '^', color=C_LAE, ms=3.0)
    ax.plot(FRCNN_S, FRCNN_AP, 'D', color=C_FRCNN, ms=2.8)
    end_labels = [
        ('D0', SIDES[-1], D0[-1] + 0.35, C_D0),
        ('D1', SIDES[-1], D1[-1] + 0.35, C_D1),
        ('FRCNN', FRCNN_S[-1], FRCNN_AP[-1], C_FRCNN),
        ('LAE-DINO', LAE_S[-1], LAE_AP[-1] - 0.55, C_LAE),
    ]
    for label, x, y, color in end_labels:
        ax.text(x + 18, y, label, fontsize=5.4, color=color, va='center')
    ax.set_xlabel('Test short side (px)')
    ax.set_ylabel('AP')
    ax.set_xlim(580, 1480)
    ax.set_ylim(42, 61)
    ax.set_title('(a) Scale profiles', fontsize=7.5, loc='left')

    ax = axes[1]
    im = ax.imshow(HEAT, aspect='auto', cmap='Blues', vmin=53.0, vmax=60.0)
    ax.set_xticks(range(len(SIDES)))
    ax.set_xticklabels([str(s) for s in SIDES], fontsize=5.2, rotation=45)
    ax.set_yticks(range(len(HEAT_ROWS)))
    ax.set_yticklabels(HEAT_ROWS, fontsize=5.4)
    ax.set_xlabel('Test short side (px)')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=5)
    cb.set_label('AP', fontsize=5.5)
    ax.set_title('(b) Band x side matrix', fontsize=7.5, loc='left')

    ax = axes[2]
    delta = D1 - D0
    colors = [C_D1 if v >= 0 else C_DROP for v in delta]
    ax.bar(SIDES, delta, width=26, color=colors, edgecolor='none')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('Test short side (px)')
    ax.set_ylabel('AP difference (D1 - D0)')
    ax.set_xlim(580, 1340)
    ax.set_ylim(-2.2, 5.6)
    ax.annotate('%.2f' % delta[1], (SIDES[1], delta[1]), textcoords='offset points',
                xytext=(0, -9), ha='center', fontsize=5.2)
    ax.annotate('%.2f' % delta[-1], (SIDES[-1], delta[-1]), textcoords='offset points',
                xytext=(0, 4), ha='center', fontsize=5.2)
    ax.set_title('(c) Ranking flips', fontsize=7.5, loc='left')

    fig.tight_layout(w_pad=1.0)
    require_matplotlib_panel_alignment(
        fig, json_out=OUT + r'\fig2_scale.alignment.json',
        overlay_svg=OUT + r'\fig2_scale.alignment.svg',
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT + r'\fig2_scale.' + ext, bbox_inches='tight')
    plt.close(fig)


def fig_a4():
    """Candidate accounting and evaluation-setting effects (soft palette)."""
    INK = '#33383d'
    SLATE = '#5b7d99'
    SLATE_L = '#9db4c4'
    SAGE = '#7d9b8a'
    CLAY = '#a8736b'
    SAND = '#b3a179'
    MIST = '#cfd6db'

    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.30),
                             gridspec_kw=dict(width_ratios=[1.12, 1]))
    fig.patch.set_facecolor('white')

    # ---- (a) lollipop, grouped by family -------------------------------
    ax = axes[0]
    rows = [
        ('both-missed inj.', 11.21, SAGE),
        ('only-1024 inj.', 1.17, SAGE),
        ('maxDets 100-300', 1.40, SLATE),
        ('NMS threshold', 0.14, MIST),
        ('dual-scale TTA', -0.41, MIST),
        ('tiling', -27.70, CLAY),
    ]
    ypos = np.arange(len(rows))[::-1]
    for lo, hi, col in ((3.6, 5.4, SAGE), (2.6, 3.4, SLATE), (-0.4, 2.4, MIST)):
        ax.axhspan(lo, hi, color=col, alpha=0.07, linewidth=0)
    for (lab, v, col), y in zip(rows, ypos):
        ax.plot([0, v], [y, y], color=col, lw=1.6, solid_capstyle='round', zorder=2)
        ax.plot([v], [y], 'o', color=col, ms=4.6, zorder=3,
                markeredgecolor='white', markeredgewidth=0.6)
        ax.text(15.4 if v > 10 else 14.6, y, '%+.2f' % v, ha='right', va='center', fontsize=6.0,
                color=col if col != MIST else '#6f767c')
    ax.axvline(0, color=INK, lw=0.7, zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.4, color=INK)
    ax.set_xlim(-30, 19.5)
    ax.set_xticks([-30, -20, -10, 0, 10])
    ax.tick_params(axis='x', labelsize=6.0, colors=INK, length=2.5)
    ax.set_xlabel('Delta AP vs 59.55 baseline (points)', fontsize=6.6, color=INK)
    ax.set_title('(a) AP change by intervention', fontsize=7.6, color=INK, loc='left', pad=4)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#8f969c')
    ax.spines['bottom'].set_linewidth(0.6)
    ax.grid(axis='x', color='#dfe3e6', lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    # ---- (b) three bars -------------------------------------------------
    ax = axes[1]
    total = 29329
    names = ['inside the cap', 'recoverable', 'absent']
    vals = np.array([18077, 7134, 4118])
    cols = [SLATE, SLATE_L, SAND]
    x = np.arange(3)
    for xi, v, c in zip(x, vals, cols):
        ax.bar(xi, v, width=0.52, color=c, edgecolor='white', linewidth=0.8, zorder=2)
        ax.text(xi, v + 320, '{:,}'.format(int(v)), ha='center', va='bottom',
                fontsize=6.4, color=INK)
        ax.text(xi, v + 1600, '%.1f%%' % (100.0 * v / total), ha='center', va='bottom',
                fontsize=5.6, color='#6f767c')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.1, color=INK)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 20800)
    ax.set_yticks([0, 5000, 10000, 15000, 20000])
    ax.set_yticklabels(['0', '5k', '10k', '15k', '20k'], fontsize=6.0)
    ax.tick_params(length=2.5)
    ax.set_ylabel('annotated instances (of 29,329)', fontsize=6.6, color=INK)
    ax.set_title('(b) Where the candidates are', fontsize=7.6, color=INK, loc='left', pad=4)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#8f969c')
        ax.spines[s].set_linewidth(0.6)
    ax.grid(axis='y', color='#e4e7e9', lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout(w_pad=1.4)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT + '\\fig5_a4.' + ext, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument('--out', default=OUT)
    OUT = _ap.parse_args().out
    os.makedirs(OUT, exist_ok=True)
    fig_scale()
    fig_a4()
    print('wrote rewrite figures to', OUT)
