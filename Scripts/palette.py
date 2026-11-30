# Single source of truth for colours. Edit hex values here only.
TEAL   = "#2A9D8F"   # protocol A
CORAL  = "#E76F51"   # protocol B, M0
NAVY   = "#264653"   # text, paper markers, 1-modal
PURPLE = "#8E7DBE"   # 2D-sorted
GOLD   = "#E9C46A"   # highlight
NAVY2  = "#5B7580"   # 2-modal
GREY   = "#6B7B83"
BG     = "#FAF8F3"

def apply_mpl():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "text.color": NAVY, "axes.labelcolor": NAVY, "axes.edgecolor": NAVY,
        "xtick.color": NAVY, "ytick.color": NAVY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=[TEAL, CORAL, PURPLE, NAVY, GOLD]),
    })