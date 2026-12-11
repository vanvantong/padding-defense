"""Shared plotting helpers."""
import matplotlib.pyplot as plt

STYLES = {
    "immediate": ("Immediate sharing", "tab:red", "o"),
    "deterministic": ("Deterministic periodic", "tab:orange", "s"),
    "pppa": ("PPPA", "tab:blue", "D"),
    "random": ("Random reserve split", "tab:purple", "v"),
    "fixed": ("Fixed quotas", "tab:green", "^"),
}


def setup():
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})


def watermark_if_not_measured(fig, data_sources):
    """Draw a watermark unless every row comes from real measurements."""
    sources = {str(s) for s in data_sources}
    if sources != {"measured"}:
        label = "TOY DATA" if "toy" in sources else "NOT MEASURED"
        fig.text(0.5, 0.5, label, fontsize=24, color="red", alpha=0.25,
                 ha="center", va="center", rotation=25, weight="bold")
