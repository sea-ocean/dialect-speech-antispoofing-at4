#!/usr/bin/env python3
"""Render one clean, large-font display equation image for Section 3.4."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "equations")
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

    fig, ax = plt.subplots(figsize=(7.2, 0.75), dpi=300)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")
    ax.text(
        0.47, 0.50,
        r"$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{OC}} + \lambda \, \mathcal{L}_{\mathrm{CE}}$",
        fontsize=17, ha="center", va="center", color="#0F172A"
    )
    ax.text(0.95, 0.50, "(1)", fontsize=12.5, ha="right", va="center", family="Times New Roman", color="#1E293B")
    out_path = os.path.join(out_dir, "eq_oc_loss.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved equation:", out_path)


if __name__ == "__main__":
    main()
