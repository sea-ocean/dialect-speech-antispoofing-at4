#!/usr/bin/env python3
"""
Render all 4 publication-grade figures for the AT4 paper with EXTRA-LARGE fonts,
rich neural sub-layer blocks in Figure 2, zero label overlaps, and zero CJK-ASCII spaces:
1. `fig1_literature_overview.png`: Clean 4-stage research evolution diagram.
2. `fig2_model_architecture.png`: Detailed multi-block neural architecture diagram (ACL/Interspeech style)
   showing Waveform -> 7-Layer CNN -> 24-Layer Transformer hierarchy -> Pooling & Sigmoid Gate ->
   Parallel Mean Branch (Linear + BatchNorm + SiLU) & Zero-Init Bottleneck Adapter (1024->64->256) ->
   Residual (+) -> 128-d Hypersphere Embedding -> Cross-Entropy & One-Class Contrastive Heads.
3. `fig3_cross_dialect_eer.png`: Wide, overlap-free 4-Fold cross-dialect EER bar chart & Cantonese DET curve.
4. `fig4_layer_weights_and_ablation.png`: Large-font 24-layer probing curve & ablation comparison.
"""
import json
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def draw_box(
    ax, x, y, w, h, title, subtitle="",
    bg="#FFFFFF", border="#2563EB", title_col="#0F172A", sub_col="#334155",
    header_bg=None, lw=2.2, ls="-", title_fs=14.2, sub_fs=12.4, rounding=0.015, z=4
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=bg, edgecolor=border, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(box)
    if header_bg is not None:
        hh = h * 0.40
        hdr = FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            facecolor=header_bg, edgecolor=border, linewidth=lw, zorder=z + 1
        )
        ax.add_patch(hdr)
        ax.plot([x, x + w], [y + h - hh, y + h - hh], color=border, lw=1.5, zorder=z + 2)
        ax.text(
            x + w / 2, y + h - hh / 2, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold", color="#FFFFFF", zorder=z + 3
        )
        if subtitle:
            ax.text(
                x + w / 2, y + (h - hh) / 2, subtitle,
                ha="center", va="center", fontsize=sub_fs, color=sub_col, linespacing=1.42, zorder=z + 3
            )
    else:
        if subtitle:
            ax.text(
                x + w / 2, y + h * 0.66, title,
                ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_col, zorder=z + 2
            )
            ax.text(
                x + w / 2, y + h * 0.29, subtitle,
                ha="center", va="center", fontsize=sub_fs, color=sub_col, linespacing=1.32, zorder=z + 2
            )
        else:
            ax.text(
                x + w / 2, y + h / 2, title,
                ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_col, zorder=z + 2
            )


def draw_subcontainer(ax, x, y, w, h, title, bg, border, title_col, ls="-", lw=2.0, z=3):
    panel = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor=bg, edgecolor=border, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(panel)
    ax.text(
        x + w / 2, y + h - 0.036, title,
        ha="center", va="center", fontsize=13.4, fontweight="bold", color=title_col, zorder=z + 1
    )


def draw_zone(ax, x, y, w, h, label, bg, border, label_col, ls="--"):
    panel = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.020",
        facecolor=bg, edgecolor=border, linewidth=2.1, linestyle=ls, zorder=1
    )
    ax.add_patch(panel)
    ax.text(
        x + w / 2, y + h - 0.045, label,
        ha="center", va="center", fontsize=15.0, fontweight="bold", color=label_col, zorder=2
    )


def draw_plus_node(ax, cx, cy, r_x=0.018, r_y=0.036, color="#059669", bg="#FFFFFF"):
    badge = FancyBboxPatch(
        (cx - r_x, cy - r_y), 2 * r_x, 2 * r_y,
        boxstyle=f"round,pad=0.0,rounding_size={r_x}",
        facecolor=bg, edgecolor=color, linewidth=2.3, zorder=6
    )
    ax.add_patch(badge)
    ax.text(cx, cy, "+", ha="center", va="center", fontsize=17.0, fontweight="bold", color=color, zorder=7)


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=2.3, ls="-", scale=15):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=scale, linewidth=lw, linestyle=ls,
        color=color, shrinkA=0, shrinkB=0, zorder=8
    )
    ax.add_patch(arr)


def render_fig1_literature(res_dir: str):
    fig, ax = plt.subplots(figsize=(10.2, 2.95), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    boxes = [
        (0.010, 0.11, 0.222, 0.78, "端到端声学检测", "LCNN与AASIST\n易过拟合单一语料", "#EFF6FF", "#2563EB", "#2563EB"),
        (0.266, 0.11, 0.222, 0.78, "多语种预训练表征", "XLS-R与Whisper\n提取跨语言多层特征", "#ECFDF5", "#059669", "#059669"),
        (0.522, 0.11, 0.222, 0.78, "跨方言偏移分析", "HABLA与TAPAS\n口音与词汇引发误报", "#F5F3FF", "#7C3AED", "#7C3AED"),
        (0.778, 0.11, 0.212, 0.78, "本文XLSR-HACA", "层注意力与轻量适配\n结合单类对比学习", "#FFFBEB", "#D97706", "#D97706"),
    ]
    for x, y, w, h, t, sub, bg, bd, hbg in boxes:
        draw_box(ax, x, y, w, h, t, sub, bg=bg, border=bd, header_bg=hbg, title_fs=15.0, sub_fs=13.0)

    draw_arrow(ax, 0.232, 0.50, 0.266, 0.50, "#475569", lw=2.6)
    draw_arrow(ax, 0.488, 0.50, 0.522, 0.50, "#475569", lw=2.6)
    draw_arrow(ax, 0.744, 0.50, 0.778, 0.50, "#D97706", lw=2.6)

    plt.tight_layout(pad=0.10)
    fig.savefig(os.path.join(res_dir, "fig1_literature_overview.png"), dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def render_fig2_architecture(res_dir: str):
    """
    Detailed academic neural architecture diagram (ACL/Interspeech style) with EXTRA-LARGE fonts:
    - Zone 1 (预训练语音编码器·冻结): Waveform -> 7层卷积特征编码 -> Stacked Transformer (1-8, 9-16, 17-24)
    - Zone 2 (层注意力网络): 时序均值与标准差池化 -> Sigmoid门控权重 -> 24层特征加权融合
    - Zone 3 (时序统计与轻量适配器):
        * Upper sub-container (均值特征主支路): [线性降维1024→256] -> [批归一化与SiLU]
        * Lower sub-container (轻量瓶颈适配器): [瓶颈降维1024→64] -> [零初始升维64→256]
        * Residual addition (+)
    - Zone 4 (优化目标与判别输出): 128维超球面嵌入 -> 交叉熵分类损失 (top) & 单类原型对比损失 (bottom)
    """
    fig, ax = plt.subplots(figsize=(11.2, 5.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # --- 4 Top-Level Module Zones ---
    draw_zone(ax, 0.008, 0.025, 0.290, 0.95, "预训练编码器·冻结参数", "#F0F7FF", "#2563EB", "#1E3A8A", ls="--")
    draw_zone(ax, 0.322, 0.025, 0.176, 0.95, "层注意力网络", "#EEF2FF", "#4F46E5", "#312E81", ls="-")
    draw_zone(ax, 0.514, 0.025, 0.268, 0.95, "时序统计与轻量适配器", "#ECFDF5", "#059669", "#064E3B", ls="-")
    draw_zone(ax, 0.798, 0.025, 0.194, 0.95, "损失函数与判别输出", "#FFFBEB", "#D97706", "#92400E", ls="-")

    # =========================================================================
    # Zone 1: Input Waveform -> 7-Layer CNN -> 3 Stacked Transformer Groups
    # =========================================================================
    draw_box(
        ax, 0.019, 0.14, 0.105, 0.24,
        "多方言语音", "16kHz波形",
        bg="#FFFFFF", border="#3B82F6", title_col="#1E3A8A", title_fs=13.5, sub_fs=12.0
    )
    draw_box(
        ax, 0.019, 0.50, 0.105, 0.26,
        "7层卷积编码", "20ms帧特征",
        bg="#DBEAFE", border="#2563EB", title_col="#1E3A8A", title_fs=13.2, sub_fs=11.8
    )
    # Upward arrow: Waveform -> 7-Layer CNN
    draw_arrow(ax, 0.0715, 0.38, 0.0715, 0.50, "#2563EB", lw=2.3)

    # Stacked Transformer Layer Groups (Bottom -> Middle -> Top, true bottom-up hierarchy!)
    draw_box(
        ax, 0.146, 0.08, 0.138, 0.21,
        "第1至8层", "底层声学伪影",
        bg="#DBEAFE", border="#2563EB", title_col="#1E3A8A", title_fs=13.8, sub_fs=12.0
    )
    draw_box(
        ax, 0.146, 0.37, 0.138, 0.21,
        "第9至16层", "中层音素韵律",
        bg="#DBEAFE", border="#2563EB", title_col="#1E3A8A", title_fs=13.8, sub_fs=12.0
    )
    draw_box(
        ax, 0.146, 0.66, 0.138, 0.21,
        "第17至24层", "高层词汇语义",
        bg="#EFF6FF", border="#60A5FA", title_col="#1E3A8A", title_fs=13.8, sub_fs=12.0
    )
    # Orthogonal feed from 7-Layer CNN (right edge 0.124, y=0.63) down into Layer 1-8 (left edge 0.146, y=0.185)
    ax.plot([0.124, 0.135], [0.63, 0.63], color="#2563EB", lw=2.2, zorder=5)
    ax.plot([0.135, 0.135], [0.185, 0.63], color="#2563EB", lw=2.2, zorder=5)
    draw_arrow(ax, 0.135, 0.185, 0.146, 0.185, "#2563EB", lw=2.2, scale=13)
    # Sequential upward Transformer arrows: L1-8 -> L9-16 -> L17-24
    draw_arrow(ax, 0.215, 0.29, 0.215, 0.37, "#2563EB", lw=2.2, scale=13)
    draw_arrow(ax, 0.215, 0.58, 0.215, 0.66, "#2563EB", lw=2.2, scale=13)

    # =========================================================================
    # Zone 2: Layer Attention Network (3 Stacked Neural Operations)
    # =========================================================================
    draw_box(
        ax, 0.334, 0.66, 0.151, 0.21,
        "时序统计池化", "计算帧均值与标准差",
        bg="#FFFFFF", border="#4F46E5", title_col="#312E81", title_fs=13.5, sub_fs=11.6
    )
    draw_box(
        ax, 0.334, 0.37, 0.151, 0.21,
        "门控层权重", "Sigmoid与层偏置",
        bg="#FFFFFF", border="#4F46E5", title_col="#312E81", title_fs=13.5, sub_fs=11.8
    )
    draw_box(
        ax, 0.334, 0.08, 0.151, 0.21,
        "24层加权融合", "输出跨层统计特征",
        bg="#E0E7FF", border="#4F46E5", title_col="#312E81", title_fs=13.5, sub_fs=11.8
    )
    # Multi-layer tap bus from all 3 Transformer groups (x=0.284 -> bus x=0.310 -> Pooling at y=0.765)
    ax.plot([0.284, 0.310], [0.765, 0.765], color="#4F46E5", lw=2.2, zorder=5)
    ax.plot([0.284, 0.310], [0.475, 0.475], color="#4F46E5", lw=2.2, zorder=5)
    ax.plot([0.284, 0.310], [0.185, 0.185], color="#4F46E5", lw=2.2, zorder=5)
    ax.plot([0.310, 0.310], [0.185, 0.765], color="#4F46E5", lw=2.2, zorder=5)
    draw_arrow(ax, 0.310, 0.765, 0.334, 0.765, "#4F46E5", lw=2.2, scale=14)
    # Downward flow inside Zone 2: Pooling -> Sigmoid Gate -> 24-Layer Weighted Sum
    draw_arrow(ax, 0.4095, 0.66, 0.4095, 0.58, "#4F46E5", lw=2.3, scale=14)
    draw_arrow(ax, 0.4095, 0.37, 0.4095, 0.29, "#4F46E5", lw=2.3, scale=14)

    # =========================================================================
    # Zone 3: Temporal Statistics & Lightweight Adapter (Nested Sub-Layer Pills!)
    # =========================================================================
    # Upper Sub-Container: Mean Feature Branch
    draw_subcontainer(ax, 0.530, 0.52, 0.194, 0.36, "均值特征主支路", "#FFFFFF", "#059669", "#064E3B")
    draw_box(
        ax, 0.544, 0.70, 0.166, 0.105,
        "线性降维1024→256", "",
        bg="#ECFDF5", border="#10B981", title_col="#064E3B", title_fs=12.6, lw=1.8
    )
    draw_box(
        ax, 0.544, 0.545, 0.166, 0.105,
        "批归一化与SiLU", "",
        bg="#D1FAE5", border="#059669", title_col="#064E3B", title_fs=12.6, lw=1.8
    )
    draw_arrow(ax, 0.627, 0.70, 0.627, 0.65, "#059669", lw=2.0, scale=12)

    # Lower Sub-Container: Lightweight Bottleneck Adapter
    draw_subcontainer(ax, 0.530, 0.08, 0.194, 0.36, "标准差轻量适配器", "#FFFFFF", "#059669", "#064E3B")
    draw_box(
        ax, 0.544, 0.26, 0.166, 0.105,
        "瓶颈降维1024→64", "",
        bg="#ECFDF5", border="#10B981", title_col="#064E3B", title_fs=12.6, lw=1.8
    )
    draw_box(
        ax, 0.544, 0.105, 0.166, 0.105,
        "零初始升维64→256", "",
        bg="#D1FAE5", border="#059669", title_col="#064E3B", title_fs=12.6, lw=1.8
    )
    draw_arrow(ax, 0.627, 0.26, 0.627, 0.21, "#059669", lw=2.0, scale=12)

    # Fork from Zone 2 Weighted Sum (right edge 0.485, y=0.185) -> Upper & Lower Sub-Containers
    ax.plot([0.485, 0.506], [0.185, 0.185], color="#059669", lw=2.2, zorder=5)
    ax.plot([0.506, 0.506], [0.185, 0.70], color="#059669", lw=2.2, zorder=5)
    draw_arrow(ax, 0.506, 0.70, 0.530, 0.70, "#059669", lw=2.2, scale=14)
    draw_arrow(ax, 0.506, 0.26, 0.530, 0.26, "#059669", lw=2.2, scale=14)

    # Residual Addition Node (+) at cx=0.754, cy=0.48
    draw_plus_node(ax, 0.754, 0.48, r_x=0.017, r_y=0.035, color="#059669", bg="#FFFFFF")
    # Upper sub-container right edge (0.724, 0.66) -> down into (+) top (0.754, 0.515)
    ax.plot([0.724, 0.754], [0.66, 0.66], color="#059669", lw=2.2, zorder=5)
    draw_arrow(ax, 0.754, 0.66, 0.754, 0.515, "#059669", lw=2.2, scale=13)
    # Lower sub-container right edge (0.724, 0.22) -> up into (+) bottom (0.754, 0.445)
    ax.plot([0.724, 0.754], [0.22, 0.22], color="#059669", lw=2.2, zorder=5)
    draw_arrow(ax, 0.754, 0.22, 0.754, 0.445, "#059669", lw=2.2, scale=13)

    # =========================================================================
    # Zone 4: Optimization Objectives & Decision Output
    # =========================================================================
    draw_box(
        ax, 0.812, 0.66, 0.166, 0.21,
        "交叉熵分类损失", "输出真伪鉴别得分",
        bg="#FFFFFF", border="#D97706", title_col="#92400E", title_fs=13.5, sub_fs=11.8
    )
    draw_box(
        ax, 0.812, 0.38, 0.166, 0.20,
        "128维特征嵌入", "超球面二范数归一化",
        bg="#FEF3C7", border="#D97706", title_col="#92400E", title_fs=13.5, sub_fs=11.6
    )
    draw_box(
        ax, 0.812, 0.08, 0.166, 0.22,
        "单类原型对比损失", "聚拢多方言真实语音\n推离合成伪造样本",
        bg="#FFF7ED", border="#EA580C", title_col="#9A3412", ls="--", title_fs=13.2, sub_fs=11.5
    )
    # Straight horizontal arrow from (+) (0.771, 0.48) -> 128-d Embedding (0.812, 0.48)
    draw_arrow(ax, 0.771, 0.48, 0.812, 0.48, "#D97706", lw=2.4, scale=15)
    # Vertical arrows from Embedding up to Classifier & down to One-Class Prototype Loss
    draw_arrow(ax, 0.895, 0.58, 0.895, 0.66, "#D97706", lw=2.3, scale=14)
    draw_arrow(ax, 0.895, 0.38, 0.895, 0.30, "#EA580C", lw=2.2, ls="--", scale=14)

    plt.tight_layout(pad=0.08)
    fig.savefig(os.path.join(res_dir, "fig2_model_architecture.png"), dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def render_fig3_lodo_and_det(res_dir: str):
    with open(os.path.join(res_dir, "lodo_4fold_summary.json"), "r", encoding="utf-8") as f:
        lodo = json.load(f)
    with open(os.path.join(res_dir, "layer_analysis_and_det.json"), "r", encoding="utf-8") as f:
        det_data = json.load(f)["yue_det_curves"]

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(12.2, 4.6), dpi=300,
        gridspec_kw={"width_ratios": [1.34, 1.0]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    cats = ["北方普通话", "台湾华语", "西南官话", "香港粤语", "四折平均"]
    d_keys = ["CMN", "TWM", "SWM", "YUE"]
    models_plot = [
        ("AASIST", "#64748B"),
        ("XLSR-SLS", "#3B82F6"),
        ("XLSR-HACA", "#059669"),
    ]
    x = np.arange(len(cats)) * 1.18
    width = 0.285
    bar_step = 0.315

    for idx, (m_name, col) in enumerate(models_plot):
        vals = [lodo[m_name]["folds"][dk]["eer_pct"] for dk in d_keys] + [lodo[m_name]["mean_lodo_eer_pct"]]
        offset = (idx - 1.0) * bar_step
        bars = ax0.bar(x + offset, vals, width, label=m_name, color=col, edgecolor="#FFFFFF", linewidth=0.8)
        for b in bars:
            h = b.get_height()
            ax0.text(
                b.get_x() + b.get_width() / 2, h + 0.7,
                f"{h:.1f}", ha="center", va="bottom", fontsize=11.6, fontweight="bold", color="#0F172A"
            )

    max_y = max(lodo[m]["worst_dialect_eer_pct"] for m, _ in models_plot)
    ax0.set_ylim(0, max_y * 1.32 + 3.0)
    ax0.set_xticks(x)
    ax0.set_xticklabels(cats, fontsize=12.8, fontweight="bold")
    ax0.tick_params(axis="y", labelsize=12.2)
    ax0.set_ylabel("跨方言零样本EER(%)↓", fontsize=13.6, fontweight="bold")
    ax0.set_title("(a)四折跨方言留一评测EER对比", fontsize=14.8, fontweight="bold", pad=10)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(fontsize=12.0, loc="upper center", ncol=3, framealpha=0.95)

    det_styles = [
        ("LCNN", "#94A3B8", "--"),
        ("AASIST", "#64748B", "-."),
        ("XLSR-Linear", "#F59E0B", "-"),
        ("XLSR-SLS", "#2563EB", "-"),
        ("XLSR-HACA", "#059669", "-"),
    ]
    for m_name, col, ls in det_styles:
        if m_name in det_data:
            far = det_data[m_name]["far_pct"]
            frr = det_data[m_name]["frr_pct"]
            eer_v = det_data[m_name]["eer_pct"]
            lw = 3.0 if m_name == "XLSR-HACA" else 2.2
            ax1.plot(far, frr, color=col, linestyle=ls, linewidth=lw, label=f"{m_name}: {eer_v:.1f}%")

    ax1.plot([0, 62], [0, 62], color="#CBD5E1", linestyle=":", linewidth=1.5)
    ax1.set_xlim(0, 62)
    ax1.set_ylim(0, 62)
    ax1.tick_params(axis="both", labelsize=12.2)
    ax1.set_xlabel("假接受率FAR(%)", fontsize=13.6, fontweight="bold")
    ax1.set_ylabel("假拒绝率FRR(%)", fontsize=13.6, fontweight="bold")
    ax1.set_title("(b)香港粤语测试集DET误差曲线", fontsize=14.8, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=11.4, loc="lower left", framealpha=0.95)

    plt.tight_layout(pad=0.65)
    fig.savefig(os.path.join(res_dir, "fig3_cross_dialect_eer.png"), dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def render_fig4_layers_and_ablation(res_dir: str):
    with open(os.path.join(res_dir, "layer_analysis_and_det.json"), "r", encoding="utf-8") as f:
        ldata = json.load(f)
    with open(os.path.join(res_dir, "ablation_results.json"), "r", encoding="utf-8") as f:
        abl = json.load(f)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    layers = np.arange(1, 25)
    lw = np.asarray(ldata["learned_layer_weights"]) * 100.0
    sep = np.asarray(ldata["empirical_layer_separation"])
    sep_norm = sep / (sep.sum() + 1e-8) * 100.0

    ax0.bar(layers, lw, color="#3B82F6", alpha=0.85, width=0.68, label="模型习得层权重(%)")
    ax0.plot(layers, sep_norm, color="#D97706", marker="o", markersize=5.5, linewidth=2.6, label="真伪特征可分度(%)")
    ax0.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax0.tick_params(axis="both", labelsize=12.2)
    ax0.set_xlabel("XLS-R预训练网络层序号", fontsize=13.6, fontweight="bold")
    ax0.set_ylabel("归一化比例(%)", fontsize=13.6, fontweight="bold")
    ax0.set_title("(a)各层习得权重与真伪可分度分布", fontsize=14.8, fontweight="bold", pad=10)
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(fontsize=11.8, loc="upper right", framealpha=0.95)

    short_labels = ["完整模型\nXLSR-HACA", "去除单类\n对比损失", "去除轻量\n适配器", "去除层注\n意力网络"]
    ab_keys = list(abl.keys())
    mean_eers = [abl[k]["mean_lodo_eer_pct"] for k in ab_keys]
    colors_ab = ["#059669", "#3B82F6", "#6366F1", "#8B5CF6"]

    xa = np.arange(len(ab_keys))
    bars = ax1.bar(xa, mean_eers, width=0.50, color=colors_ab, edgecolor="#FFFFFF", linewidth=0.9)
    for b in bars:
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2, h + 0.4,
            f"{h:.2f}%", ha="center", va="bottom", fontsize=12.6, fontweight="bold", color="#0F172A"
        )

    ax1.set_ylim(0, max(mean_eers) * 1.28 + 2.2)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(short_labels, fontsize=12.4, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=12.2)
    ax1.set_ylabel("四折平均跨方言EER(%)↓", fontsize=13.6, fontweight="bold")
    ax1.set_title("(b)模型核心组件消融实验对比", fontsize=14.8, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=0.65)
    fig.savefig(os.path.join(res_dir, "fig4_layer_weights_and_ablation.png"), dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res_dir = os.path.join(repo_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    render_fig1_literature(res_dir)
    render_fig2_architecture(res_dir)
    if os.path.isfile(os.path.join(res_dir, "lodo_4fold_summary.json")):
        render_fig3_lodo_and_det(res_dir)
        render_fig4_layers_and_ablation(res_dir)
    print("Rendered rich extra-large-font figures in", res_dir)
