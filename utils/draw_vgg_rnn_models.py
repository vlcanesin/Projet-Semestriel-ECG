import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

# ==============================
# DRAWING UTILITIES
# ==============================

def draw_box(ax, x, y, w, h, text, fc="#d5f5e3", ec="black", rotation=0):
    rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1.2)
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=9,
        rotation=rotation,
        wrap=True
    )

def draw_arrow(ax, x1, y1, x2, y2, dashed=False):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="->",
            linewidth=1.2,
            linestyle="--" if dashed else "-",
            color="black"
        )
    )

# ==============================
# MAIN VISUALIZATION FUNCTION
# ==============================

def visualize_vgg_rnn_linear(
    depth,
    block_depth,
    initial_kernel_amount="C₀",
    growing_factor="g",
    seq_len="L₀",
    mlp_widths=("H₁", "H₂"),
    residual=True
):
    fig, ax = plt.subplots(figsize=(18, 6))

    x = 0.0
    y_center = 0.0

    box_w = 0.9
    base_h = 3.6
    x_gap = 0.6

    # === INPUT ===
    draw_box(
        ax, x, y_center - base_h / 2,
        box_w, base_h,
        text="Input\n(B, C₀, L₀)",
        fc="#f2f2f2",
        rotation=90
    )
    prev_x = x + box_w
    prev_y = y_center
    x += box_w + x_gap

    # === BLOCKS ===
    layer_index = 0

    for d in range(depth):
        block_start_x = x

        for b in range(block_depth):
            c_expr = f"C₀·{growing_factor}^{d}"
            l_expr = f"L₀ / 2^{layer_index + 1}"

            h = base_h * (0.75 ** layer_index)

            # Conv
            draw_box(
                ax,
                x, y_center - h / 2,
                box_w, h,
                text=f"C={c_expr}\nL={l_expr}",
                fc="#d5f5e3",
                rotation=90
            )
            draw_arrow(ax, prev_x, prev_y, x, y_center)

            prev_x = x + box_w
            x += box_w + x_gap

            # Pool
            draw_box(
                ax,
                x, y_center - h / 2,
                box_w, h,
                text="÷2",
                fc="#ebdef0",
                rotation=90
            )
            draw_arrow(ax, prev_x, prev_y, x, y_center)

            prev_x = x + box_w
            x += box_w + x_gap

            layer_index += 1

        # Residual
        if residual:
            draw_arrow(
                ax,
                block_start_x,
                y_center + base_h / 2 + 0.4,
                prev_x,
                y_center + base_h / 2 + 0.4,
                dashed=True
            )

        # Reprojection
        draw_box(
            ax,
            x, y_center - base_h * 0.4,
            box_w, base_h * 0.8,
            text="1×1",
            fc="#fadbd8",
            rotation=90
        )
        draw_arrow(ax, prev_x, prev_y, x, y_center)

        prev_x = x + box_w
        x += box_w + 1.0

    # === MLP ===
    for h_name in mlp_widths:
        draw_box(
            ax,
            x, y_center - 1.4,
            box_w, 2.8,
            text=h_name,
            fc="#d6eaf8",
            rotation=90
        )
        draw_arrow(ax, prev_x, prev_y, x, y_center)
        prev_x = x + box_w
        x += box_w + 0.8

    # === OUTPUT ===
    draw_box(
        ax,
        x, y_center - 1.2,
        box_w, 2.4,
        text="Output\n(B, classes)",
        fc="#f9e79f",
        rotation=90
    )
    draw_arrow(ax, prev_x, prev_y, x, y_center)

    # === CLEANUP LIMITS ===
    ax.set_xlim(-0.6, x + 1)
    ax.set_ylim(-3.8, 3.2)
    ax.axis("off")
    ax.set_title(
        "VGG_RNN – Linear Architecture View\n(Symbolic dimensions, hyperparameter-driven)",
        fontsize=14
    )

    # ======================
    # LEGENDS
    # ======================

    legend_y = -2.6
    legend_x = -0.2

    ax.text(
        legend_x, legend_y + 0.4,
        "Layer types",
        fontsize=10,
        weight="bold",
        zorder=10
    )

    legend_items = [
        ("Conv block", "#d5f5e3"),
        ("MaxPooling", "#ebdef0"),
        ("1×1 Reprojection", "#fadbd8"),
        ("Fully connected", "#d6eaf8"),
        ("Output", "#f9e79f"),
    ]

    for i, (label, color) in enumerate(legend_items):
        ax.add_patch(
            Rectangle(
                (legend_x, legend_y - i * 0.35),
                0.3, 0.22,
                facecolor=color,
                edgecolor="black",
                zorder=10,
                clip_on=False
            )
        )
        ax.text(
            legend_x + 0.45,
            legend_y - i * 0.35 + 0.11,
            label,
            va="center",
            fontsize=9,
            zorder=10
        )

    # Residual legend
    ax.plot(
        [legend_x, legend_x + 0.3],
        [legend_y - len(legend_items) * 0.35 - 0.15] * 2,
        linestyle="--",
        color="black",
        zorder=10,
        clip_on=False
    )
    ax.text(
        legend_x + 0.45,
        legend_y - len(legend_items) * 0.35 - 0.15,
        "Residual connection",
        va="center",
        fontsize=9,
        zorder=10
    )

    # === Hyperparameters legend ===
    hp_x = legend_x + 5.6
    hp_y = legend_y + 0.4

    ax.text(
        hp_x, hp_y,
        "Hyperparameters",
        fontsize=10,
        weight="bold",
        zorder=10
    )

    hp_text = (
        "B : batch size\n"
        "C₀ : initial number of channels\n"
        "g : channel growth factor\n"
        "L₀ : input sequence length\n"
        "depth : number of blocks\n"
        "block_depth : layers per block\n"
        "Hᵢ : MLP hidden dimensions"
    )

    ax.text(
        hp_x,
        hp_y - 0.3,
        hp_text,
        fontsize=9,
        va="top",
        zorder=10
    )

    plt.tight_layout()
    plt.show()

# ==============================
# EXAMPLE
# ==============================

if __name__ == "__main__":
    visualize_vgg_rnn_linear(
        depth=3,
        block_depth=2,
        initial_kernel_amount="C₀",
        growing_factor="g",
        seq_len="L₀",
        mlp_widths=("H₁", "H₂"),
        residual=True
    )
