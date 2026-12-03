#!/usr/bin/env python3
"""
Interactive visualization of H_1, H_2, and R from the RAL paper.

Source:
    Welde, Paulos, and Kumar,
    "Dynamically Feasible Task Space Planning
    for Underactuated Aerial Manipulators"

    Section III-A, equations (13)-(15).

Notation:
    s               Unit thrust direction in world coordinates.
    psi             Remaining spin angle relative to H_2(s).
    H_1(psi)        Rotation about e_3.
    H_2(s)          Reference attitude satisfying H_2(s)e_3 = s.
    R               H_2(s)H_1(psi).

Plotting parameters:
    alpha           Inclination of s away from +e_3.
    beta            Azimuth of s around world e_3.

Geometry functions use radians.
Sliders display degrees.

Run:
    python3 ral_h1_h2.py
"""

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.widgets import Button, Slider


# ============================================================
# 1. Dark-mode colors
# ============================================================

DARK = {
    "background": "#141820",
    "text": "#E7EDF5",
    "muted": "#AAB6C7",
    "sphere": "#505C70",
    "world": "#8A98AE",
    "track": "#343E50",
    "accent": "#82B1FF",
    "button": "#293446",
    "button_hover": "#3A4A63",
}

# Brighter colors that remain visible against the dark background.
AXIS_COLORS = (
    "#FF7B86",  # Column 1: red
    "#73D9A5",  # Column 2: green
    "#82B1FF",  # Column 3: blue
)


def configure_dark_theme():
    """Apply the dark palette before creating figures or widgets."""
    plt.style.use("dark_background")

    plt.rcParams.update({
        "figure.facecolor": DARK["background"],
        "axes.facecolor": DARK["background"],

        "savefig.facecolor": DARK["background"],
        "savefig.edgecolor": DARK["background"],

        "text.color": DARK["text"],
        "axes.labelcolor": DARK["text"],
        "axes.titlecolor": DARK["text"],
        "axes.edgecolor": DARK["world"],

        "xtick.color": DARK["muted"],
        "ytick.color": DARK["muted"],
        "grid.color": DARK["sphere"],

        "legend.labelcolor": DARK["text"],
    })


# ============================================================
# 2. Standard basis vectors
# ============================================================

# R @ e_i gives the i-th body axis in world coordinates.
e1, e2, e3 = np.eye(3)


# ============================================================
# 3. Geometry from the RAL paper
# ============================================================

def H1(psi):
    """
    Equation (13): rotation about e_3.

        H_1(psi)e_3 = e_3

    psi is in radians.
    """
    c = np.cos(psi)
    sn = np.sin(psi)

    return np.array([
        [c,   -sn,  0.0],
        [sn,    c,  0.0],
        [0.0, 0.0,  1.0],
    ])


def H2(s):
    """
    Equation (14): reference attitude with third column s.

        H_2(s)e_3 = s

    Domain:
        s is a unit vector, excluding s = -e_3.
    """
    s = np.asarray(s, dtype=float)

    if s.shape != (3,) or not np.all(np.isfinite(s)):
        raise ValueError(
            "s must be a finite vector with shape (3,)."
        )

    if not np.isclose(s @ s, 1.0, rtol=0.0, atol=1e-10):
        raise ValueError(
            "s must have unit length: s.T @ s = 1."
        )

    s1, s2, s3 = s
    d = 1.0 + s3

    if d <= 1e-12:
        raise ValueError(
            "s is at or numerically too close to -e_3; "
            "H_2 is singular."
        )

    return np.array([
        [
            1.0 - s1 * s1 / d,
            -s1 * s2 / d,
            s1,
        ],
        [
            -s1 * s2 / d,
            1.0 - s2 * s2 / d,
            s2,
        ],
        [
            -s1,
            -s2,
            s3,
        ],
    ])


def sigma_p(s, psi):
    """
    Equation (15):

        R = sigma_p(s; psi) = H_2(s)H_1(psi)

    Therefore:
        R e_3 = s
    """
    return H2(s) @ H1(psi)


def thrust_direction(alpha, beta):
    """
    Generate the unit vector s using spherical coordinates.

    alpha:
        Inclination from +e_3, in radians.

    beta:
        Azimuth around world e_3, in radians.

    These are plotting parameters, not the paper's arm joint angles.
    """
    return np.array([
        np.sin(alpha) * np.cos(beta),
        np.sin(alpha) * np.sin(beta),
        np.cos(alpha),
    ])


# ============================================================
# 4. Drawing functions
# ============================================================

def draw_frame(ax, Q, labels, title):
    """
    Draw the columns of Q as three arrows from one origin.

        Column 1 = Q e_1
        Column 2 = Q e_2
        Column 3 = Q e_3
    """
    # Preserve the camera orientation when a slider changes.
    elev = ax.elev
    azim = ax.azim

    ax.clear()

    # Reapply the background after clearing the axes.
    ax.set_facecolor(DARK["background"])

    ax.set_proj_type("ortho")
    ax.set_box_aspect((1, 1, 1))

    ax.set(
        xlim=(-1.45, 1.45),
        ylim=(-1.45, 1.45),
        zlim=(-1.45, 1.45),
    )

    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    ax.set_title(
        title,
        fontsize=13,
        pad=8,
        color=DARK["text"],
    )

    # --------------------------------------------------------
    # Great circles representing the unit sphere.
    # --------------------------------------------------------

    t = np.linspace(0.0, 2.0 * np.pi, 100)

    for normal_axis in range(3):
        circle = np.zeros((3, len(t)))

        circle[(normal_axis + 1) % 3] = np.cos(t)
        circle[(normal_axis + 2) % 3] = np.sin(t)

        ax.plot(
            *circle,
            color=DARK["sphere"],
            linewidth=0.7,
            alpha=0.65,
        )

    # --------------------------------------------------------
    # Fixed world reference axes.
    # --------------------------------------------------------

    for i, ei in enumerate((e1, e2, e3)):
        ends = np.outer(ei, [-1.12, 1.15])

        ax.plot(
            *ends,
            color=DARK["world"],
            linewidth=0.9,
            linestyle="--",
            alpha=0.65,
        )

        # Avoid duplicate labels for coincident axes.
        coincident = any(
            np.allclose(Q[:, j], ei, atol=1e-8)
            for j in range(3)
        )

        if not coincident:
            ax.text(
                *(1.26 * ei),
                rf"$e_{i + 1}$",
                color=DARK["muted"],
                fontsize=10,
            )

    # --------------------------------------------------------
    # Rotated coordinate frame.
    # --------------------------------------------------------

    for i in range(3):
        vector = Q[:, i]

        ax.quiver(
            0.0,
            0.0,
            0.0,
            *vector,
            color=AXIS_COLORS[i],
            linewidth=2.5,
            arrow_length_ratio=0.13,
        )

        ax.text(
            *(1.10 * vector),
            labels[i],
            color=AXIS_COLORS[i],
            fontsize=10,
            ha="center",
            va="center",
        )

    # Common origin.
    ax.scatter(
        [0.0],
        [0.0],
        [0.0],
        color=DARK["text"],
        s=12,
        depthshade=False,
    )


def matrix_string(Q):
    """Format the numerical matrix without negative zeros."""
    Q = np.where(np.abs(Q) < 0.0005, 0.0, Q)

    return "\n".join(
        "[" + " ".join(f"{value:7.3f}" for value in row) + "]"
        for row in Q
    )


# ============================================================
# 5. Interactive figure
# ============================================================

def create_explorer():
    """Create the plots, numerical matrices, and sliders."""
    configure_dark_theme()

    fig = plt.figure(figsize=(14, 9))

    fig.canvas.manager.set_window_title(
        "RAL: H1, H2, and the thrust direction"
    )

    fig.subplots_adjust(
        left=0.015,
        right=0.985,
        top=0.85,
        bottom=0.38,
        wspace=0.06,
    )

    fig.suptitle(
        r"Attitude from thrust direction and spin: "
        r"$R=H_2(s)H_1(\psi)$",
        fontsize=17,
        y=0.965,
    )

    fig.text(
        0.5,
        0.92,
        "Welde, Paulos & Kumar | "
        "Section III-A, equations (13)-(15)",
        ha="center",
        fontsize=10,
        color=DARK["muted"],
    )

    # --------------------------------------------------------
    # Three 3D panels.
    # --------------------------------------------------------

    axes = [
        fig.add_subplot(1, 3, i + 1, projection="3d")
        for i in range(3)
    ]

    for ax in axes:
        ax.view_init(elev=24, azim=-58)

    titles = [
        r"$H_1(\psi)$  |  Eq. (13)",
        r"$H_2(s)$  |  Eq. (14)",
        (
            r"$R=\sigma_p(s;\psi)=H_2(s)H_1(\psi)$"
            "\nEq. (15)"
        ),
    ]

    labels = [
        [
            r"$H_1 e_1$",
            r"$H_1 e_2$",
            r"$H_1 e_3=e_3$",
        ],
        [
            r"$H_2 e_1$",
            r"$H_2 e_2$",
            r"$H_2 e_3=s$",
        ],
        [
            r"$R e_1$",
            r"$R e_2$",
            r"$R e_3=s$",
        ],
    ]

    # Numerical matrix beneath each plot.
    matrix_texts = [
        fig.text(
            (i + 0.5) / 3.0,
            0.37,
            "",
            ha="center",
            va="top",
            fontfamily="monospace",
            fontsize=10,
        )
        for i in range(3)
    ]

    status = fig.text(
        0.5,
        0.275,
        "",
        ha="center",
        fontsize=11,
    )

    checks = fig.text(
        0.5,
        0.245,
        "",
        ha="center",
        fontsize=9,
        color=DARK["muted"],
    )

    # --------------------------------------------------------
    # Legend.
    # --------------------------------------------------------

    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            lw=2.5,
            label=f"Column {i + 1}",
        )
        for i, color in enumerate(AXIS_COLORS)
    ]

    handles.append(
        Line2D(
            [0],
            [0],
            color=DARK["world"],
            ls="--",
            label="World axes",
        )
    )

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.43),
        ncol=4,
        frameon=False,
        fontsize=9,
    )

    # --------------------------------------------------------
    # Sliders.
    #
    # alpha stops at 179 degrees because H_2 excludes s=-e_3.
    # --------------------------------------------------------

    initial = {
        "alpha": 45.0,
        "beta": 30.0,
        "psi": 30.0,
    }

    specifications = [
        (
            "alpha",
            r"Inclination $\alpha$",
            0.0,
            179.0,
            0.175,
        ),
        (
            "beta",
            r"Azimuth $\beta$",
            -180.0,
            180.0,
            0.125,
        ),
        (
            "psi",
            r"Spin $\psi$",
            -180.0,
            180.0,
            0.075,
        ),
    ]

    sliders = {}

    for name, label, low, high, y in specifications:
        slider_ax = fig.add_axes([
            0.22,
            y,
            0.57,
            0.025,
        ])

        sliders[name] = Slider(
            ax=slider_ax,
            label=label,
            valmin=low,
            valmax=high,
            valinit=initial[name],
            valstep=1.0,
            valfmt="%0.0f deg",

            # Explicit dark-mode widget colors.
            color=DARK["accent"],
            track_color=DARK["track"],
            initcolor="none",
            handle_style={
                "facecolor": DARK["text"],
                "edgecolor": DARK["accent"],
                "size": 8,
            },
        )

        sliders[name].label.set_color(DARK["text"])
        sliders[name].valtext.set_color(DARK["text"])

    # --------------------------------------------------------
    # Update callback.
    # --------------------------------------------------------

    def update(_=None):
        # Convert slider values from degrees to radians.
        alpha, beta, psi = np.deg2rad([
            sliders[name].val
            for name in ("alpha", "beta", "psi")
        ])

        s = thrust_direction(alpha, beta)

        Q1 = H1(psi)
        Q2 = H2(s)
        R = sigma_p(s, psi)

        for ax, Q, label, title, text in zip(
            axes,
            (Q1, Q2, R),
            labels,
            titles,
            matrix_texts,
        ):
            draw_frame(
                ax=ax,
                Q=Q,
                labels=label,
                title=title,
            )

            text.set_text(matrix_string(Q))

        status.set_text(
            r"$s=$ "
            + np.array2string(
                s,
                precision=3,
                suppress_small=True,
            )
            + r"     $H_2(s)e_3=R e_3=s$"
        )

        thrust_error = np.linalg.norm(R @ e3 - s)

        orthogonality_error = np.linalg.norm(
            R.T @ R - np.eye(3)
        )

        determinant = np.linalg.det(R)

        checks.set_text(
            f"||R e3 - s|| = {thrust_error:.1e}     "
            f"||R.T R - I|| = {orthogonality_error:.1e}     "
            f"det(R) = {determinant:.6f}"
        )

        fig.canvas.draw_idle()

    for slider in sliders.values():
        slider.on_changed(update)

    # --------------------------------------------------------
    # Dark-mode Reset button.
    # --------------------------------------------------------

    reset_ax = fig.add_axes([
        0.865,
        0.075,
        0.09,
        0.04,
    ])

    reset = Button(
        reset_ax,
        "Reset",
        color=DARK["button"],
        hovercolor=DARK["button_hover"],
    )

    reset.label.set_color(DARK["text"])

    for spine in reset.ax.spines.values():
        spine.set_edgecolor(DARK["track"])

    def reset_sliders(event):
        for slider in sliders.values():
            slider.reset()

    reset.on_clicked(reset_sliders)

    # --------------------------------------------------------
    # Instructions.
    # --------------------------------------------------------

    fig.text(
        0.5,
        0.028,
        "Fix alpha and beta, then vary psi: "
        "the third axis stays at s. "
        "Drag a 3D panel to rotate the view.",
        ha="center",
        fontsize=10,
    )

    update()

    return fig, sliders, reset


# ============================================================
# 6. Run
# ============================================================

def main():
    # Retain widget references until the window closes.
    fig, sliders, reset = create_explorer()

    plt.show()


if __name__ == "__main__":
    main()
