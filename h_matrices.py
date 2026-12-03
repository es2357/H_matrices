#!/usr/bin/env python3
"""
Explore H_1, H_2, and R using the notation of the RAL paper.

Source:
    Welde, Paulos, and Kumar,
    "Dynamically Feasible Task Space Planning
    for Underactuated Aerial Manipulators"

    Section III-A, equations (13)-(15).

    https://geodesic.mae.cornell.edu/files/RAL_2021_Preprint.pdf

Paper notation:
    s in S^2:
        Unit thrust direction, expressed in the world frame.

    psi in S^1:
        Remaining spin angle, relative to the reference attitude H_2(s).

    H_1(psi):
        Rotation about e_3.                         [Equation 13]

    H_2(s):
        Reference rotation satisfying H_2(s)e_3=s. [Equation 14]

    R = sigma_p(s; psi) = H_2(s)H_1(psi).           [Equation 15]

    p(R) = R e_3 = s:
        Projection from the full attitude to the thrust direction.

Additional plotting parameters:
    alpha:
        Inclination of s away from +e_3.

    beta:
        Azimuth of s around world e_3.

    alpha and beta are only visualization parameters.
    They are not the manipulator joint angles theta in the paper.

Important:
    - All geometry functions use radians.
    - The sliders display degrees.
    - psi is a local spin coordinate, not generally Euler yaw.
    - H_2 is undefined at s = -e_3.
    - This script visualizes geometry; it does not simulate dynamics.

Dependencies:
    NumPy
    Matplotlib >= 3.3, with a desktop GUI backend
"""

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.widgets import Button, Slider


# ============================================================
# 1. Standard basis vectors
# ============================================================

# R @ e_i gives the i-th body axis expressed in world coordinates.
e1, e2, e3 = np.eye(3)

# Colors correspond to the columns of each rotation matrix.
AXIS_COLORS = (
    "#C43B45",  # Column 1: red
    "#24834E",  # Column 2: green
    "#2866BC",  # Column 3: blue
)


# ============================================================
# 2. Geometry from the RAL paper
# ============================================================

def H1(psi):
    """
    Equation (13).

    Rotation about e_3:

        H_1(psi)e_3 = e_3

    Parameters
    ----------
    psi : float
        Rotation angle in radians.

    Returns
    -------
    ndarray, shape (3, 3)
        Rotation matrix H_1(psi).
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
    Equation (14).

    A reference attitude whose third column is s:

        H_2(s)e_3 = s

    The domain is:

        s in S^2 excluding the point -e_3.

    Parameters
    ----------
    s : array-like, shape (3,)
        Unit thrust direction in world coordinates.

    Returns
    -------
    ndarray, shape (3, 3)
        Rotation matrix H_2(s).

    Notes
    -----
    The denominator 1 + s_3 vanishes at s = -e_3.
    We reject that input rather than hiding the singularity.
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
    Equation (15).

        R = sigma_p(s; psi) = H_2(s)H_1(psi)

    The multiplication order matters.

    For every allowed s and every psi:

        R e_3
        = H_2(s)H_1(psi)e_3
        = H_2(s)e_3
        = s
    """
    return H2(s) @ H1(psi)


def thrust_direction(alpha, beta):
    """
    Generate a unit direction s using spherical coordinates.

        s = [
            sin(alpha) cos(beta),
            sin(alpha) sin(beta),
            cos(alpha)
        ]

    Parameters
    ----------
    alpha : float
        Inclination from +e_3, in radians.

    beta : float
        Azimuth around world e_3, in radians.
        Measured from +e_1 toward +e_2.

    Returns
    -------
    ndarray, shape (3,)
        Unit thrust direction s.
    """
    return np.array([
        np.sin(alpha) * np.cos(beta),
        np.sin(alpha) * np.sin(beta),
        np.cos(alpha),
    ])


# ============================================================
# 3. Drawing functions
# ============================================================

def draw_frame(ax, Q, labels, title):
    """
    Draw the columns of rotation matrix Q as three arrows.

    Every arrow starts at the same origin.

        Column 1 = Q e_1
        Column 2 = Q e_2
        Column 3 = Q e_3

    Preserve the camera orientation when a slider changes.
    """
    elev = ax.elev
    azim = ax.azim

    ax.clear()

    # Orthographic projection and equal coordinate scales.
    ax.set_proj_type("ortho")
    ax.set_box_aspect((1, 1, 1))

    ax.set(
        xlim=(-1.45, 1.45),
        ylim=(-1.45, 1.45),
        zlim=(-1.45, 1.45),
    )

    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=13, pad=8)

    # --------------------------------------------------------
    # Draw three great circles to suggest the unit sphere.
    # --------------------------------------------------------

    t = np.linspace(0.0, 2.0 * np.pi, 100)

    for normal_axis in range(3):
        circle = np.zeros((3, len(t)))

        circle[(normal_axis + 1) % 3] = np.cos(t)
        circle[(normal_axis + 2) % 3] = np.sin(t)

        ax.plot(
            *circle,
            color="0.78",
            linewidth=0.7,
            alpha=0.65,
        )

    # --------------------------------------------------------
    # Draw the fixed world reference axes.
    # --------------------------------------------------------

    for i, ei in enumerate((e1, e2, e3)):
        ends = np.outer(ei, [-1.12, 1.15])

        ax.plot(
            *ends,
            color="0.58",
            linewidth=0.9,
            linestyle="--",
            alpha=0.65,
        )

        # Avoid duplicate labels when a rotated axis coincides
        # with one of the world axes.
        coincident = any(
            np.allclose(Q[:, j], ei, atol=1e-8)
            for j in range(3)
        )

        if not coincident:
            ax.text(
                *(1.26 * ei),
                rf"$e_{i + 1}$",
                color="0.42",
                fontsize=10,
            )

    # --------------------------------------------------------
    # Draw the rotated frame: the COLUMNS of Q.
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

    # Common origin of the three arrows.
    ax.scatter(
        [0.0],
        [0.0],
        [0.0],
        color="0.2",
        s=12,
        depthshade=False,
    )


def matrix_string(Q):
    """
    Format a matrix as three readable rows.

    Suppress negative zeros caused by floating-point rounding.
    """
    Q = np.where(np.abs(Q) < 0.0005, 0.0, Q)

    return "\n".join(
        "[" + " ".join(f"{value:7.3f}" for value in row) + "]"
        for row in Q
    )


# ============================================================
# 4. Interactive figure
# ============================================================

def create_explorer():
    """
    Create the three plots, matrix displays, and sliders.

    Return widget references so they remain alive.
    """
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
        color="0.35",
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

    # Numerical matrix underneath each panel.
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

    # Display the current thrust direction.
    status = fig.text(
        0.5,
        0.275,
        "",
        ha="center",
        fontsize=11,
    )

    # Display numerical checks of the rotation identities.
    checks = fig.text(
        0.5,
        0.245,
        "",
        ha="center",
        fontsize=9,
        color="0.35",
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
            color="0.58",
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
    # The sliders use degrees.
    # Convert their values to radians before evaluating H1/H2.
    #
    # alpha stops at 179 degrees because H2 excludes s=-e3.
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
        )

    # --------------------------------------------------------
    # Update the figure whenever a slider changes.
    # --------------------------------------------------------

    def update(_=None):
        # Read slider values and convert degrees to radians.
        alpha, beta, psi = np.deg2rad([
            sliders[name].val
            for name in ("alpha", "beta", "psi")
        ])

        # Unit thrust direction.
        s = thrust_direction(alpha, beta)

        # Matrices from the paper.
        Q1 = H1(psi)
        Q2 = H2(s)
        R = sigma_p(s, psi)

        # Redraw each frame and update its numerical matrix.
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

        # Show the current s and the identity relating it to R.
        status.set_text(
            r"$s=$ "
            + np.array2string(
                s,
                precision=3,
                suppress_small=True,
            )
            + r"     $H_2(s)e_3=R e_3=s$"
        )

        # These quantities should remain close to zero/one.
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
    # Reset button.
    # --------------------------------------------------------

    reset_ax = fig.add_axes([
        0.865,
        0.075,
        0.09,
        0.04,
    ])

    reset = Button(reset_ax, "Reset")

    def reset_sliders(event):
        for slider in sliders.values():
            slider.reset()

    reset.on_clicked(reset_sliders)

    # --------------------------------------------------------
    # Short instruction below the sliders.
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

    # Draw the initial configuration.
    update()

    return fig, sliders, reset


# ============================================================
# 5. Run the application
# ============================================================

def main():
    # Retain widget references until the window closes.
    fig, sliders, reset = create_explorer()

    plt.show()


if __name__ == "__main__":
    main()