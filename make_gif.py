#!/usr/bin/env python3
"""
Render the dark_h_matrices explorer as an animated GIF.

The sliders are moved programmatically:
    1. psi sweeps a full turn   (third axis stays fixed at s)
    2. beta sweeps a full turn  (s circles around e_3)
    3. alpha tilts down and back

Run:
    python3 make_gif.py                 # writes h_matrices.gif
    python3 make_gif.py out.gif --fps 15 --dpi 60
"""

import argparse

import matplotlib

matplotlib.use("Agg")  # Render off-screen; no window needed.

import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from dark_h_matrices import create_explorer


def wrap_deg(x):
    """Wrap angles to [-180, 180) so they stay inside the slider ranges."""
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def build_keyframes(steps):
    """Return a list of (alpha, beta, psi) tuples in degrees."""
    alpha0, beta0, psi0 = 45.0, 30.0, 30.0
    t = np.linspace(0.0, 1.0, steps, endpoint=False)

    # Smooth ease-in/out so the sweeps don't start and stop abruptly.
    ease = 0.5 - 0.5 * np.cos(np.pi * t)

    frames = []

    # 1. Spin psi through 360 degrees.
    for p in wrap_deg(psi0 + 360.0 * ease):
        frames.append((alpha0, beta0, p))

    # 2. Rotate the thrust direction around e_3.
    for b in wrap_deg(beta0 + 360.0 * ease):
        frames.append((alpha0, b, psi0))

    # 3. Tilt s from 45 to 120 degrees and back.
    for a in alpha0 + 75.0 * np.sin(np.pi * t):
        frames.append((a, beta0, psi0))

    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("output", nargs="?", default="h_matrices.gif")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--dpi", type=int, default=70)
    parser.add_argument(
        "--steps", type=int, default=60,
        help="frames per sweep (3 sweeps total)",
    )
    args = parser.parse_args()

    fig, sliders, _reset = create_explorer()
    keyframes = build_keyframes(args.steps)

    def set_frame(i):
        alpha, beta, psi = keyframes[i]
        # Setting a slider fires the explorer's own update() callback.
        # The slider step is 1 degree, so round to keep values in sync.
        sliders["alpha"].set_val(round(float(alpha)))
        sliders["beta"].set_val(round(float(beta)))
        sliders["psi"].set_val(round(float(psi)))
        return []

    anim = FuncAnimation(
        fig, set_frame, frames=len(keyframes), blit=False,
    )

    print(f"Rendering {len(keyframes)} frames to {args.output} ...")
    anim.save(args.output, writer=PillowWriter(fps=args.fps), dpi=args.dpi)
    print("Done.")


if __name__ == "__main__":
    main()
