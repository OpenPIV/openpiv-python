"""Diagnostic views and final batch plots for window deformation."""

import matplotlib.pyplot as plt
import numpy as np


def overlay(frame_a, frame_b):
    _, ax = plt.subplots()
    ax.imshow(frame_a, cmap="Reds")
    ax.imshow(frame_b, cmap="Blues", alpha=0.5)
    ax.set_title("Overlaid frames")
    plt.show()


def masked_frames(frame_a, frame_b):
    _, ax = plt.subplots()
    ax.set_title("Masked frames")
    ax.imshow(np.c_[frame_a, frame_b])


def dynamic_masks(frame_a, mask_a, frame_b, mask_b):
    _, axes = plt.subplots(2, 2)
    axes[0, 0].imshow(frame_a)
    axes[0, 1].imshow(mask_a)
    axes[1, 0].imshow(frame_b)
    axes[1, 1].imshow(mask_b)
    axes[0, 0].set_title("Masking")


def input_frames(frame_a, frame_b):
    _, axes = plt.subplots(1, 2)
    axes[0].imshow(frame_a, cmap="gray")
    axes[1].imshow(frame_b, cmap="gray")
    axes[0].set_title("Frame A")
    axes[1].set_title("Frame B")
    plt.show()


def _field(title, x, y, u, v, *, color=None, show=True):
    _, ax = plt.subplots()
    # Use data coordinates so arrows follow the inverted image y-axis.
    if color is None:
        ax.quiver(x, y, u, v, np.hypot(u, v), angles="xy")
    else:
        ax.quiver(x, y, u, v, color=color, angles="xy")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(title)
    if show:
        plt.show()


def first_pass(x, y, u, v):
    _field("First pass", x, y, u, v, show=False)


def masked_grid(x, y, u, v):
    _field("Masked grid", x, y, u, v, show=False)


def validated(x, y, u, v):
    _field("After first pass validation", x, y, u, v, color="r")


def filtered(iteration, x, y, u, v):
    _field(
        f"Pass {iteration}",
        x,
        y,
        u,
        v,
        color="b" if iteration == 1 else "r",
    )


def compare_fields(title, before, after, *, show=False):
    _, ax = plt.subplots()
    ax.quiver(*before, color="b", angles="xy")
    ax.quiver(*after, color="r", angles="xy")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(title)
    if show:
        plt.show()


def difference(title, image, original):
    _, ax = plt.subplots()
    ax.imshow(image - original)
    ax.set_title(title)


def before_validation(u, v):
    _, ax = plt.subplots()
    ax.quiver(u, v, color="b", angles="xy")
    ax.invert_yaxis()
    ax.set_title("Before validation")


def signal_to_noise(s2n):
    _, ax = plt.subplots()
    ax.hist(s2n[np.isfinite(s2n) & (s2n > 0)], 31)
    ax.set_title("Signal-to-noise ratio")
    plt.show()


def deformation(side_x, side_y, ut, vt, frame, frame_def):
    _, ax = plt.subplots()
    ax.quiver(side_x, side_y, ut, vt)
    ax.set_title("Deformation field")
    plt.show()
    difference("Deformed image difference", frame, frame_def)
    plt.show()


def batch_field(path, x, y, u, v, flags, mask, *, scale, save, show):
    """Draw the in-memory field. Only successfully displayed figures stay open."""
    from openpiv.tools import display_vector_field_from_arrays

    fig, ax = plt.subplots()
    displayed = False
    try:
        display_vector_field_from_arrays(
            x, y, u, v, flags, mask, ax=ax, scale=scale, show=False
        )
        if save:
            fig.savefig(path)
        if show:
            plt.show()
            displayed = True
    finally:
        if not displayed:
            plt.close(fig)
