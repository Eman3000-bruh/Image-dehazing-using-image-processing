"""
Per-channel contrast stretching with optional histogram equalisation.

Strategy
--------
Split the image into B, G, R channels. For each channel independently,
linearly remap the observed intensity range [min, max] to the full [0, 255]
range. Optionally apply full histogram equalisation to selected channels
before stretching to further redistribute intensity.
"""

from __future__ import annotations

import cv2
import numpy as np


def _stretch_channel(channel: np.ndarray) -> np.ndarray:
    """
    Linearly stretch a single-channel array to [0, 255].

    Formula::

        out = (in - min) / (max - min) * 255

    If ``min == max`` (flat channel), the channel is returned unchanged.
    """
    lo = int(channel.min())
    hi = int(channel.max())
    if hi == lo:
        return channel
    return np.clip(
        ((channel.astype(np.float32) - lo) / (hi - lo) * 255),
        0,
        255,
    ).astype(np.uint8)


def contrast_stretch(
    image: np.ndarray,
    equalize_channels: str = "",
) -> np.ndarray:
    """
    Apply contrast stretching to all BGR channels independently.

    Optionally apply histogram equalisation to specific channels before
    stretching, which further redistributes the intensity distribution.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.
    equalize_channels : str
        Any combination of ``'B'``, ``'G'``, ``'R'`` (case-insensitive).
        Named channels receive full histogram equalisation before linear
        stretching. E.g. ``"GB"`` equalises green and blue. Default: ``""``
        (no equalisation, pure linear stretch only).

    Returns
    -------
    np.ndarray
        Contrast-stretched BGR image (uint8).

    Examples
    --------
    >>> out = contrast_stretch(img)                 # linear stretch only
    >>> out = contrast_stretch(img, "GB")           # equalise G+B first
    >>> out = contrast_stretch(img, "RGB")          # equalise all channels
    """
    equalize_channels = equalize_channels.upper()

    b, g, r = cv2.split(image)

    if "B" in equalize_channels:
        b = cv2.equalizeHist(b)
    if "G" in equalize_channels:
        g = cv2.equalizeHist(g)
    if "R" in equalize_channels:
        r = cv2.equalizeHist(r)

    b = _stretch_channel(b)
    g = _stretch_channel(g)
    r = _stretch_channel(r)

    return cv2.merge((b, g, r))
