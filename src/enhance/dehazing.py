"""
Dehazing via Adaptive Histogram Equalization and Gamma Correction.

Strategy
--------
1. Convert BGR → HSV to isolate brightness (V channel) from colour.
2. Apply CLAHE to V: redistributes intensity so over-bright (hazy white)
   regions are suppressed while darker detail is lifted.
3. Optionally boost saturation (S channel) to counteract the colour
   washout typical of haze or underwater scenes.
4. Convert back to BGR, then apply gamma correction to partially darken
   the image and recover contrast headroom lost in step 2.
"""

import cv2
import numpy as np


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
    boost_saturation: bool = True,
    saturation_scale: float = 1.5,
) -> np.ndarray:
    """
    Remove haze by applying CLAHE to the V channel in HSV space.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.
    clip_limit : float
        CLAHE contrast limit. Higher values allow more contrast amplification
        but risk noise enhancement. Default 2.0 is a safe starting point.
    tile_grid_size : int
        CLAHE operates on non-overlapping tiles of this size (pixels).
        Smaller tiles apply more localised equalisation. Default: 8.
    boost_saturation : bool
        Whether to scale up the S channel to restore vivid colour after
        haze removal. Default: True.
    saturation_scale : float
        Multiplicative factor applied to the S channel when
        ``boost_saturation`` is True. Default: 1.5.

    Returns
    -------
    np.ndarray
        Dehazed BGR image (same dtype and shape as input).
    """
    image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    h_channel, s_channel, v_channel = cv2.split(image_hsv)

    # --- V channel: CLAHE ---
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_grid_size, tile_grid_size),
    )
    v_eq = clahe.apply(v_channel)

    # --- S channel: optional saturation boost ---
    if boost_saturation:
        s_channel = cv2.addWeighted(
            s_channel, saturation_scale, np.zeros_like(s_channel), 0, 0
        )

    merged = cv2.merge([h_channel, s_channel, v_eq])
    return cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)


def apply_gamma_correction(image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """
    Apply gamma correction via a lookup table (LUT).

    Values > 1.0 darken the image; values < 1.0 brighten it. A gamma of
    ~1.2 is used here to recover contrast after CLAHE lifting.

    The LUT maps each possible intensity value ``i`` (0–255) to::

        output = round((i / 255) ^ gamma × 255)

    ``cv2.LUT`` applies this mapping to every pixel in O(1) per pixel.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.
    gamma : float
        Gamma exponent. Default: 1.2 (slight darkening).

    Returns
    -------
    np.ndarray
        Gamma-corrected BGR image.
    """
    lut = np.array(
        [np.round((i / 255.0) ** gamma * 255.0) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, lut)


def dehaze(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
    boost_saturation: bool = True,
    saturation_scale: float = 1.5,
    gamma: float = 1.2,
) -> np.ndarray:
    """
    Full dehazing step: CLAHE → optional saturation boost → gamma correction.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.
    clip_limit : float
        CLAHE clip limit. Default: 2.0.
    tile_grid_size : int
        CLAHE tile size in pixels. Default: 8.
    boost_saturation : bool
        Enhance S channel. Default: True.
    saturation_scale : float
        S-channel scale factor. Default: 1.5.
    gamma : float
        Gamma correction exponent. Default: 1.2.

    Returns
    -------
    np.ndarray
        Dehazed BGR image.
    """
    dehazed = apply_clahe(
        image,
        clip_limit=clip_limit,
        tile_grid_size=tile_grid_size,
        boost_saturation=boost_saturation,
        saturation_scale=saturation_scale,
    )
    return apply_gamma_correction(dehazed, gamma=gamma)
