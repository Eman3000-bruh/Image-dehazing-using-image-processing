"""
Bilateral filtering and unsharp/Laplacian sharpening.

Strategy
--------
1. **Bilateral filter**: reduces noise while preserving edges by weighting
   neighbours by both spatial proximity *and* intensity similarity.
   This avoids the edge blurring that plagues a standard Gaussian blur.

2. **Sharpening mask**: a standard Laplacian-based kernel applied via
   2-D convolution. It enhances edges by subtracting a scaled version
   of the local second derivative from the original signal.
   The mask used::

       [[ 0, -1,  0],
        [-1,  5, -1],
        [ 0, -1,  0]]

   The centre weight (5) = 1 + 4 × |edge_weight|, which preserves the
   overall image brightness while amplifying high-frequency detail.
"""

import cv2
import numpy as np


def bilateral_filter(
    image: np.ndarray,
    diameter: int = 5,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """
    Apply a bilateral filter for edge-preserving noise reduction.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.
    diameter : int
        Diameter of each pixel neighbourhood. Larger values are slower
        but smooth more. Default: 5.
    sigma_color : float
        Filter sigma in colour space. A larger value means pixels with
        larger colour differences are more strongly blended together.
        Default: 75.
    sigma_space : float
        Filter sigma in coordinate space. A larger value means farther
        pixels influence each other as long as colours are similar.
        Default: 75.

    Returns
    -------
    np.ndarray
        Filtered BGR image.
    """
    return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


# Standard Laplacian-based sharpening kernel
_SHARPEN_KERNEL = np.array(
    [[0, -1, 0],
     [-1, 5, -1],
     [0, -1, 0]],
    dtype=np.float32,
)


def sharpen(image: np.ndarray) -> np.ndarray:
    """
    Apply a Laplacian sharpening kernel to enhance edge detail.

    Uses ``cv2.filter2D`` with ``ddepth=-1`` to preserve the output
    depth (uint8). Pixel values are automatically clamped to [0, 255].

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.

    Returns
    -------
    np.ndarray
        Sharpened BGR image.
    """
    return cv2.filter2D(src=image, ddepth=-1, kernel=_SHARPEN_KERNEL)
