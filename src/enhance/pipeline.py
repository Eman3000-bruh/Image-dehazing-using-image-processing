"""
Full image enhancement pipeline.

Stages (in order)
-----------------
1. Dehazing      — CLAHE on V channel + saturation boost + gamma correction
2. Contrast      — Per-channel linear contrast stretching (+ optional equalisation)
3. Bilateral     — Edge-preserving noise reduction
4. Sharpening    — Laplacian edge enhancement
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contrast import contrast_stretch
from .dehazing import dehaze
from .filtering import bilateral_filter, sharpen


@dataclass
class PipelineConfig:
    """
    All tunable parameters for the enhancement pipeline.

    Attributes
    ----------
    clip_limit : float
        CLAHE clip limit (dehazing stage). Default: 2.0.
    tile_grid_size : int
        CLAHE tile size in pixels (dehazing stage). Default: 8.
    boost_saturation : bool
        Enhance saturation during dehazing. Default: True.
    saturation_scale : float
        Saturation multiplier. Default: 1.5.
    gamma : float
        Gamma correction exponent (>1 darkens). Default: 1.2.
    equalize_channels : str
        Channels to histogram-equalise before contrast stretching
        (e.g. ``"GB"``). Default: ``""`` (none).
    bilateral_diameter : int
        Neighbourhood diameter for bilateral filter. Default: 5.
    bilateral_sigma_color : float
        Bilateral colour sigma. Default: 75.
    bilateral_sigma_space : float
        Bilateral spatial sigma. Default: 75.
    """

    # Dehazing
    clip_limit: float = 2.0
    tile_grid_size: int = 8
    boost_saturation: bool = True
    saturation_scale: float = 1.5
    gamma: float = 1.2

    # Contrast
    equalize_channels: str = ""

    # Bilateral filter
    bilateral_diameter: int = 5
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0


def run_pipeline(
    image: np.ndarray,
    config: PipelineConfig | None = None,
) -> dict[str, np.ndarray]:
    """
    Run the full four-stage enhancement pipeline.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image (as loaded by ``cv2.imread``).
    config : PipelineConfig, optional
        Tuning parameters. If omitted, defaults are used.

    Returns
    -------
    dict[str, np.ndarray]
        Ordered mapping of stage name → output image::

            {
                "original":   <unchanged input>,
                "dehazed":    <after stage 1>,
                "contrasted": <after stage 2>,
                "bilateral":  <after stage 3>,
                "final":      <after stage 4>,
            }
    """
    if config is None:
        config = PipelineConfig()

    dehazed = dehaze(
        image,
        clip_limit=config.clip_limit,
        tile_grid_size=config.tile_grid_size,
        boost_saturation=config.boost_saturation,
        saturation_scale=config.saturation_scale,
        gamma=config.gamma,
    )

    contrasted = contrast_stretch(
        dehazed,
        equalize_channels=config.equalize_channels,
    )

    bilateral = bilateral_filter(
        contrasted,
        diameter=config.bilateral_diameter,
        sigma_color=config.bilateral_sigma_color,
        sigma_space=config.bilateral_sigma_space,
    )

    final = sharpen(bilateral)

    return {
        "original": image,
        "dehazed": dehazed,
        "contrasted": contrasted,
        "bilateral": bilateral,
        "final": final,
    }
