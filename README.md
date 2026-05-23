# Haze & Underwater Image Enhancement

A classical computer vision pipeline for enhancing hazy or underwater images — no deep learning required. Built as a Signal and Image Processing (SIP) mini-project.

**Authors:** Himanish Goel (I028) · Divya Athalye (I027)  
**Course:** Signal and Image Processing, NMIMS MPSTME

---

## The Problem

Hazy and underwater images share the same core degradation: a medium (atmospheric particles or water) scatters light before it reaches the camera, causing:

- **Washed-out intensity** — bright regions dominate and dark detail is lost
- **Colour distortion** — saturation drops, hues shift (especially reds in underwater)
- **Reduced contrast** — the full dynamic range of the sensor is unused
- **Edge softness** — fine detail is blurred by the scattering medium

The pipeline targets each of these problems in sequence.

---

## Pipeline

```
Input Image
    │
    ▼
┌─────────────────────────────────────────────┐
│ Stage 1 · Dehazing                          │
│  • Convert BGR → HSV                        │
│  • CLAHE on V channel (adaptive hist. eq.)  │
│  • Optional saturation boost on S channel   │
│  • Gamma correction (re-darkens the image)  │
└───────────────────┬─────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ Stage 2 · Contrast Stretching               │
│  • Split into B, G, R channels              │
│  • Optional per-channel histogram eq.       │
│  • Linear remap: [min, max] → [0, 255]      │
│  • Merge channels                           │
└───────────────────┬─────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ Stage 3 · Bilateral Filtering               │
│  • Edge-preserving noise reduction          │
│  • Weighted by spatial + colour distance    │
└───────────────────┬─────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ Stage 4 · Sharpening                        │
│  • Laplacian-based 3×3 kernel               │
│  • Restores edges softened by filtering     │
└───────────────────┬─────────────────────────┘
                    ▼
            Enhanced Image
```

### Why this order?

- **CLAHE first** — brings the intensity distribution into a workable range before any other operation. Doing contrast stretching on a hazy image directly often just amplifies the haze.
- **Contrast stretching second** — once haze is removed, we maximise the dynamic range per channel.
- **Bilateral filter third** — smooths out noise that was amplified by the previous two steps, without destroying the edges we just sharpened.
- **Sharpening last** — recovers any edge softness introduced by the bilateral filter.

---

## Installation

```bash
git clone https://github.com/your-username/haze-enhancement.git
cd haze-enhancement
pip install -r requirements.txt
```

Requirements: Python 3.9+, OpenCV, NumPy, Matplotlib.

---

## Usage

### Command line

```bash
# Basic — enhance and save
python enhance.py input.jpg --output result.jpg

# Show all intermediate stages in a window
python enhance.py input.jpg --show-stages

# Tune parameters
python enhance.py input.jpg \
    --clip-limit 3.0 \
    --gamma 1.4 \
    --equalize GB \
    --output result.jpg

# Save every intermediate stage as a separate file
python enhance.py input.jpg --output result.jpg --save-stages
```

**All options:**

| Flag | Default | Description |
|---|---|---|
| `--clip-limit` | `2.0` | CLAHE contrast clip limit |
| `--tile-grid-size` | `8` | CLAHE tile size (pixels) |
| `--no-saturation` | off | Disable saturation boost |
| `--saturation-scale` | `1.5` | Saturation multiplier |
| `--gamma` | `1.2` | Gamma correction (>1 darkens) |
| `--equalize` | `""` | Channels to histogram-equalise, e.g. `GB` |
| `--bilateral-diameter` | `5` | Bilateral filter neighbourhood |
| `--sigma-color` | `75.0` | Bilateral colour sigma |
| `--sigma-space` | `75.0` | Bilateral spatial sigma |
| `--show-stages` | off | Display all stages in matplotlib |
| `--save-stages` | off | Save each stage as a separate file |

### Python API

```python
import cv2
from src.enhance import PipelineConfig, run_pipeline, show_pipeline

image = cv2.imread("input.jpg")

config = PipelineConfig(
    clip_limit=2.0,
    tile_grid_size=8,
    boost_saturation=True,
    gamma=1.2,
    equalize_channels="",
)

stages = run_pipeline(image, config)
# stages is an ordered dict: original → dehazed → contrasted → bilateral → final

import matplotlib.pyplot as plt
show_pipeline(stages)
plt.show()

cv2.imwrite("result.jpg", stages["final"])
```

You can also run individual stages independently:

```python
from src.enhance import dehaze, contrast_stretch, bilateral_filter, sharpen

out = dehaze(image, clip_limit=3.0, gamma=1.3)
out = contrast_stretch(out, equalize_channels="G")
out = bilateral_filter(out, diameter=9, sigma_color=100, sigma_space=100)
out = sharpen(out)
```

### Notebook

Open `notebooks/demo.ipynb` for a guided, step-by-step walkthrough with visualisations of each stage.

---

## Project Structure

```
haze-enhancement/
├── enhance.py                  # CLI entry point
├── requirements.txt
│
├── src/enhance/
│   ├── __init__.py             # Public API
│   ├── pipeline.py             # PipelineConfig + run_pipeline()
│   ├── dehazing.py             # CLAHE + gamma correction
│   ├── contrast.py             # Contrast stretching
│   ├── filtering.py            # Bilateral filter + sharpening
│   └── utils.py                # Visualisation helpers
│
├── notebooks/
│   └── demo.ipynb              # Step-by-step walkthrough
│
└── samples/
    └── README.md               # Where to get test images
```

---

## Technical Details

### Stage 1 — CLAHE (Contrast-Limited Adaptive Histogram Equalisation)

Standard histogram equalisation computes a single global mapping for the entire image, which over-amplifies haze in brighter regions. CLAHE divides the image into tiles (default 8×8 pixels) and equalises each tile independently, then bilinearly interpolates between tile boundaries to avoid block artefacts.

The **clip limit** caps the histogram height before redistribution, preventing excessive amplification of noise in uniform regions.

Operating on the **V channel in HSV space** instead of directly on BGR separates brightness manipulation from colour, so hue and saturation are not distorted by the equalisation.

### Stage 2 — Linear Contrast Stretching

After CLAHE, the intensity range per channel may still not span [0, 255] due to the clip limit. Linear stretching remaps the observed range [min, max] to the full [0, 255]:

```
out = (in - min) / (max - min) × 255
```

Applied independently to B, G, R to correct per-channel imbalances without affecting their relationship.

### Stage 3 — Bilateral Filter

A bilateral filter is a non-linear filter that computes a weighted average of neighbouring pixels. Unlike a Gaussian blur, the weights depend on both:

- **Spatial distance** (σ_space) — farther pixels contribute less
- **Intensity similarity** (σ_color) — pixels with very different intensities contribute much less

This means edges (which represent large intensity jumps) are preserved while noise (small random fluctuations) is smoothed out.

### Stage 4 — Laplacian Sharpening

The sharpening kernel used is:

```
[[ 0, -1,  0],
 [-1,  5, -1],
 [ 0, -1,  0]]
```

This approximates: `output = original + (original - Laplacian)`, i.e. the original image with its high-frequency components amplified. The centre weight 5 = 1 + 4×1 ensures brightness is preserved (the kernel sums to 1).

---

## Limitations & Future Work

- **No transmission map estimation** — the pipeline is heuristic rather than physics-based. Methods like Dark Channel Prior model the haze formation more rigorously and can recover depth information.
- **Fixed sharpening kernel** — an unsharp mask with a tunable radius and amount would give more control.
- **No evaluation metric** — comparing against ground-truth clear images using PSNR/SSIM would allow quantitative tuning of parameters.
- **Deep learning alternatives** — AOD-Net, FFA-Net, and Restormer achieve significantly better results on challenging inputs, especially when fog is dense or non-uniform.
