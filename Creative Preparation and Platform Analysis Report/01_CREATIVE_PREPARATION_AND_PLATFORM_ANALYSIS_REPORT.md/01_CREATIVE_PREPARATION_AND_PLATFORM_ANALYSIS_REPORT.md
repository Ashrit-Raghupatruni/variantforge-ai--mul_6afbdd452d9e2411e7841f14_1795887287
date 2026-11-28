# Creative Preparation and Platform Analysis Report
**VariantForge AI: Multi-Platform Campaign Creative Pipeline**

---

## 1. Executive Summary

Digital advertising across multi-channel environments (Instagram, TikTok, Meta, LinkedIn, YouTube) demands high-velocity creative production without sacrificing brand consistency or platform-native specifications. Traditional production cycles suffer from significant creative fatigue, high human turnaround time, and layout drift when retrofitting single assets into divergent aspect ratios.

This report establishes the **Creative Preparation and Platform Analysis Pipeline** for **VariantForge AI**. It defines:
1. The end-to-end ingestion and preprocessing workflows for source product photography and legacy ad creatives.
2. Exact spatial binary mask extraction using salient object segmentation (`BRIA RMBG-2.0` / `U2Net`).
3. Multi-platform ad format specifications, pixel dimensions, safe-zone bounding margins, and typography rules.
4. Concrete preprocessing algorithms, color-space normalizations, and structural edge map generation (`Canny SDXL`).
5. Real-world sample creative layouts across four major aspect ratios (`1:1`, `9:16`, `16:9`, `4:5`).

---

## 2. Ingestion & Preprocessing Architecture

The creative preparation pipeline bridges unformatted client media with deep learning latent spaces.

```mermaid
flowchart TD
    A[Source Creative / Raw Product Photo] --> B[Dimension & EXIF Normalization]
    B --> C[RGBA Alpha Extraction / RMBG Cutout]
    B --> D[Text & Typography Extraction / EasyOCR]
    B --> E[Structural Boundary Detection / Canny Filter]
    
    C --> F[(Salient Product Cutout & Binary Mask)]
    D --> G[(Bounding Box Coordinates & Typography Tokens)]
    E --> H[(1024x1024 Canny Tensor Map)]
    
    F --> I[Safe-Zone Margin Anchoring]
    G --> I
    H --> I
    I --> J[Platform Layout Canvas Matrix]
```

### 2.1 File Ingestion Specifications
- **Accepted Input Formats**: `PNG` (preferred for transparency), `JPEG`, `WebP`.
- **Color Space Standard**: Normalized `sRGB` (automatic conversion from `CMYK` or display `P3` to eliminate color shifting during diffusion).
- **Resolution Floor**: Minimum $512 \times 512$ pixels. Inputs are dynamically scaled using Lanczos resampling up to $1024 \times 1024$ without distortion before tensor normalization.

---

## 3. Salient Object Cutout & Binary Mask Generation

To allow Stable Diffusion Inpainting and ControlNet to regenerate branded backdrops while preserving the physical product, a precise binary mask is generated.

### 3.1 Neural Background Separation Engine
- **Engine**: `BRIA RMBG-2.0` / `U2Net` (via `rembg`).
- **Input**: Raw RGB product image $I \in \mathbb{R}^{H \times W \times 3}$.
- **Output**: 4-channel RGBA tensor $I_{RGBA} \in \mathbb{R}^{H \times W \times 4}$ where channel 4 is the continuous alpha channel $\alpha \in [0.0, 1.0]$.

### 3.2 Binary Mask Extraction Math
A binary inpainting mask $M \in \{0, 255\}^{H \times W}$ is computed from the alpha matte:
$$M(x, y) = \begin{cases} 
0 & \text{if } \alpha(x, y) \ge \tau \quad \text{(Preserved Product Region)} \\
255 & \text{if } \alpha(x, y) < \tau \quad \text{(Inpaint/Regenerate Background)}
\end{cases}$$
where $\tau = 0.5$ is the alpha threshold.

### 3.3 Boundary Dilation & Feathering
To avoid harsh halo artifacts or color bleeding around product borders, the binary mask undergoes morphological dilation and Gaussian edge smoothing:
```python
import cv2
import numpy as np

def refine_inpaint_mask(alpha_channel: np.ndarray, dilation_kernel_size: int = 5) -> np.ndarray:
    # Threshold alpha to create strict binary mask
    _, binary_mask = cv2.threshold(alpha_channel, 127, 255, cv2.THRESH_BINARY_INV)
    # Morphological dilation expands the inpainting zone slightly over the edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_kernel_size, dilation_kernel_size))
    dilated_mask = cv2.dilate(binary_mask, kernel, iterations=1)
    # Subtle Gaussian blur for soft alpha blending
    smoothed_mask = cv2.GaussianBlur(dilated_mask, (3, 3), 0)
    return smoothed_mask
```

---

## 4. Multi-Platform Specifications Matrix

Ad platforms enforce strict display aspect ratios and overlay zones (system icons, captions, profile avatars, CTA bars). Creatives must position the hero subject and typography within **Safe Zones**.

| Platform | Format Name | Aspect Ratio | Dimensions ($W \times H$) | Target Safe Zone | Safe-Zone Padding Constraints |
|:---|:---|:---:|:---:|:---:|:---|
| **Instagram / Meta** | Feed Square | `1:1` | $1080 \times 1080$ px | Center $920 \times 920$ px | Top/Bottom: $80$px, Left/Right: $80$px |
| **Instagram / TikTok** | Story / Reel | `9:16` | $1080 \times 1920$ px | Vertical Center $1080 \times 1420$ px | Top: $250$px (Header/Camera), Bottom: $250$px (CTA/Caption) |
| **Meta / Feed** | Feed Portrait | `4:5` | $1080 \times 1350$ px | Center $960 \times 1190$ px | Top: $80$px, Bottom: $80$px, Sides: $60$px |
| **YouTube / Display** | Banner / Video | `16:9` | $1920 \times 1080$ px | Horizontal Center $1600 \times 920$ px | Left: $120$px, Right: $200$px, Top/Bottom: $80$px |
| **LinkedIn** | Sponsored Post | `1.91:1` | $1200 \times 628$ px | Center $1080 \times 500$ px | Left/Right: $60$px, Top/Bottom: $64$px |

---

## 5. Structural Edge Conditioning Preparation (Canny)

To prevent the diffusion model from altering the product's geometry, labels, typography, or packaging details during background synthesis, a structural Canny edge map is generated.

### 5.1 Canny Edge Extraction Pipeline
```python
import cv2
import numpy as np
from PIL import Image

def generate_canny_edge_map(image: Image.Image, low_threshold: int = 100, high_threshold: int = 200) -> Image.Image:
    # 1. Convert to grayscale
    img_gray = np.array(image.convert("L"))
    # 2. Subtle bilateral filter to preserve edges while smoothing surface noise
    blurred = cv2.bilateralFilter(img_gray, 5, 50, 50)
    # 3. Detect high-gradient contours
    edges = cv2.Canny(blurred, low_threshold, high_threshold)
    # 4. Expand back to 3-channel RGB for ControlNet conditioning tensor
    edges_rgb = np.stack([edges] * 3, axis=-1)
    return Image.fromarray(edges_rgb)
```

- **Low Threshold ($100$)**: Captures subtle bottle rims, shadows, and packaging contour lines.
- **High Threshold ($200$)**: Prevents micro-texture noise from becoming rigid diffusion barriers.

---

## 6. Typography & Text Bounding Box Analysis

When redesigning existing ads, brand headlines and CTA elements must be extracted deterministically to prevent hallucination.

```mermaid
sequenceDiagram
    participant Img as Creative Image
    participant OCR as EasyOCR Engine (GPU)
    participant Geom as Spatial Geometry Engine
    participant Layout as Pillow Dynamic Compositor

    Img->>OCR: Run CRAFT Bounding Box + CRNN Recognition
    OCR-->>Geom: Return Text Strings, Confidence, Bounding Coordinates
    Geom->>Layout: Calculate Safe-Zone Centroids & Font Heights
    Layout-->>Layout: Auto-reflow font sizing according to target aspect ratio
```

- **OCR Bounding Polygon**: $B = [(x_1, y_1), (x_2, y_2), (x_3, y_3), (x_4, y_4)]$.
- **Bounding Box Classification**: Text is classified into `HEADLINE` (height $\ge 48$px), `BODY_COPY` ($24\text{px} \le \text{height} < 48\text{px}$), and `CTA_BADGE` (enclosed within high-contrast geometric bounds).

---

## 7. Example Creative Layouts & Spatial Composition Rules

### Layout Architecture by Aspect Ratio

#### 1. Instagram Square (`1080 × 1080` | `1:1`)
- **Product Placement**: Center-aligned, occupying $50\% - 65\%$ of canvas height ($540\text{px} - 700\text{px}$).
- **Headline**: Top-center safe zone ($Y = 120\text{px}$ to $Y = 220\text{px}$).
- **Call-To-Action (CTA)**: Bottom-center pill badge ($Y = 920\text{px}$, height $64\text{px}$, width $320\text{px}$).

#### 2. Story / Reel (`1080 × 1920` | `9:16`)
- **Product Placement**: Centered vertically between $Y = 650\text{px}$ and $Y = 1450\text{px}$.
- **Headline**: Dominant top third ($Y = 320\text{px}$, up to 2 lines, bold, letter-spacing $+2\%$).
- **CTA**: Bottom safe-zone ($Y = 1620\text{px}$) hovering cleanly above platform native comment and audio widgets.

#### 3. YouTube / Banner (`1920 × 1080` | `16:9`)
- **Product Placement**: Right-hand two-thirds ($X = 1100\text{px}$ to $X = 1750\text{px}$), leaving the left third unobstructed.
- **Headline**: Left-aligned ($X = 150\text{px}$, $Y = 350\text{px}$) with max width $850\text{px}$.
- **CTA**: Direct left-aligned button beneath the headline ($X = 150\text{px}$, $Y = 680\text{px}$).

#### 4. Feed Portrait (`1080 × 1350` | `4:5`)
- **Product Placement**: Center-weighted, height $720\text{px}$.
- **Headline & Branding**: Top-aligned ($Y = 140\text{px}$).
- **Supporting Features**: 3 bulleted icons or proof points stacked vertically in bottom safe zone ($Y = 1050\text{px}$).

---

## 8. Verification & QA Checklist

Every asset exiting the creative preparation stage is automatically audited against the following automated checks:
- [x] **Alpha Boundary Integrity**: Cutout alpha channel exhibits zero binary fringing or black edge pixels.
- [x] **Safe-Zone Compliance**: All critical text bounding boxes sit $\ge 80\text{px}$ inside outer platform edges.
- [x] **Aspect Ratio Conformance**: Output dimensions exactly match integer target matrix specifications.
- [x] **Edge Map Alignment**: Canny map coordinates strictly match product spatial bounding boxes within 1-pixel tolerance.
