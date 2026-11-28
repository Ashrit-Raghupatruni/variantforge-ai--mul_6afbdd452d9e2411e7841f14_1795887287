# VariantForge AI Creative Editing API
**FastAPI Microservice Specification & Integration Documentation**

---

## 1. Overview & Architectural Principles

The **VariantForge AI Creative Editing API** is an asynchronous, high-throughput RESTful service engineered with **FastAPI** (Python 3.10+). It orchestrates campaign asset uploads, vision-language design critiques, SDXL inpainting, ControlNet spatial conditioning, multi-ratio platform transformations, multilingual typography reflow, and compressed package deliveries.

### Core Architectural Guarantees
- **Non-Blocking Asynchronous Operations**: Heavy diffusion and vision tasks run inside a centralized job registry (`app/core/job_queue.py`) with non-blocking polling and status callbacks.
- **Strict Schema Enforcement**: All incoming payloads and responses are validated via **Pydantic v2**, preventing malformed data errors.
- **Hybrid Compute Flexibility**: Operates in **Colab GPU Worker Mode** (remote T4 inference over Cloudflare Zero-Trust Tunnels) or **Managed Cloud API Mode** (Fal.ai & Google Gemini Flash) with automatic CPU fallback mocking if inference workers are disconnected.
- **RESTful Idempotency & Determinism**: Seed-controlled generation parameters ensure reproducible campaigns for enterprise marketing audits.

---

## 2. API Architecture & Routing Map

```mermaid
flowchart TD
    Client[Web Studio / External Client] --> Gateway[FastAPI API Gateway]

    subgraph API_Routers
        R_Images[/api/images: Upload & Retrieve]
        R_Inpaint[/api/inpaint: SDXL Inpainting]
        R_Control[/api/controlnet: Canny Guided Diffusion]
        R_Campaign[/api/campaign: 16-Asset Matrix & ZIP]
        R_Redesign[/api/redesign: Vision Audit & 3 Concepts]
        R_Creative[/api/creative: Aspect Resize & Localize]
        R_Models[/api/models: Hardware & GPU Status]
        R_Jobs[/api/jobs: Async Task Registry]
    end

    Gateway --> R_Images
    Gateway --> R_Inpaint
    Gateway --> R_Control
    Gateway --> R_Campaign
    Gateway --> R_Redesign
    Gateway --> R_Creative
    Gateway --> R_Models
    Gateway --> R_Jobs

    subgraph Service_Orchestrator
        JobQueue[In-Memory Async Job Registry]
        StorageMgr[Persistent Asset Storage]
        ModelMgr[Dynamic Remote Worker Proxy]
    end

    R_Campaign --> JobQueue
    R_Redesign --> JobQueue
    R_Inpaint --> ModelMgr
    R_Control --> ModelMgr
    R_Images --> StorageMgr
```

---

## 3. Detailed Endpoint Specifications

### 3.1 Creative Asset Ingestion & Retrieval

#### `POST /api/images/upload`
Uploads a source creative or raw product photo and returns an asset identifier, resolution metadata, and format details.

- **Request**: `multipart/form-data`
  - `file`: Binary image file (`PNG`, `JPEG`, `WebP`).
- **Response** (`200 OK`):
  ```json
  {
    "image_id": "img_9f4c3a2b8e1d",
    "filename": "dhanush_perfume.png",
    "width": 1024,
    "height": 1024,
    "format": "PNG",
    "url": "/api/images/img_9f4c3a2b8e1d"
  }
  ```

#### `GET /api/images/{image_id}`
Retrieves the stored high-resolution binary image asset with automatic caching headers.

---

### 3.2 SDXL Inpainting Endpoint

#### `POST /api/inpaint/`
Performs selective latent reverse diffusion over user-drawn mask regions.

- **Request Body** (`application/json`):
  ```json
  {
    "image_id": "img_9f4c3a2b8e1d",
    "mask_base64": "data:image/png;base64,iVBORw0KGgo...",
    "prompt": "luxury marble display podium with subtle gold rim lighting",
    "negative_prompt": "blurry, low quality, distorted, extra artifacts",
    "num_inference_steps": 25,
    "guidance_scale": 7.5,
    "strength": 0.95,
    "seed": 42
  }
  ```
- **Response** (`200 OK`):
  ```json
  {
    "status": "success",
    "result_image_id": "img_inp_7b2a9e",
    "result_url": "/api/images/img_inp_7b2a9e",
    "inference_time_seconds": 5.82
  }
  ```

---

### 3.3 ControlNet Canny Guidance Endpoints

#### `POST /api/controlnet/canny-preview`
Generates a real-time Canny structural edge map to verify that product contours are detected accurately before spending GPU compute.

- **Request Body**:
  ```json
  {
    "image_id": "img_9f4c3a2b8e1d",
    "low_threshold": 100,
    "high_threshold": 200
  }
  ```
- **Response**:
  ```json
  {
    "status": "success",
    "canny_image_id": "img_canny_4c1e8a",
    "canny_url": "/api/images/img_canny_4c1e8a"
  }
  ```

#### `POST /api/controlnet/generate`
Synthesizes new visuals conditioned on both the prompt and the structural Canny edge map.

- **Request Body**:
  ```json
  {
    "image_id": "img_9f4c3a2b8e1d",
    "canny_image_id": "img_canny_4c1e8a",
    "prompt": "hyperrealistic perfume advertisement on dark volcanic rock",
    "conditioning_scale": 0.8,
    "guidance_scale": 7.5,
    "num_inference_steps": 20,
    "seed": 100
  }
  ```

---

### 3.4 Multi-Platform Campaign Matrix Endpoint

#### `POST /api/campaign/matrix`
Launches the automated 7-stage Campaign Matrix pipeline: Salient Cutout $\rightarrow$ 4 Backdrops $\rightarrow$ 4 Platform Aspect Ratios $\rightarrow$ Multilingual Localized Typography $\rightarrow$ Structured ZIP archive.

- **Request Body**:
  ```json
  {
    "image_id": "img_9f4c3a2b8e1d",
    "product_name": "Velvet Noir Extrait de Parfum",
    "headline": "Elevate Your Signature Scent",
    "cta_text": "Shop Exclusive Edition",
    "languages": ["en", "hi", "te"],
    "styles": ["studio_minimal", "cyber_neon", "natural_organic", "luxury_editorial"]
  }
  ```
- **Response** (`202 Accepted`):
  ```json
  {
    "job_id": "job_camp_55e2a1b9",
    "status": "processing",
    "message": "Campaign Matrix generation initiated in background",
    "poll_url": "/api/jobs/job_camp_55e2a1b9"
  }
  ```

#### `GET /api/campaign/export-zip/{zip_id}`
Streams a structured `.zip` archive containing:
```text
VariantForge_Campaign_Export/
├── 01_Instagram_Square_1080x1080/
│   ├── studio_minimal_en.png
│   ├── studio_minimal_hi.png
│   ├── cyber_neon_en.png
│   └── ...
├── 02_Instagram_Story_1080x1920/
├── 03_Meta_Portrait_1080x1350/
├── 04_YouTube_Banner_1920x1080/
└── campaign_metadata.json
```

---

### 3.5 AI Redesign Studio Endpoints

#### `POST /api/redesign/redesigns-and-audit`
Executes an automated design audit via Multimodal Vision LLMs (Qwen2.5-VL / Gemini 1.5 Flash), extracts brand copy via EasyOCR, and generates 3 complete strategic redesigns.

- **Request Body**:
  ```json
  {
    "image_id": "img_ad_source_001",
    "industry": "Beauty & Fragrance",
    "target_audience": "Affluent Luxury Consumers 25-45"
  }
  ```
- **Response**:
  ```json
  {
    "status": "success",
    "audit": {
      "score": 88,
      "critique": "Strong central hero placement, but high background noise reduces product contrast.",
      "extracted_text": [
        {"text": "LIMITED EDITION", "confidence": 0.98, "box": [[120, 80], [420, 80], [420, 130], [120, 130]]}
      ]
    },
    "redesign_variants": [
      {
        "concept": "Modern Minimalist",
        "description": "High-key podium layout with soft morning sunlight",
        "image_url": "/api/images/img_redesign_01"
      },
      {
        "concept": "Bold Commercial",
        "description": "High-contrast commercial lighting with dramatic rim highlights",
        "image_url": "/api/images/img_redesign_02"
      },
      {
        "concept": "Editorial Spread",
        "description": "Cinematic chiaroscuro luxury editorial framing",
        "image_url": "/api/images/img_redesign_03"
      }
    ]
  }
  ```

---

### 3.6 Hardware Telemetry & Compute Mode Configuration

#### `GET /api/models/status`
Returns real-time device information and GPU allocation stats:
```json
{
  "connected": true,
  "execution_mode": "colab_remote_gpu",
  "vram": {
    "device_name": "NVIDIA Tesla T4",
    "total_gb": 15.84,
    "allocated_gb": 4.12,
    "free_gb": 11.72
  },
  "models": {
    "sdxl_inpaint": "Available",
    "controlnet": "Available",
    "rmbg": "Available",
    "ocr": "Available"
  }
}
```

#### `POST /api/models/configure-remote`
Directly connects or switches the active remote Colab GPU tunnel:
```json
{
  "remote_worker_url": "https://random-subdomain.trycloudflare.com"
}
```

#### `POST /api/models/configure-cloud-keys`
Enables serverless H100 execution by configuring Fal.ai and Google Gemini API keys:
```json
{
  "fal_key": "fal_live_xxxxxxxxxxxx",
  "gemini_key": "AIzaSyDxxxxxxxxxxxx"
}
```

---

## 4. Error Handling & Resilience Patterns

The API implements defensive error handling:
- **HTTP 400 Bad Request**: Malformed coordinates, invalid aspect ratios, or unreadable binary streams.
- **HTTP 404 Not Found**: Asset ID or Job ID does not exist in the active storage registry.
- **HTTP 502 Bad Gateway**: Remote Colab Cloudflare tunnel unreachable (automatically falls back to CPU mock response if enabled).
- **HTTP 500 Internal Server Error**: Catastrophic GPU allocation failure (triggers `torch.cuda.ipc_collect()` and `gc.collect()` before responding with a trace ID).

---

## 5. Client Integration Example (Python SDK / Script)

```python
import requests
import time

BASE_URL = "http://127.0.0.1:8000"

# 1. Upload source creative
with open("perfume.png", "rb") as f:
    upload_res = requests.post(f"{BASE_URL}/api/images/upload", files={"file": f}).json()
image_id = upload_res["image_id"]
print(f"Uploaded asset: {image_id}")

# 2. Trigger Campaign Matrix generation
campaign_payload = {
    "image_id": image_id,
    "product_name": "Velvet Noir Extrait",
    "headline": "Elevate Your Presence",
    "cta_text": "Discover Now",
    "languages": ["en", "hi"],
    "styles": ["studio_minimal", "luxury_editorial"]
}

job_res = requests.post(f"{BASE_URL}/api/campaign/matrix", json=campaign_payload).json()
job_id = job_res["job_id"]
print(f"Job queued: {job_id}")

# 3. Poll until ready
while True:
    status_res = requests.get(f"{BASE_URL}/api/jobs/{job_id}").json()
    if status_res["status"] == "completed":
        print(f"Campaign complete! ZIP export URL: {status_res['result']['zip_url']}")
        break
    elif status_res["status"] == "failed":
        print(f"Job failed: {status_res.get('error')}")
        break
    time.sleep(2)
```
