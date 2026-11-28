# A Project Report on VariantForge AI: Multi-Platform Creative Editor & AI Redesign System

**Submitted as a part of Academic Project**

### Student Details
| Student Name | Registration Number |
| :--- | :--- |
| **Ashrit Raghupatruni** | AP24110011746 |
| **Kusa Datta** | AP24110011788 |
| **Lithvesh Aditya** | AP24110011526 |

---

## 1. Project Description

**VariantForge AI** is a production-grade creative engineering platform designed to help growth-marketing teams transform existing product photographs, posters, flyers, banners, and advertisements into polished, reusable marketing assets. It brings together computer vision, optical character recognition (OCR), vision-language understanding, generative diffusion models, promptable segmentation, image processing, and multilingual text layout in one cohesive web application.

The system provides two principal creative workflows:
1. **AI Redesign Workflow**: Analyses an existing creative, extracts its text, evaluates visual design characteristics, and generates redesigned directions while aiming to preserve original brand identity.
2. **Campaign Matrix Workflow**: Starts from a single product photograph, isolates the foreground, generates contextual visual variations, and adapts the results to social and video platform dimensions.

The repository includes additional capabilities including interactive object segmentation with Meta SAM 2, background removal using BRIA RMBG-2.0 / U2Net, creative resizing with OpenCV and Pillow, and localization into English, Hindi, and Telugu with typography reflow. The application is organized as a FastAPI backend, a browser-based frontend, and a separately deployable GPU inference worker.

### Project Objectives
- Automate repetitive creative adaptation tasks for digital marketing campaigns.
- Preserve brand text, product geometry, and messaging across redesign iterations.
- Provide responsive editing, mask drawing, and before-and-after visual inspection in a unified browser interface.
- Support multi-platform aspect ratios (`1:1`, `4:5`, `9:16`, `16:9`, `1.91:1`) from a single upload.
- Enable deployment flexibility across local servers, managed Cloud APIs, and dedicated Google Colab T4/A100 GPU workers.

---

## 2. Use Cases and Scenarios

### Scenario 1: Redesigning an Existing Advertisement
A marketing executive uploads an existing product poster. The redesign pipeline analyses visual hierarchy, contrast, balance, lighting, and layout. OCR extracts the headline, subheading, date, and call-to-action text. The user can then generate one of three visual directions: *Modern Minimalist*, *Premium Professional*, or *Creative & Vibrant*. A before-and-after comparison helps inspect the transformed creative.

### Scenario 2: Generating a Multi-Platform Campaign
A product team uploads one product photograph. The campaign workflow removes the original background, creates four contextual visual treatments—*Luxury Studio*, *Minimalist White Podium*, *Botanical Nature*, and *Premium Dark Commercial*—and adapts the outputs to platform-specific formats. The system generates a 4-variation by 4-platform matrix, producing 16 creative assets bundled into a structured ZIP export.

### Scenario 3: Extracting an Object for Independent Editing
A designer opens an image and clicks a point on the product or supplies a supported segmentation prompt. Meta SAM 2 predicts the object mask. The extracted object is placed as an independent layer on a Fabric.js canvas, where it can be moved, scaled, or masked without treating the entire source image as one flat object.

### Scenario 4: Localizing a Campaign
A campaign created in English is localized into Hindi or Telugu. The localization service translates the marketing copy and applies dynamic typography bounds calculation to prevent character clipping across complex South Asian font glyphs.

---

## 3. High-Level Architecture & Request Flow

```mermaid
flowchart TD
    Client[Browser UI: HTML5 Canvas / Fabric.js / Tailwind] -->|REST / JSON / Multipart| Gateway[FastAPI Backend: app/main.py]

    subgraph Backend_Services
        Storage[Storage & Asset Registry]
        Jobs[Job Queue & Asynchronous Poller]
        OCR[PaddleOCR / EasyOCR Text Engine]
        Vision[Qwen2.5-VL / Gemini Design Auditor]
        Compositor[OpenCV & Pillow Vector Compositor]
        Localizer[Multilingual Localization Engine]
    end

    Gateway --> Storage
    Gateway --> Jobs
    Gateway --> OCR
    Gateway --> Vision
    Gateway --> Compositor
    Gateway --> Localizer

    subgraph Compute_Engines
        ColabWorker[Remote GPU Worker: Tesla T4 / A100 via Cloudflare Tunnel]
        CloudAPI[Managed Cloud APIs: Fal.ai & Gemini Flash]
    end

    Gateway -->|Zero-Trust Tunnel| ColabWorker
    Gateway -->|HTTPS REST| CloudAPI
```

### High-Level Request Flow
1. The user selects a workflow and uploads an image through the frontend studio.
2. The frontend sends a request to the relevant FastAPI endpoint.
3. The backend validates the request and stores or references the uploaded asset in persistent storage.
4. The relevant service constructs the processing pipeline and determines whether local, remote Colab GPU, or cloud API inference is used.
5. Heavy model inference is performed by the GPU worker when configured; image-processing operations use OpenCV and Pillow.
6. The backend records job progress and makes the generated assets available via job IDs.
7. The frontend displays previews and provides download or editing actions.

---

## 4. Hardware and Compute Considerations

The system supports diverse hardware targets:
- **Google Colab Tesla T4 (16GB VRAM)**: Primary remote worker runtime. Implements `enable_model_cpu_offload()` and `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` with sequential model unloading to stay safely under 11.2GB peak VRAM.
- **Enterprise GPUs (A100 / V100)**: Uncapped high-throughput parallel execution.
- **CPU / Managed Cloud APIs**: Fal.ai H100 execution and Google Gemini Flash for instant sub-3-second serverless execution.

---

## 5. Repository Structure

```text
Variant-forge/
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI application & router mounting
│   │   ├── config.py                   # Environment settings & API keys
│   │   ├── api/                        # Endpoint routers (images, inpaint, controlnet, campaign, redesign, jobs)
│   │   ├── services/                   # Business logic & AI pipelines
│   │   ├── core/                       # Storage & async job registry
│   │   └── schemas/                    # Pydantic request/response validation
│   ├── tests/                          # Pytest test suites
│   └── requirements.txt
├── docs/                               # Architecture, verification & operations guides
├── frontend/
│   └── public/
│       ├── index.html                  # Unified studio UI
│       ├── app.js                      # Canvas & UI controller
│       └── slides.html                 # Animated presentation deck
├── ml_worker/
│   ├── worker_app.py                   # Standalone FastAPI GPU worker
│   └── VariantForge_GPU_Inference.ipynb# Colab 1-click GPU inference notebook
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 6. Implementation Milestones

### Milestone 1: Repository Study and System Design
- Studied marketing creative workflows, aspect ratios, and design bottlenecks.
- Established clean module boundaries between frontend, backend, and GPU worker.
- Selected pretrained model integrations (SDXL, ControlNet Canny, RMBG, SAM 2, EasyOCR/PaddleOCR).
- Defined REST API contracts and JSON schemas.

### Milestone 2: Backend and API Development
- Built FastAPI backend with CORS middleware and static file serving.
- Implemented `/api/images/upload` and image retrieval endpoints with UUID persistence.
- Built centralized in-memory async job queue (`JobQueue`) with polling endpoints.

### Milestone 3: AI Model and Vision Pipeline Integration
- Integrated OCR for deterministic text extraction without hallucination.
- Connected Vision-Language models (Qwen2.5-VL / Gemini) for design auditing.
- Engineered SDXL Inpainting (DDPM reverse diffusion) and ControlNet Canny edge preservation.
- Integrated BRIA RMBG-2.0 / U2Net alpha cutout engine.

### Milestone 4: Creative Processing and Campaign Generation
- Built 6-stage AI Redesign pipeline:
  1. *Extract Text* $\rightarrow$ 2. *Audit Design* $\rightarrow$ 3. *Isolate Product* $\rightarrow$ 4. *Synthesize 3 Directions* $\rightarrow$ 5. *Rebuild Layout* $\rightarrow$ 6. *Deliver*.
- Built 7-stage Campaign Matrix pipeline generating 16 production assets (4 backdrops $\times$ 4 aspect ratios) bundled into a downloadable ZIP archive.
- Implemented dynamic localization for English, Hindi, and Telugu.

### Milestone 5: Frontend UI Development
- Built responsive HTML5 canvas studio with Fabric.js.
- Implemented interactive dual-layer masking brush for inpainting.
- Created side-by-side comparison viewers for before/after redesign inspection.
- Built floating presenter controls and real-time GPU/VRAM telemetry gauges.

### Milestone 6: GPU Worker, Testing, and Deployment
- Containerized deployment with Docker and `docker-compose.yml`.
- Engineered Google Colab remote worker notebook v5.0 with zero-auth Cloudflare Tunnels.
- Created comprehensive test suite (`pytest backend/tests/`) verifying all core pipelines.

---

## 7. API Endpoint Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/images/upload` | Upload source asset and retrieve image metadata |
| `GET` | `/api/images/{image_id}` | Retrieve persistent image file |
| `POST` | `/api/inpaint/` | SDXL Inpainting with DDPM Reverse Diffusion |
| `POST` | `/api/controlnet/canny-preview` | Extract Canny structural edge boundaries |
| `POST` | `/api/controlnet/generate` | Structure-guided diffusion via ControlNet SDXL |
| `POST` | `/api/campaign/matrix` | Generate complete multi-platform campaign matrix |
| `GET` | `/api/campaign/export-zip/{zip_id}` | Download hierarchical campaign archive |
| `POST` | `/api/redesign/redesigns-and-audit` | Vision-Language design audit + 3 concept variations |
| `POST` | `/api/ai/remove-bg` | Background removal and alpha cutout |
| `POST` | `/api/creative/resize` | Aspect ratio resizing (`1:1`, `4:5`, `9:16`, `16:9`) |
| `POST` | `/api/creative/localize` | Translate copy into Hindi/Telugu with typography reflow |
| `GET` | `/api/models/status` | Real-time VRAM telemetry & model lifecycle state |
| `POST` | `/api/models/configure-remote` | Connect remote Google Colab GPU tunnel |
| `POST` | `/api/models/configure-cloud-keys`| Configure Fal.ai / Gemini Cloud API keys |
| `GET` | `/api/jobs/{job_id}` | Asynchronous job status and progress tracking |
| `GET` | `/health` | Server and compute device status |

---

## 8. Verification & Performance Benchmarks

Model verification conducted on an **NVIDIA Tesla T4 (16GB VRAM)**:
- **Foreground Cutout (RMBG / U2Net)**: $0.8\text{s}$ at $1024 \times 1024$.
- **Text Extraction (EasyOCR / PaddleOCR)**: $1.1\text{s}$ on high-res input.
- **SDXL Inpainting (DDPM 25 steps)**: $5.8\text{s}$.
- **ControlNet Canny Guidance**: $6.2\text{s}$.
- **Design Understanding (Qwen-VL / Gemini Flash)**: $1.4\text{s}$.
- **16-Asset Campaign Matrix**: $24.0\text{s} - 32.4\text{s}$ total execution.
- **Memory Safety**: Zero CUDA OOM errors; peak consumption strictly $< 11.2\text{ GB}$.

---

## 9. Conclusion & Future Enhancements

VariantForge AI brings multiple stages of marketing-creative production into one modular application. It combines image understanding, OCR, generative diffusion, background removal, object segmentation, localization, and platform-specific resizing. The FastAPI backend coordinates these services, while the browser interface provides a unified creative workspace. A separate GPU worker allows compute-intensive inference to run on cloud GPU environments without requiring expensive local hardware.

### Future Enhancements
- Add multi-tenant user authentication, team collaboration, and persistent asset libraries.
- Integrate video variant generation for automated TikTok and Reels video ads.
- Add fine-grained brand kit upload (custom fonts, hex color locks, brand guideline PDF parser).
- Implement automated A/B testing webhooks connecting directly to Meta Marketing API and Google Ads API.

---

## 10. References
- VariantForge AI GitHub Repository: [https://github.com/Ashrit-Raghupatruni/Variant-forge](https://github.com/Ashrit-Raghupatruni/Variant-forge)
- Target Project Repository: [https://github.com/Ashrit-Raghupatruni/variantforge-ai--mul_6afbdd452d9e2411e7841f14_1795887287](https://github.com/Ashrit-Raghupatruni/variantforge-ai--mul_6afbdd452d9e2411e7841f14_1795887287)
- FastAPI Documentation: [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
- PyTorch Documentation: [https://pytorch.org/docs/](https://pytorch.org/docs/)
- Hugging Face Diffusers: [https://huggingface.co/docs/diffusers/](https://huggingface.co/docs/diffusers/)
- OpenCV Documentation: [https://docs.opencv.org/](https://docs.opencv.org/)
- Pillow Documentation: [https://pillow.readthedocs.io/](https://pillow.readthedocs.io/)
