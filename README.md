# AI 3D Mesh Generator

A Windows desktop application that generates 3D meshes from a text description or a reference image — running entirely on your local GPU at zero API cost.

```
┌─────────────────────────────┬──────────────────────────────┬──────────────────────┐
│   AI OBJECT DESCRIPTION     │  VIEWPORT · PERSPECTIVE      │  GPU INFORMATION     │
│  ┌───────────────────────┐  │                              │  RTX 5070 Laptop     │
│  │ Describe the object…  │  │   [3-D mesh renders here     │  Blackwell · 8 GB    │
│  │                       │  │    — orbit / zoom / pan]     │  CUDA Ready          │
│  └───────────────────────┘  │                              ├──────────────────────┤
│  ──────────── OR ─────────  │                              │  GPU MONITOR         │
│  ┌──── REFERENCE IMAGE ───┐ │                              │  CORE ↑  VRAM ▤      │
│  │   Drop image here  /  │  │                              │  [real-time graph]   │
│  │   Browse · Preview ↻  │  │                              │  TEMP  POWER         │
│  └───────────────────────┘  │                              │  VRAM USED           │
│                             │                              ├──────────────────────┤
│  [ ⊛  GENERATE ]           │                              │  EXPORT              │
└─────────────────────────────┴──────────────────────────────│  .OBJ               │
│ ● Ready · No active task                                   └──────────────────────┘
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## Stack

| Layer | Technology |
|---|---|
| Frontend | C# · WPF (.NET 8) · HelixToolkit.WPF |
| Backend | Python 3.11 · FastAPI · Uvicorn |
| Text → Image | sd-turbo (Stability AI, fp16, 4 steps) |
| Image → 3D | TripoSG (VAST-AI, bfloat16, 50 steps) |
| Background removal | rembg · onnxruntime-cpu |
| Image search | DuckDuckGo (ddgs, no API key) |
| Mesh repair | pymeshfix · pymeshlab |
| GPU stats | nvidia-ml-py (pynvml) |
| Export | trimesh (OBJ) |

---

## Generation pipelines

### Text prompt
```
Text prompt
  → sd-turbo fp16 (4 steps)        → RGB 512×512 reference image
  → rembg                           → RGBA, background removed
  → TripoSG bf16 (50 steps)        → GLB (textured) + OBJ (viewport)
```

### Reference image — upload or drag-and-drop
```
User image (JPG / PNG / BMP / WebP)
  → rembg                           → RGBA 512×512
  → TripoSG bf16 (50 steps)        → GLB (textured) + OBJ (viewport)
```

### Image search (DuckDuckGo → TripoSG)
```
Text prompt
  → DuckDuckGo search               → up to 6 result URLs (no download)
  → first result auto-previewed in Reference Image panel
  → ↻ re-roll to cycle through results
  → user clicks Generate
  → rembg → TripoSG                → GLB + OBJ
```

---

## Post-processing pipeline

Every mesh goes through the same repair and quality pass after TripoSG inference:

```
Raw mesh (3–5 M faces from marching cubes at octree depth 9)
  → Keep largest connected component      (drop floating SDF fragments)
  → Decimate → 500 K faces               (pymeshlab quadric edge collapse)
  → pymeshfix                             (manifold / hole repair)
  → pymeshlab repair                      (remove duplicate + null faces,
                                           repair non-manifold edges,
                                           close holes ≤ 100 edges)
  → Decimate → 500 K faces again          (repair steps can inflate count)
  → Taubin smoothing (15 iterations)      (shrink-free surface smoothing)
  → Export GLB (flat normals) + OBJ       (OBJ for viewport, GLB for export)
```

---

## Quick start

### Prerequisites

| Tool | Version |
|---|---|
| Python | **3.10 – 3.12** (3.13+ has no pre-built ML wheels) |
| .NET SDK | **8.0+** (8, 9, 10 all work) |
| NVIDIA GPU | 8 GB+ VRAM recommended (TripoSG uses ~5–7 GB at bf16) |
| CUDA driver | 12.x |

### 1. Install dependencies

```bat
setup.bat
```

Downloads and installs PyTorch 2.x (CUDA 12.8), TripoSG, sd-turbo, rembg, pymeshlab, pymeshfix, ddgs, trimesh, and all other dependencies. Model weights download automatically on first generation.

| Model | Size | When used |
|---|---|---|
| sd-turbo | ~4.8 GB | Text prompt path only |
| TripoSG | ~7.4 GB | All paths |
| DINO-ViT-B/16 | ~0.6 GB | TripoSG image encoder |
| u2net.onnx (rembg) | ~0.2 GB | Background removal |

### 2. Start the backend

```bat
start.bat
```

FastAPI server starts at `http://127.0.0.1:8765`.

### 3. Launch the frontend

```bat
launch.bat
```

Or open `Frontend\AI3DMeshGen\AI3DMeshGen.csproj` in Visual Studio 2022 and press **F5**.

> **Note:** A `login_hf.bat` file is included in the project root. TripoSG uses an MIT license and is publicly downloadable — no token is needed. The file is kept as a convenience in case HuggingFace ever requires authentication for this model in the future.

---

## Features

### Reference image — upload, drag-and-drop, or search
Drop any JPG, PNG, BMP, or WebP image onto the Reference Image panel (or click **Browse**) to bypass sd-turbo entirely — TripoSG reconstructs directly from your photo for best results.

Click **Preview** to open the image in a frameless fullscreen dialog. Click **↻** to re-roll to the next DuckDuckGo result when using image search.

### Image search
Type a description and click **Search** to pull a matching reference image from DuckDuckGo. The image auto-previews in the Reference Image panel. Use **↻** to cycle up to 6 results before generating.

### Stop generation
A red **■ STOP** button replaces Generate while a job is running. Clicking it cancels immediately and resets the UI.

### Real-time GPU monitor
Live CORE utilisation and VRAM usage bar, dual-line canvas graph (1.5 s poll), plus TEMP · POWER · VRAM USED readouts. Shows architecture, VRAM capacity, and CUDA status for the detected GPU.

### Export
Export the generated mesh to `.OBJ` with a single click once generation completes.

---

## Generation quality

Single quality mode — always runs at full quality (no preview / draft options).

| Setting | Text path | Image path | Est. time (RTX 5070 Laptop) |
|---|---|---|---|
| T2I steps | sd-turbo 4 steps | — (skipped) | ~10 s |
| TripoSG steps | 50 | 50 | ~3–5 min |
| Octree depth | 9 (512³) | 9 (512³) | — |
| Gaussian sigma | 1.5 | 1.5 | — |
| Output faces | ~500 K | ~500 K | — |

---

## Project layout

```
AI3DMeshGen/
├── Backend/
│   ├── main.py                      FastAPI entry point (port 8765)
│   ├── requirements.txt
│   ├── api/routes.py                REST endpoints
│   ├── core/
│   │   ├── mesh_generator.py        TripoSG pipeline (text + image paths)
│   │   ├── instantmesh_generator.py InstantMesh (kept, not used by UI)
│   │   ├── image_searcher.py        DuckDuckGo search (ddgs)
│   │   ├── gpu_monitor.py           nvidia-ml-py stats + arch detection
│   │   └── exporter.py              trimesh format conversion
│   ├── models/schemas.py            Pydantic request/response models
│   ├── TripoSG/                     VAST-AI TripoSG repo (cloned by setup.bat)
│   │   └── triposg/inference_utils.py  flash_extract_geometry (patched)
│   └── InstantMesh/                 TencentARC InstantMesh repo (unused)
├── Frontend/AI3DMeshGen/
│   ├── App.xaml                     Global styles + colour palette
│   ├── MainWindow.xaml              UI layout
│   ├── MainWindow.xaml.cs           Interaction logic + async OBJ loading
│   ├── ImagePreviewWindow.xaml      Frameless image preview dialog
│   ├── Controls/GPUGraphControl     Real-time dual-line canvas graph
│   ├── Models/                      C# data models (JSON ↔ backend)
│   └── Services/BackendService.cs   HTTP client wrapper
├── start.bat                        Launch backend
├── launch.bat                       Launch frontend
└── setup.bat                        Install all dependencies
```

---

## Notes

- All generation runs **on your local GPU** — no cloud, no API keys.
- Python **3.11** is required. PyTorch, diffusers, and TripoSG do not support 3.12+.
- VRAM: TripoSG uses ~5–7 GB at bfloat16. 8 GB cards run comfortably; 6 GB may OOM.
- sd-turbo and TripoSG are never in VRAM simultaneously — sd-turbo unloads before TripoSG loads.
- TripoSG stays resident in VRAM between generations to avoid repeated load times.
- CPU fallback works but is significantly slower (20–60 min per mesh).
- InstantMesh is wired to `/generate-instantmesh` but is not exposed in the UI.
- `torch.compile` is disabled on Windows (requires MSVC cl.exe headers not present in a typical install).
