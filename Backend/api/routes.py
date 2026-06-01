import asyncio
import logging
import os
import shutil
import tempfile
import threading
import uuid
from typing import Dict

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from core.exporter import MeshExporter
from core.gpu_monitor import GPUMonitor
from core.mesh_generator import MeshGenerator
from models.schemas import GenerateRequest

logger = logging.getLogger(__name__)

router   = APIRouter()
_gpu     = GPUMonitor()
_gen     = MeshGenerator()
_export  = MeshExporter()

# In-memory job store — keyed by UUID job_id.
# Entries are created on POST /generate and never deleted during the session;
# the /api/shutdown endpoint wipes the output directories on exit.
_jobs: Dict[str, dict] = {}

# Keeps a reference to each job's asyncio.Task so it can be cancelled via
# POST /cancel/{job_id} without killing the whole server.
_job_tasks: Dict[str, asyncio.Task] = {}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _set_progress(job_id: str, pct: int) -> None:
    """Thread-safe progress update called from the executor thread via callback."""
    if job_id in _jobs:
        _jobs[job_id]["progress"] = pct


# ── Generate ──────────────────────────────────────────────────────────────────

@router.post("/generate")
async def generate(req: GenerateRequest):
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "job_id":    job_id,
        "status":    "queued",
        "progress":  0,
        "mesh_path": None,   # .obj  — served to the 3-D viewport
        "glb_path":  None,   # .glb  — textured export (TripoSG native output)
        "error":     None,
    }
    _job_tasks[job_id] = asyncio.create_task(_run_generation(job_id, req))
    return {"job_id": job_id}


@router.post("/generate-from-image")
async def generate_from_image(
    image: UploadFile = File(...),
    quality: str = Form("preview"),
    gpu_index: int = Form(0),
):
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "job_id":    job_id,
        "status":    "queued",
        "progress":  0,
        "mesh_path": None,
        "glb_path":  None,
        "error":     None,
    }

    contents = await image.read()
    ext      = os.path.splitext(image.filename or "upload.png")[1] or ".png"
    tmp_path = os.path.join(tempfile.gettempdir(), f"upload_{job_id}{ext}")
    with open(tmp_path, "wb") as f:
        f.write(contents)

    _job_tasks[job_id] = asyncio.create_task(
        _run_generation_from_image(job_id, tmp_path, quality, gpu_index))
    return {"job_id": job_id}


@router.post("/cancel/{job_id}")
async def cancel_job(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    task = _job_tasks.get(job_id)
    if task and not task.done():
        task.cancel()
    _jobs[job_id]["status"] = "cancelled"
    return {"cancelled": job_id}


@router.get("/status/{job_id}")
async def status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    return _jobs[job_id]


@router.get("/mesh/{job_id}")
async def get_mesh(job_id: str):
    """Return the OBJ file used by the HelixToolkit 3-D viewport."""
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    job = _jobs[job_id]
    if job["status"] != "complete" or not job["mesh_path"]:
        raise HTTPException(400, "Mesh not ready")
    return FileResponse(job["mesh_path"], media_type="model/obj", filename="mesh.obj")


# ── GPU ───────────────────────────────────────────────────────────────────────

@router.get("/gpu/list")
async def gpu_list():
    return _gpu.list_gpus()


@router.get("/gpu/stats")
async def gpu_stats():
    return _gpu.get_stats()



# ── Export ────────────────────────────────────────────────────────────────────

@router.get("/export/{job_id}")
async def export_mesh(job_id: str, format: str = "obj"):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    job = _jobs[job_id]
    if job["status"] != "complete" or not job["mesh_path"]:
        raise HTTPException(400, "Mesh not ready")

    fmt = format.lower().lstrip(".")

    # ── GLB: serve the native TripoSG output (fully textured) ────────────────
    if fmt == "glb":
        glb = job.get("glb_path")
        if glb and os.path.exists(glb):
            return FileResponse(
                glb,
                media_type="model/gltf-binary",
                filename="mesh.glb",
            )
        # Fallback: convert OBJ → GLB via trimesh
        logger.warning("Native GLB not found — falling back to trimesh conversion.")

    # ── All other formats: trimesh conversion from OBJ ────────────────────────
    out = _export.export(job["mesh_path"], fmt)

    media_map = {
        "obj":  "model/obj",
        "fbx":  "application/octet-stream",
        "glb":  "model/gltf-binary",
        "gltf": "model/gltf+json",
        "usd":  "application/octet-stream",
        "usdc": "application/octet-stream",
        "usda": "application/octet-stream",
    }
    return FileResponse(
        out,
        media_type=media_map.get(fmt, "application/octet-stream"),
        filename=f"mesh.{fmt}",
    )


# ── Background task ───────────────────────────────────────────────────────────

async def _run_generation(job_id: str, req: GenerateRequest) -> None:
    try:
        _jobs[job_id]["status"] = "generating"
        _set_progress(job_id, 5)

        result = await _gen.generate(
            prompt=req.prompt,
            quality=req.quality,
            gpu_index=req.gpu_index,
            steps=req.steps,
            guidance_scale=req.guidance_scale,
            progress_cb=lambda p: _set_progress(job_id, p),
        )

        # result is {"obj": path, "glb": path}
        _jobs[job_id]["status"]    = "complete"
        _jobs[job_id]["progress"]  = 100
        _jobs[job_id]["mesh_path"] = result["obj"]
        _jobs[job_id]["glb_path"]  = result.get("glb")

    except asyncio.CancelledError:
        _jobs[job_id]["status"] = "cancelled"
    except Exception as exc:
        logger.exception("Generation failed for job %s", job_id)
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"]  = str(exc)


async def _run_generation_from_image(
    job_id: str, image_path: str, quality: str, gpu_index: int
) -> None:
    try:
        _jobs[job_id]["status"] = "generating"
        _set_progress(job_id, 5)

        result = await _gen.generate_from_image(
            image_path=image_path,
            quality=quality,
            gpu_index=gpu_index,
            progress_cb=lambda p: _set_progress(job_id, p),
        )

        _jobs[job_id]["status"]    = "complete"
        _jobs[job_id]["progress"]  = 100
        _jobs[job_id]["mesh_path"] = result["obj"]
        _jobs[job_id]["glb_path"]  = result.get("glb")

    except asyncio.CancelledError:
        _jobs[job_id]["status"] = "cancelled"
    except Exception as exc:
        logger.exception("Image generation failed for job %s", job_id)
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"]  = str(exc)
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)


# ── Shutdown ─────────────────────────────────────────────────────────────────

@router.post("/shutdown")
async def shutdown():
    """Delete all generated temp files and exit the backend process."""
    from core.mesh_generator import OUTPUT_DIR
    from core.exporter import EXPORT_DIR

    def _cleanup_and_exit():
        import time
        time.sleep(0.2)   # let the HTTP response go out first
        for d in (OUTPUT_DIR, EXPORT_DIR):
            try:
                shutil.rmtree(d, ignore_errors=True)
            except Exception:
                pass
        os._exit(0)

    threading.Thread(target=_cleanup_and_exit, daemon=True).start()
    return {"ok": True}


# ── Image search (DuckDuckGo) ─────────────────────────────────────────────────

@router.get("/search-first-image")
async def search_first_image(q: str):
    """Search for one image, download it, convert to JPEG, return bytes."""
    import io
    import requests as _req
    from fastapi.responses import Response
    from PIL import Image as PILImage
    from core.image_searcher import search_images as _search

    results = _search(q, count=1)
    if not results:
        raise HTTPException(404, "No images found")

    result   = results[0]
    full_url = result.get("content_url") or result.get("thumbnail_url")

    _headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Referer":    "https://duckduckgo.com/",
        "Accept":     "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }

    img_bytes = None
    if full_url:
        try:
            r = _req.get(full_url, timeout=20, headers=_headers, allow_redirects=True)
            r.raise_for_status()
            img_bytes = r.content
        except Exception as exc:
            logger.warning("Content URL failed (%s), falling back to thumbnail", exc)

    if img_bytes is None and result.get("thumbnail_b64"):
        import base64
        img_bytes = base64.b64decode(result["thumbnail_b64"])

    if img_bytes is None:
        raise HTTPException(502, "Could not download image")

    # Convert to JPEG via Pillow so WPF can always decode it
    with PILImage.open(io.BytesIO(img_bytes)) as pil:
        if pil.mode not in ("RGB", "L"):
            pil = pil.convert("RGB")
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=92)
        buf.seek(0)
        return Response(content=buf.read(), media_type="image/jpeg")


@router.get("/search-images")
async def search_images(q: str, count: int = 6):
    from core.image_searcher import search_images as _bing_search
    try:
        results = _bing_search(q, count)
        return {"results": results}
    except ValueError as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        logger.exception("Bing image search failed")
        raise HTTPException(500, f"Image search failed: {exc}")


@router.get("/search-image-urls")
async def search_image_urls(q: str, count: int = 6):
    """Return content URLs from DDG without downloading images.

    The client receives the URL list instantly, then fetches each image
    lazily via /proxy-image as the user re-rolls through results.  This
    avoids downloading all N images upfront when only one is shown.
    """
    from core.image_searcher import search_images as _search
    try:
        results = _search(q, count=count)
        urls = [
            r["content_url"] or r.get("thumbnail_url", "")
            for r in results
            if r.get("content_url") or r.get("thumbnail_url")
        ]
        if not urls:
            raise HTTPException(404, "No images found")
        return {"urls": urls}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("search-image-urls failed")
        raise HTTPException(500, f"Image search failed: {exc}")


@router.get("/proxy-image")
async def proxy_image(url: str):
    """Download an external image, convert to JPEG, and return bytes.

    The conversion to JPEG is necessary because WPF's BitmapImage decoder
    does not support AVIF or some WebP variants that CDNs commonly serve.
    Running the conversion server-side means the client always gets a safe
    format regardless of what the original URL returns.
    """
    import io
    import requests as _req
    from fastapi.responses import Response
    from urllib.parse import unquote
    from PIL import Image as PILImage

    target = unquote(url)
    try:
        resp = _req.get(
            target,
            timeout=15,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                              "AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/124.0.0.0 Safari/537.36",
                "Accept":     "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                "Referer":    "https://duckduckgo.com/",
            },
            allow_redirects=True,
        )
        resp.raise_for_status()
        with PILImage.open(io.BytesIO(resp.content)) as pil:
            if pil.mode not in ("RGB", "L"):
                pil = pil.convert("RGB")
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=92)
            buf.seek(0)
            return Response(content=buf.read(), media_type="image/jpeg")
    except Exception as exc:
        logger.warning("proxy-image failed for %s: %s", target, exc)
        raise HTTPException(502, f"Could not fetch image: {exc}")


@router.post("/generate-from-url")
async def generate_from_url(
    image_url: str = Form(...),
    quality: str = Form("preview"),
    gpu_index: int = Form(0),
):
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "job_id":    job_id,
        "status":    "queued",
        "progress":  0,
        "mesh_path": None,
        "glb_path":  None,
        "error":     None,
    }
    _job_tasks[job_id] = asyncio.create_task(
        _run_generation_from_url(job_id, image_url, quality, gpu_index))
    return {"job_id": job_id}


async def _run_generation_from_url(
    job_id: str, image_url: str, quality: str, gpu_index: int
) -> None:
    import requests as _req
    tmp_path = None
    try:
        _jobs[job_id]["status"] = "generating"
        _set_progress(job_id, 3)

        ext = os.path.splitext(image_url.split("?")[0])[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            ext = ".jpg"
        tmp_path = os.path.join(tempfile.gettempdir(), f"bingsearch_{job_id}{ext}")

        resp = _req.get(image_url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            f.write(resp.content)
        _set_progress(job_id, 5)

        result = await _gen.generate_from_image(
            image_path=tmp_path,
            quality=quality,
            gpu_index=gpu_index,
            progress_cb=lambda p: _set_progress(job_id, p),
        )

        _jobs[job_id]["status"]    = "complete"
        _jobs[job_id]["progress"]  = 100
        _jobs[job_id]["mesh_path"] = result["obj"]
        _jobs[job_id]["glb_path"]  = result.get("glb")

    except asyncio.CancelledError:
        _jobs[job_id]["status"] = "cancelled"
    except Exception as exc:
        logger.exception("URL generation failed for job %s", job_id)
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"]  = str(exc)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
