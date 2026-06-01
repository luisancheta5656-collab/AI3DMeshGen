"""
Text-to-3D mesh generation via TripoSG (VAST AI Research, Apache 2.0).

Pipeline (3 stages):
  1. SDXL-Turbo  — text prompt  → 512×512 RGB image   (2-4 steps, fast)
  2. rembg        — RGB image    → RGBA image           (background removal)
  3. TripoSG      — RGBA image   → textured 3-D mesh    (GLB with colours)

First-run model downloads (one-time, cached to HuggingFace hub):
  • SDXL-Turbo  ≈ 6.7 GB  → ~/.cache/huggingface/hub/
  • TripoSG     ≈ 4.5 GB  → ~/.cache/huggingface/hub/

VRAM strategy (RTX 5070 / 8 GB):
  • SDXL-Turbo loads in fp16 (~4.5 GB peak), then is unloaded + cache cleared.
  • TripoSG loads in fp16 (~4.5 GB) and stays resident between generations.
  • The two models are NEVER in VRAM at the same time.

Returns a dict:
    {"obj": "<path>.obj",  "glb": "<path>.glb"}
  obj  — geometry-only OBJ loaded by the HelixToolkit viewport
  glb  — textured GLB for high-quality export
"""

import asyncio
import logging
import os
import sys
import tempfile
from typing import Callable, Optional

import numpy as np
import torch
import trimesh
from PIL import Image

_BACKEND_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TRIPOSG_REPO = os.path.join(_BACKEND_DIR, "TripoSG")
if os.path.isdir(_TRIPOSG_REPO) and _TRIPOSG_REPO not in sys.path:
    sys.path.insert(0, _TRIPOSG_REPO)

logger = logging.getLogger(__name__)

OUTPUT_DIR = os.path.join(tempfile.gettempdir(), "ai3dmesh_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Both presets use the same values; "custom" is kept for API compatibility
# in case a caller passes quality="custom" (the UI only exposes "final").
QUALITY_PRESETS: dict = {
    "final":  {"t2i_steps": 4, "triposg_steps": 50},
    "custom": {"t2i_steps": 4, "triposg_steps": 50},
}

_T2I_MODEL = "stabilityai/sd-turbo"
_T3D_MODEL = "VAST-AI/TripoSG"


class MeshGenerator:
    def __init__(self):
        self._device: Optional[torch.device] = None
        self._triposg_pipe = None      

    async def generate(
        self,
        prompt: str,
        quality: str = "preview",
        gpu_index: int = 0,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        progress_cb: Optional[Callable[[int], None]] = None,
    ) -> dict:
        """
        Returns ``{"obj": path_to_obj, "glb": path_to_glb}``.
        Runs in a thread-pool executor so the FastAPI event loop stays free.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self._generate_sync,
            prompt, quality, gpu_index, steps, guidance_scale, progress_cb,
        )

    def _generate_sync(
        self,
        prompt: str,
        quality: str,
        gpu_index: int,
        steps: Optional[int],
        guidance_scale: Optional[float],
        progress_cb: Optional[Callable[[int], None]],
    ) -> dict:
        def cb(p: int):
            if progress_cb:
                progress_cb(p)

        self._ensure_device(gpu_index)

        preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["final"]).copy()
        if steps is not None:
            preset["triposg_steps"] = steps
        else:
            preset["triposg_steps"] = 50
        t3d_guidance = guidance_scale if (quality == "custom" and guidance_scale) else 7.0

        logger.info(
            "TripoSG pipeline | prompt=%r | quality=%s | "
            "t2i_steps=%d | triposg_steps=%d | guidance=%.1f | device=%s",
            prompt, quality,
            preset["t2i_steps"], preset["triposg_steps"], t3d_guidance,
            self._device,
        )

        cb(5)
        logger.info("Stage 1/3 — Text → Image (SDXL-Turbo, %d step%s)…",
                    preset["t2i_steps"], "s" if preset["t2i_steps"] != 1 else "")
        rgb_image = self._text_to_image(prompt, preset["t2i_steps"])
        cb(35)

        logger.info("Stage 2/3 — Background removal + centering (rembg)…")
        rgba_image = self._remove_background(rgb_image)
        rgba_image = self._center_crop(rgba_image, target_size=512)
        cb(42)

        logger.info("Stage 3/3 — Image → 3D (TripoSG, %d steps)…", preset["triposg_steps"])
        self._ensure_triposg_loaded(cb)   

        safe_name = f"mesh_{abs(hash(prompt + quality))}"
        glb_path  = os.path.join(OUTPUT_DIR, f"{safe_name}.glb")
        obj_path  = os.path.join(OUTPUT_DIR, f"{safe_name}.obj")

        self._run_triposg(rgba_image, preset["triposg_steps"], t3d_guidance, glb_path, cb, quality=quality, obj_path=obj_path)
        cb(94)

        logger.info("Done — OBJ: %s  |  GLB: %s", obj_path, glb_path)
        cb(100)
        return {"obj": obj_path, "glb": glb_path}

    async def generate_from_image(
        self,
        image_path: str,
        quality: str = "preview",
        gpu_index: int = 0,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        progress_cb: Optional[Callable[[int], None]] = None,
    ) -> dict:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self._generate_from_image_sync,
            image_path, quality, gpu_index, steps, guidance_scale, progress_cb,
        )

    def _generate_from_image_sync(
        self,
        image_path: str,
        quality: str,
        gpu_index: int,
        steps: Optional[int],
        guidance_scale: Optional[float],
        progress_cb: Optional[Callable[[int], None]],
    ) -> dict:
        def cb(p: int):
            if progress_cb:
                progress_cb(p)

        self._ensure_device(gpu_index)

        preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["final"]).copy()
        if steps is not None:
            preset["triposg_steps"] = steps
        t3d_guidance = guidance_scale if (quality == "custom" and guidance_scale) else 7.0

        logger.info("Image→3D pipeline | quality=%s | triposg_steps=%d | device=%s",
                    quality, preset["triposg_steps"], self._device)

        cb(5)
        rgb_image = Image.open(image_path).convert("RGB")
        logger.info("Stage 1/2 — Background removal + centering (rembg)…")
        rgba_image = self._remove_background(rgb_image)
        rgba_image = self._center_crop(rgba_image, target_size=512)
        cb(42)

        logger.info("Stage 2/2 — Image → 3D (TripoSG, %d steps)…", preset["triposg_steps"])
        self._ensure_triposg_loaded(cb)

        safe_name = f"mesh_{abs(hash(image_path + quality))}"
        glb_path  = os.path.join(OUTPUT_DIR, f"{safe_name}.glb")
        obj_path  = os.path.join(OUTPUT_DIR, f"{safe_name}.obj")

        self._run_triposg(rgba_image, preset["triposg_steps"], t3d_guidance, glb_path, cb, quality=quality, obj_path=obj_path)
        cb(94)

        logger.info("Done — OBJ: %s  |  GLB: %s", obj_path, glb_path)
        cb(100)
        return {"obj": obj_path, "glb": glb_path}
    

    def _text_to_image(self, prompt: str, num_steps: int) -> Image.Image:
        try:
            from diffusers import AutoPipelineForText2Image
        except ImportError:
            raise RuntimeError(
                "diffusers not installed.\n"
                "Run: pip install diffusers transformers accelerate"
            )

        # Bias the prompt toward an isolated, well-lit object so rembg and
        # TripoSG receive a clean single-subject image to work with.
        enhanced_prompt = (
            f"{prompt}, single isolated object, pure white background, "
            "studio lighting, product photography, centered, sharp focus, "
            "no shadows, photorealistic"
        )

        logger.info("Loading sd-turbo (fp16) — first call downloads ~2 GB…")
        pipe = AutoPipelineForText2Image.from_pretrained(
            _T2I_MODEL,
            torch_dtype=torch.float16,
        ).to(self._device)

        with torch.inference_mode():
            image: Image.Image = pipe(
                prompt=enhanced_prompt,
                num_inference_steps=num_steps,
                guidance_scale=0.0,   # sd-turbo is distilled; CFG must be 0 or outputs degrade
                height=512,
                width=512,
            ).images[0]

        # Unload sd-turbo immediately so TripoSG can claim the VRAM.
        # The two models must never be in VRAM simultaneously on 8 GB GPUs.
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        logger.info("sd-turbo unloaded — VRAM freed.")

        return image

    def _remove_background(self, image: Image.Image) -> Image.Image:
        """Remove background via rembg (onnxruntime, CPU).  Returns RGBA image."""
        try:
            from rembg import remove as rembg_remove
            logger.info("Running rembg background removal…")
            result = rembg_remove(image)   # returns RGBA PIL Image
            return result
        except ImportError:
            logger.warning(
                "rembg not installed — skipping background removal "
                "(install with: pip install rembg).  Quality will be lower."
            )
            return image.convert("RGBA")
        except Exception as exc:
            logger.warning("Background removal failed (%s) — using original image.", exc)
            return image.convert("RGBA")

    def _center_crop(self, image: Image.Image, target_size: int = 512) -> Image.Image:
        """
        Crop to the bounding box of non-transparent pixels, add 10 % padding,
        pad to a square, and resize to *target_size*.
        """
        arr   = np.array(image.convert("RGBA"))
        alpha = arr[:, :, 3]

        rows = np.any(alpha > 10, axis=1)
        cols = np.any(alpha > 10, axis=0)

        if not rows.any():
            return image.resize((target_size, target_size), Image.LANCZOS)

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        # Add 10 % padding around the object
        h, w = rmax - rmin, cmax - cmin
        pad  = max(int(max(h, w) * 0.10), 8)
        rmin = max(0,              rmin - pad)
        rmax = min(arr.shape[0],   rmax + pad)
        cmin = max(0,              cmin - pad)
        cmax = min(arr.shape[1],   cmax + pad)

        cropped = image.crop((cmin, rmin, cmax, rmax))

        # Pad shorter dimension to make a square
        cw, ch = cropped.size
        side   = max(cw, ch)
        square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        square.paste(cropped, ((side - cw) // 2, (side - ch) // 2))

        return square.resize((target_size, target_size), Image.LANCZOS)

    # ── Stage 3: Image → 3-D (TripoSG) ───────────────────────────────────────

    def _ensure_triposg_loaded(self, cb: Callable[[int], None]) -> None:
        """Load TripoSG into VRAM once; reuse on subsequent calls.

        Keeping the model resident avoids a ~10-15 s reload cost on every
        generation.  It is safe to do so because sd-turbo is always unloaded
        before this method is called (see _text_to_image).
        """
        if self._triposg_pipe is not None:
            logger.info("TripoSG already loaded in VRAM — reusing.")
            return

        try:
            from triposg.pipelines.pipeline_triposg import TripoSGPipeline
        except ImportError as _ie:
            raise RuntimeError(
                f"TripoSG import failed: {_ie}\n"
                f"  repo   : {_TRIPOSG_REPO}\n"
                f"  sys.path[0]: {sys.path[0]}\n"
                "  Run setup.bat to install all dependencies, then restart the backend."
            ) from _ie

        logger.info(
            "Loading TripoSG (fp16) — first call downloads ~4.5 GB to HuggingFace cache…"
        )
        cb(44)

        try:
            from huggingface_hub import snapshot_download as _snap_dl
            logger.info("Downloading/verifying TripoSG weights via snapshot_download…")
            _local_dir = _snap_dl(repo_id=_T3D_MODEL)
            logger.info("TripoSG weights at: %s", _local_dir)
        except Exception as _e:
            msg = str(_e)
            if "401" in msg or "token" in msg.lower() or "authenticate" in msg.lower():
                raise RuntimeError(
                    "HuggingFace authentication required for TripoSG.\n"
                    "  1. Accept the license : https://huggingface.co/VAST-AI/TripoSG\n"
                    "  2. Run login_hf.bat   : creates a saved token in your HF cache\n"
                    "  3. Restart start.bat"
                ) from _e
            raise

        cb(47)
        self._triposg_pipe = TripoSGPipeline.from_pretrained(
            _local_dir,
            torch_dtype=torch.bfloat16,
        ).to(self._device)

        logger.info("TripoSG ready on %s (bfloat16).", self._device)
        cb(48)

    def _run_triposg(
        self,
        image: Image.Image,
        num_steps: int,
        guidance_scale: float,
        glb_path: str,
        cb: Callable[[int], None],
        quality: str = "preview",
        obj_path: Optional[str] = None,
    ) -> None:
        """Run TripoSG inference and export GLB + optionally OBJ.

        Post-processing order (each step is independent and skipped on failure):
          1. Component filter  — keep only the largest connected mesh fragment
          2. Pre-repair decimate — bring raw mesh down to target face count
          3. pymeshfix         — manifold repair (fills holes robustly)
          4. pymeshlab         — remove degenerate faces, close small holes
          5. Post-repair decimate — repair can inflate faces; enforce cap again
          6. Taubin smooth     — shrink-free smoothing to remove SDF staircase
          7. Export GLB + OBJ
        """
        is_final = (quality == "final")

        # sigma=1.5 is a hard ceiling: values above dissolve thin geometry
        # (tested on car undercarriage, door sills, character limbs).
        sigma = 1.5 if is_final else 1.0

        # More closing iterations fill larger inter-voxel gaps at final quality.
        closing_iters = 6 if is_final else 3
        fill_holes = True

        # octree_depth=9 uses ~6-8 GB VRAM peak; depth=10 needs ~20 GB — not
        # feasible on consumer 8 GB cards.
        octree_depth = 9

        def _step_cb(pipe, step: int, timestep, callback_kwargs: dict):
            # Map diffusion steps linearly into the 48–92 % progress band.
            pct = 48 + int(step / max(num_steps, 1) * 44)
            cb(pct)
            return callback_kwargs

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        with torch.inference_mode():
            try:
                outputs = self._triposg_pipe(
                    image=image,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    smoothing_sigma=sigma,
                    flash_octree_depth=octree_depth,
                    closing_iterations=closing_iters,
                    use_fill_holes=fill_holes,
                    callback_on_step_end=_step_cb,
                    callback_on_step_end_tensor_inputs=[],
                )
            except TypeError:
                # Older TripoSG versions don't accept callback_on_step_end.
                logger.debug(
                    "callback_on_step_end not supported — running without step progress."
                )
                outputs = self._triposg_pipe(
                    image=image,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    smoothing_sigma=sigma,
                    flash_octree_depth=octree_depth,
                    closing_iterations=closing_iters,
                    use_fill_holes=fill_holes,
                )

        mesh = outputs.meshes[0]

        # ── Step 1: Drop floating SDF artifacts ──────────────────────────────
        # TripoSG occasionally produces small disconnected fragments from the
        # marching-cubes iso-surface near the background voxels.  Keep only
        # the largest connected component.
        try:
            components = mesh.split(only_watertight=False)
            if len(components) > 1:
                mesh = max(components, key=lambda m: len(m.faces))
                logger.info("Kept largest component (%d faces, dropped %d fragments).",
                            len(mesh.faces), len(components) - 1)
        except Exception as exc:
            logger.warning("Component cleanup skipped: %s", exc)

        # ── Step 2: Pre-repair decimation ─────────────────────────────────────
        # Decimate before repair so the hole-fill algorithms work on a
        # manageable mesh.  Quadric edge collapse preserves surface detail
        # better than uniform subdivision.
        _TARGET_FACES = 500_000
        logger.info("Raw mesh: %d faces — decimating to %d.", len(mesh.faces), _TARGET_FACES)
        if len(mesh.faces) > _TARGET_FACES:
            try:
                import pymeshlab as _pml
                _ms = _pml.MeshSet()
                _ms.add_mesh(_pml.Mesh(
                    vertex_matrix=mesh.vertices.astype(np.float64),
                    face_matrix=mesh.faces.astype(np.int32),
                ))
                _ms.meshing_decimation_quadric_edge_collapse(targetfacenum=_TARGET_FACES)
                _m = _ms.current_mesh()
                mesh = trimesh.Trimesh(
                    vertices=_m.vertex_matrix(), faces=_m.face_matrix(), process=False
                )
                logger.info("Pre-repair decimation → %d faces.", len(mesh.faces))
            except Exception as exc:
                logger.warning("Decimation skipped: %s", exc)

        # ── Step 3: pymeshfix manifold repair ─────────────────────────────────
        # pymeshfix is robust at closing large holes left by the single-view
        # reconstruction (the underside of objects is unseen by TripoSG).
        try:
            import pymeshfix
            mf = pymeshfix.MeshFix(mesh.vertices, mesh.faces)
            mf.repair()
            mesh = trimesh.Trimesh(vertices=mf.points, faces=mf.faces, process=False)
            logger.info("pymeshfix hole repair done.")
        except Exception as exc:
            logger.warning("pymeshfix repair skipped: %s", exc)

        # ── Step 4: pymeshlab cleanup ─────────────────────────────────────────
        # Remove any degenerate geometry introduced by pymeshfix, then close
        # small residual holes (maxholesize=100 edges covers door-sill gaps
        # without merging legitimate open boundaries on complex shapes).
        try:
            import pymeshlab
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(
                vertex_matrix=mesh.vertices.astype(np.float64),
                face_matrix=mesh.faces.astype(np.int32),
            ))
            ms.meshing_remove_duplicate_faces()
            ms.meshing_remove_null_faces()
            ms.meshing_repair_non_manifold_edges()
            ms.meshing_close_holes(maxholesize=100)
            m = ms.current_mesh()
            mesh = trimesh.Trimesh(
                vertices=m.vertex_matrix(),
                faces=m.face_matrix(),
                process=False,
            )
            logger.info("pymeshlab repair done (%d faces).", len(mesh.faces))
        except Exception as exc:
            logger.warning("pymeshlab repair skipped: %s", exc)

        # ── Step 5: Post-repair decimation ────────────────────────────────────
        # close_holes can inflate the face count significantly (500 K → 2 M+).
        # A second decimation pass ensures the final OBJ stays at the target
        # size regardless of how much geometry the repair added.
        if len(mesh.faces) > _TARGET_FACES:
            try:
                import pymeshlab as _pml2
                _ms2 = _pml2.MeshSet()
                _ms2.add_mesh(_pml2.Mesh(
                    vertex_matrix=mesh.vertices.astype(np.float64),
                    face_matrix=mesh.faces.astype(np.int32),
                ))
                _ms2.meshing_decimation_quadric_edge_collapse(targetfacenum=_TARGET_FACES)
                _m2 = _ms2.current_mesh()
                mesh = trimesh.Trimesh(
                    vertices=_m2.vertex_matrix(), faces=_m2.face_matrix(), process=False
                )
                logger.info("Post-repair decimation → %d faces.", len(mesh.faces))
            except Exception as exc:
                logger.warning("Post-repair decimation skipped: %s", exc)

        # ── Step 6: Taubin smoothing ──────────────────────────────────────────
        # Taubin is preferred over plain Laplacian because it does not shrink
        # the mesh.  This removes the staircase/blockiness artifact that comes
        # from bfloat16 SDF quantization inside TripoSG.
        try:
            taubin_iters = 15 if is_final else 2
            trimesh.smoothing.filter_taubin(mesh, iterations=taubin_iters)
            logger.info("Taubin smoothing applied (%d iterations).", taubin_iters)
        except Exception as exc:
            logger.warning("Mesh smoothing skipped: %s", exc)

        # ── Step 7: Export ────────────────────────────────────────────────────
        # GLB: unmerge_vertices() gives every face its own vertex copy so the
        # exporter writes per-face normals → flat shading in viewers.
        # OBJ: exported from the merged mesh (smaller file, no HelixToolkit
        # int32 overflow that the unmerged version can trigger).
        glb_mesh = mesh.copy()
        glb_mesh.unmerge_vertices()
        glb_mesh.export(glb_path)
        logger.info("GLB exported → %s  (%d faces)", glb_path, len(mesh.faces))

        if obj_path:
            try:
                mesh.export(obj_path)
                logger.info("OBJ exported → %s", obj_path)
            except Exception as exc:
                logger.warning("Direct OBJ export failed (%s) — falling back to GLB→OBJ.", exc)
                self._convert_glb_to_obj(glb_path, obj_path)

    # ── GLB → OBJ conversion (viewport) ──────────────────────────────────────

    def _convert_glb_to_obj(self, glb_path: str, obj_path: str) -> None:
        """
        Convert the textured GLB to an OBJ for HelixToolkit.
        Textures/MTL are written alongside the OBJ if trimesh supports them.
        """
        try:
            import trimesh
            loaded = trimesh.load(glb_path, force="mesh")
            loaded.export(obj_path)
            logger.info("OBJ viewer copy → %s", obj_path)
        except Exception as exc:
            logger.warning(
                "GLB→OBJ conversion failed (%s) — "
                "3-D viewport will be empty but GLB export still works.",
                exc,
            )

    # ── Device setup ─────────────────────────────────────────────────────────

    def _ensure_device(self, gpu_index: int) -> None:
        if torch.cuda.is_available() and gpu_index < torch.cuda.device_count():
            new_device = torch.device(f"cuda:{gpu_index}")
        else:
            new_device = torch.device("cpu")
            if not torch.cuda.is_available():
                logger.warning(
                    "CUDA unavailable — running on CPU.  "
                    "Generation will be very slow (20-60 min per mesh)."
                )

        # If device changed, drop the cached TripoSG model
        if self._device is not None and str(self._device) != str(new_device):
            logger.info(
                "GPU changed (%s → %s) — reloading TripoSG on new device.",
                self._device, new_device,
            )
            self._triposg_pipe = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._device = new_device
