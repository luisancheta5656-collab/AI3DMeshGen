"""
Patches TripoSG/triposg/inference_utils.py with two Windows-compatibility fixes:

Fix 1 — Remove the 'diso' dependency.
  diso requires Microsoft Visual C++ Build Tools to compile a CUDA C++ extension on Windows.
  Replaced with scikit-image marching_cubes (already installed, no compilation needed).
  DiffDMC is differentiable (useful for training); we only run inference so MC is sufficient.

Fix 2 — fp16 dtype mismatch in flash_extract_geometry.
  next_points was created with dtype=torch.float32 but the VAE decoder weights are float16
  (model loaded with torch_dtype=torch.float16).  This caused a crash inside F.linear.
  Fixed by using dtype=dtype (latents.dtype) everywhere in that function.

Safe to run multiple times — idempotent.
"""

import os
import sys

BASE   = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(BASE, "TripoSG", "triposg", "inference_utils.py")

if not os.path.exists(TARGET):
    print(f"  [patch_triposg] {TARGET} not found — skipping (TripoSG not yet cloned?)")
    sys.exit(0)

txt = open(TARGET, encoding="utf-8").read()

needs_write = False

# ── Fix 1: Remove the diso import + replace DiffDMC with marching_cubes ──────
if "from diso import DiffDMC" in txt:
    txt = txt.replace("from diso import DiffDMC\n", "")

    OLD_DMC = (
        "        dmc = DiffDMC(dtype=torch.float32).to(grid_logits.device)\n"
        "        sdf = -grid_logits / octree_resolution\n"
        "        sdf = sdf.to(torch.float32).contiguous()\n"
        "        vertices, faces = dmc(sdf, deform=None, return_quads=False, normalize=False)\n"
        "        vertices = vertices.detach().cpu().numpy()\n"
        "        faces = faces.detach().cpu().numpy()[:, ::-1]        \n"
        "        vertices = vertices / (2 ** octree_depth) * bbox_size + bbox_min\n"
        "        mesh_v_f = (vertices.astype(np.float32), np.ascontiguousarray(faces))"
    )
    NEW_DMC = (
        "        # diso replaced with scikit-image marching_cubes (no MSVC/CUDA build required)\n"
        "        sdf_np = (-grid_logits / octree_resolution).float().cpu().numpy()\n"
        "        vertices, faces, _normals, _ = measure.marching_cubes(sdf_np, 0.0)\n"
        "        vertices = vertices / (2 ** octree_depth) * bbox_size + bbox_min\n"
        "        mesh_v_f = (vertices.astype(np.float32), np.ascontiguousarray(faces))"
    )
    if OLD_DMC in txt:
        txt = txt.replace(OLD_DMC, NEW_DMC)
        print("  [patch_triposg] Fix 1 applied: diso → scikit-image marching_cubes.")
        needs_write = True
    else:
        print("  [patch_triposg] WARNING: DiffDMC block not found — TripoSG may have changed upstream.")
else:
    print("  [patch_triposg] Fix 1: already applied.")

# ── Fix 2: fp16 dtype mismatch — next_points created as float32 ──────────────
OLD_DTYPE = (
    "        next_points = torch.stack(nidx, dim=1)\n"
    "        next_points = (next_points * torch.tensor(resolution, dtype=torch.float32, device=device) +\n"
    "                        torch.tensor(bbox_min, dtype=torch.float32, device=device))"
)
NEW_DTYPE = (
    "        next_points = torch.stack(nidx, dim=1)\n"
    "        # Use dtype (latents.dtype = fp16) — float32 here causes dtype mismatch in the VAE decoder\n"
    "        next_points = (next_points * torch.tensor(resolution, dtype=dtype, device=device) +\n"
    "                        torch.tensor(bbox_min, dtype=dtype, device=device))"
)
if OLD_DTYPE in txt:
    txt = txt.replace(OLD_DTYPE, NEW_DTYPE)
    print("  [patch_triposg] Fix 2 applied: next_points dtype float32 → dtype (fp16).")
    needs_write = True
elif NEW_DTYPE in txt:
    print("  [patch_triposg] Fix 2: already applied.")
else:
    print("  [patch_triposg] WARNING: next_points dtype block not found — TripoSG may have changed upstream.")

if needs_write:
    open(TARGET, "w", encoding="utf-8").write(txt)
    print("  [patch_triposg] inference_utils.py written.")
else:
    print("  [patch_triposg] No changes needed.")
