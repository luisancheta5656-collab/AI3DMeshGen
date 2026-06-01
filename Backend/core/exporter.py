"""
Mesh format exporter — converts an OBJ produced by the generation pipeline
to other formats (FBX, GLB, GLTF, USD) using trimesh.

Only .obj is used by the built-in viewport; other formats are for the user's
own downstream tools.  Falls back to returning the original OBJ on any error
so the export button never causes a crash.
"""

import logging
import os
import tempfile

logger = logging.getLogger(__name__)

_TRIMESH_OK = False
try:
    import trimesh
    _TRIMESH_OK = True
except ImportError:
    logger.warning("trimesh not installed — only .obj export available. pip install trimesh")

# Separate from OUTPUT_DIR so cleanup can target each folder independently
EXPORT_DIR = os.path.join(tempfile.gettempdir(), "ai3dmesh_exports")
os.makedirs(EXPORT_DIR, exist_ok=True)


class MeshExporter:

    def export(self, source_obj: str, fmt: str) -> str:
        """Convert *source_obj* to *fmt* and return the output path.

        Returns the original .obj path unchanged if:
        - fmt is already "obj"
        - trimesh is not installed
        - conversion raises an exception
        """
        fmt = fmt.lower().lstrip(".")

        if fmt == "obj":
            return source_obj

        if not _TRIMESH_OK:
            logger.warning("trimesh not installed — returning .obj fallback.")
            return source_obj

        base = os.path.splitext(os.path.basename(source_obj))[0]
        out_path = os.path.join(EXPORT_DIR, f"{base}.{fmt}")

        try:
            mesh = trimesh.load(source_obj, force="mesh")
            mesh.export(out_path)
            logger.info("Exported %s → %s", fmt.upper(), out_path)
            return out_path
        except Exception as exc:
            logger.error("Export to .%s failed: %s — returning .obj", fmt, exc)
            return source_obj
