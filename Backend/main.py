#!/usr/bin/env python3
"""
AI 3D Mesh Generator — Python Backend
FastAPI server on http://127.0.0.1:8765

Launched automatically by the WPF frontend (BackendService.LaunchBackend) or
manually via start.bat for debugging.  All ML heavy-lifting lives in
core/mesh_generator.py; this file is only server wiring.
"""

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from api.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("backend")


def _suppress_win_asyncio_noise(loop, context):
    """Suppress harmless Windows asyncio races logged as ERROR.

    1. WinError 64 — WPF client dropped a connection abruptly.
    2. AssertionError in _attach — new connection arrives while the server
       socket is being torn down on restart (proactor race on Windows).
    """
    exc = context.get("exception")
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) == 64:
        return
    if isinstance(exc, AssertionError) and "proactor_events" in (
        context.get("source_traceback") or ""
    ):
        return
    msg = context.get("message", "")
    if "BaseProactorEventLoop._start_serving" in msg:
        return
    loop.default_exception_handler(context)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Install the noise suppressor on uvicorn's actual event loop (not the
    # import-time loop, which may differ on Windows with ProactorEventLoop).
    asyncio.get_event_loop().set_exception_handler(_suppress_win_asyncio_noise)
    logger.info("=" * 55)
    logger.info("  AI 3D Mesh Generator Backend  —  http://127.0.0.1:8765")
    logger.info("=" * 55)
    yield
    # Cleanup: delete any mesh/export temp folders left by this session.
    # Also triggered by the /api/shutdown endpoint (called on app close).
    import shutil
    import tempfile
    for subdir in ("ai3dmesh_outputs", "ai3dmesh_exports"):
        d = os.path.join(tempfile.gettempdir(), subdir)
        try:
            shutil.rmtree(d, ignore_errors=True)
            logger.info("Cleaned up %s", d)
        except Exception:
            pass
    logger.info("Backend shutting down.")


app = FastAPI(title="AI 3D Mesh Generator", version="1.0.0", lifespan=lifespan)

# CORS is wide-open because this server only binds to 127.0.0.1 and is
# never reachable from outside the local machine.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.get("/health")
async def health():
    """Polled by the WPF frontend to confirm the backend is ready before use."""
    return {"status": "ok", "version": "1.0.0"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8765, reload=False, log_level="info")
