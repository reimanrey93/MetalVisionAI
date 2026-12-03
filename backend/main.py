"""MetalVisionAI application backend."""

import asyncio
import json
import os

from contextlib import asynccontextmanager
from pathlib import Path

import torch

from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect
)

from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.services.inspection_service import (
    InspectionService
)


ROOT = Path(os.getenv(
    "METALVISION_ROOT",
    "/DATA/ralfonso/MetalVisionAI"
))

DEVICE = os.getenv(
    "METALVISION_DEVICE",
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):

    print("Loading MetalVisionAI inference service...")

    app.state.service = InspectionService(
        ROOT, DEVICE
    )

    print("MetalVisionAI is ready.")

    yield


app = FastAPI(
    title="MetalVisionAI",
    description="Industrial visual inspection prototype",
    version="0.1.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


def service():

    return app.state.service


@app.get("/api/health")
def health():

    return {
        "status": "online",
        "application": "MetalVisionAI",
        "device": DEVICE,
        "model_loaded": True,
        "version": "0.1.0"
    }


@app.get("/api/model")
def model_information():

    engine = service().engine

    parameters = sum(
        p.numel()
        for p in engine.model.parameters()
    )

    result = {
        "architecture": "U-Net",
        "encoder": "ResNet34",
        "parameters": parameters,
        "device": DEVICE,
        "input_height": engine.height,
        "input_width": engine.width,
        "classes": 4,
        "thresholds": engine.thresholds,
        "min_areas": engine.min_areas,
        "mixed_precision": engine.use_amp
    }

    experiment = (
        ROOT / "results" /
        "unet_resnet34_baseline_v1" /
        "industrial_evaluation" /
        "inspection_summary.csv"
    )

    if experiment.exists():

        import pandas as pd

        metrics = pd.read_csv(experiment)

        test = metrics[
            (metrics["split"] == "test") &
            (metrics["method"] == "calibrated")
        ]

        if not test.empty:
            result["test_metrics"] = json.loads(
                test.iloc[0].to_json()
            )

    return result


@app.get("/api/statistics")
def statistics():

    return service().storage.statistics()


@app.get("/api/history")
def history(
    limit: int = Query(50, ge=1, le=500)
):

    return service().storage.recent(limit)


@app.post("/api/demo/next")
def demo_next(
    index: int = Query(0, ge=0)
):

    return service().inspect_sample(index)


@app.post("/api/inspect")
async def inspect_image(
    file: UploadFile = File(...)
):

    try:

        content = await file.read(
            MAX_UPLOAD_BYTES + 1
        )

        if len(content) > MAX_UPLOAD_BYTES:

            raise HTTPException(
                status_code=413,
                detail="Maximum upload size is 10 MB"
            )

        return await run_in_threadpool(
            service().inspect_upload,
            content,
            file.filename or "uploaded_image"
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    finally:

        await file.close()


@app.websocket("/ws/inspection")
async def inspection_stream(
    websocket: WebSocket
):

    await websocket.accept()

    try:

        fps = float(
            websocket.query_params.get("fps", "2")
        )

        fps = min(max(fps, 0.5), 10.0)

        index = int(
            websocket.query_params.get("start", "0")
        )

        index = max(index, 0)

        interval = 1.0 / fps

        loop = asyncio.get_running_loop()

        while True:

            started = loop.time()

            event = await run_in_threadpool(
                service().inspect_sample,
                index
            )

            stats = await run_in_threadpool(
                service().storage.statistics
            )

            await websocket.send_json({
                "type": "inspection",
                "source": "static_image_replay",
                "event": event,
                "statistics": stats
            })

            index += 1

            elapsed = loop.time() - started

            await asyncio.sleep(
                max(0, interval - elapsed)
            )

    except WebSocketDisconnect:
        pass

    except (ValueError, TypeError):
        await websocket.close(code=1008)
