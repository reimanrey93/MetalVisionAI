"""MetalVisionAI multi-model application backend."""

import asyncio
import json
import os

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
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

VERSION = "0.2.0"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

ModelID = Literal["unet", "segformer"]

MODEL_METADATA = {
    "unet": {
        "architecture": "U-Net",
        "encoder": "ResNet34",
        "label": "U-Net ResNet34",
        "profile": "Fast Inspection"
    },
    "segformer": {
        "architecture": "SegFormer",
        "encoder": "MiT-B2",
        "label": "SegFormer-B2",
        "profile": "High Accuracy Inspection"
    }
}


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
    version=VERSION,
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
        "models_loaded": list(service().engines),
        "version": VERSION
    }


@app.get("/api/models")
def models():

    return [
        {
            "model_id": model_id,
            **MODEL_METADATA[model_id]
        }
        for model_id in service().engines
    ]


@app.get("/api/model")
def model_information(
    model: ModelID = "unet"
):

    engine = service().get_engine(model)

    result = {
        "model_id": model,

        **MODEL_METADATA[model],

        "parameters": sum(
            p.numel()
            for p in engine.model.parameters()
        ),

        "device": DEVICE,
        "input_height": engine.height,
        "input_width": engine.width,
        "classes": 4,
        "thresholds": engine.thresholds,
        "min_areas": engine.min_areas,
        "mixed_precision": engine.use_amp,
        "best_epoch": engine.best_epoch,

        "best_validation_dice":
            engine.best_validation_dice
    }

    if engine.experiment:

        path = (
            ROOT / "results" /
            engine.experiment /
            "industrial_evaluation" /
            "inspection_summary.csv"
        )

        if path.exists():

            metrics = pd.read_csv(path)

            test = metrics[
                (metrics["split"] == "test") &
                (metrics["method"] == "calibrated")
            ]

            if not test.empty:

                result["test_metrics"] = json.loads(
                    test.iloc[0].to_json()
                )

    benchmark = (
        ROOT / "results/multimodel_benchmark" /
        "benchmark_summary.csv"
    )

    if benchmark.exists():

        df = pd.read_csv(benchmark)
        row = df[df["model"] == model]

        if not row.empty:

            result["benchmark"] = json.loads(
                row.iloc[0].to_json()
            )

    return result


@app.get("/api/statistics")
def statistics(
    model: Optional[ModelID] = None
):

    return service().storage.statistics(model)


@app.get("/api/history")
def history(
    limit: int = Query(50, ge=1, le=500),
    model: Optional[ModelID] = None
):

    return service().storage.recent(
        limit,
        model_id=model
    )


@app.post("/api/demo/next")
def demo_next(
    index: int = Query(0, ge=0),
    model: ModelID = "unet"
):

    return service().inspect_sample(
        index, model
    )


@app.post("/api/inspect")
async def inspect_image(
    file: UploadFile = File(...),
    model: ModelID = "unet"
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

        if not content:

            raise ValueError("Empty image")

        return await run_in_threadpool(
            service().inspect_upload,
            content,
            file.filename or "uploaded_image",
            model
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

        model = websocket.query_params.get(
            "model", "unet"
        )

        service().get_engine(model)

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
                index,
                model
            )

            stats = await run_in_threadpool(
                service().storage.statistics,
                model
            )

            await websocket.send_json({
                "type": "inspection",
                "source": "static_image_replay",
                "model_id": model,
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
