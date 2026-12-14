from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field


class Features(BaseModel):
    features: list[float] = Field(min_length=4, max_length=4)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.session = ort.InferenceSession("artifacts/model.onnx", providers=["CPUExecutionProvider"])
    yield
    app.state.session = None


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"ready": app.state.session is not None}


@app.post("/predict")
def predict(item: Features):
    array = np.asarray([item.features], dtype=np.float32)
    if not np.isfinite(array).all():
        return {"error": "features должны быть конечными"}
    logits = app.state.session.run(None, {"features": array})[0]
    return {"logits": logits[0].tolist()}
