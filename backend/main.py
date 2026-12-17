import os
from contextlib import asynccontextmanager

# Small dense layers run best without a large BLAS worker pool.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.routes import recover_interrupted_training, router


@asynccontextmanager
async def lifespan(_app):
    recover_interrupted_training()
    yield


app = FastAPI(title="MotionForge AI", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router, prefix="/api")
