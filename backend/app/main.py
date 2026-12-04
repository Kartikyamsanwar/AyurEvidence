import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router

log = logging.getLogger("ayurevidence")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # warm the terminology matcher and ONNX models so the first query is not slow
    try:
        from app.db.postgres import init_schema
        from app.services import embeddings
        from app.services.terminology import terminology

        init_schema()
        terminology().load()
        embeddings.embed_query("warm up")
        embeddings.rerank("warm up", ["warm up"])
    except Exception as e:  # databases may still be starting; endpoints report health individually
        log.warning("startup warm-up skipped: %s", e)
    yield


app = FastAPI(
    title="AyurEvidence API",
    description="Evidence-grounded multi-agent comparison of Ayurveda and modern medicine (research prototype).",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
