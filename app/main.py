from fastapi import FastAPI

try:
    from app.router import router
except ImportError:
    from router import router

app = FastAPI(title="Gov Schemes Intent-Aware RAG API")

app.include_router(router)
