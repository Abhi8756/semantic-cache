from fastapi import FastAPI
from app.routes import router


app = FastAPI(
    title="Semantic Cache Search System",
    description="Lightweight semantic search with fuzzy clustering and semantic caching",
    version="1.0"
)

app.include_router(router)