from fastapi import APIRouter
from app.schemas import QueryRequest
from core.retrieval import RetrievalEngine


router = APIRouter()

engine = RetrievalEngine()


@router.post("/query")
def query_system(request: QueryRequest):

    response = engine.query(request.query)

    return response


@router.get("/cache/stats")
def cache_stats():

    return engine.cache.stats()


@router.delete("/cache")
def clear_cache():

    engine.cache.clear()

    return {"message": "Cache cleared"}