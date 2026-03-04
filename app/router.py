from fastapi import APIRouter
from pydantic import BaseModel

try:
    from app.rag import ask_agent
except ImportError:
    from rag import ask_agent

router = APIRouter()

class QueryRequest(BaseModel):
    query: str

@router.get("/ping")
def ping():
    return {"status": "healthy"}

@router.post("/agent")
def agent(req: QueryRequest):
    return ask_agent(req.query)
