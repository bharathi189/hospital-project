"""
FastAPI Server for Vennela Multispeciality Hospital AI Assistant
Provides REST and Streaming SSE endpoints, static asset serving, and system status.
"""

import os
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional

from knowledge_base import kb
from agent import agent

app = FastAPI(
    title="Vennela Multispeciality Hospital AI Assistant",
    description="Intelligent AI Agent for Hospital Operations, Clinical FAQs, Billing, and Insurance using Ollama & Qwen3.5",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Request models
class QueryRequest(BaseModel):
    query: str
    module_id: Optional[str] = "all"
    model: Optional[str] = None

@app.get("/api/status")
async def get_status():
    """Returns AI agent and Ollama backend status."""
    ollama_info = agent.check_ollama_status()
    modules = kb.get_modules_info()
    return {
        "status": "healthy",
        "hospital_name": "Vennela Multispeciality Hospital",
        "helpline": "+91-40-4567-8900",
        "address": "Plot 14, Banjara Hills Road No. 12, Hyderabad, Telangana - 500034",
        "ollama": ollama_info,
        "modules_count": len(modules) - 1, # excluding 'all'
        "sections_indexed": len(kb.all_sections)
    }

@app.get("/api/modules")
async def get_modules():
    """Returns available knowledge modules."""
    return {
        "modules": kb.get_modules_info()
    }

@app.get("/api/module/{module_id}")
async def get_module_data(module_id: str):
    """Returns detailed knowledge information for a specific module."""
    data = kb.get_module_data(module_id)
    if not data:
        raise HTTPException(status_code=404, detail="Module not found")
    return data

@app.post("/api/chat")
async def chat_endpoint(req: QueryRequest):
    """Executes query and returns grounded answer with sources and thinking."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    result = agent.answer_query(
        query=req.query,
        module_id=req.module_id or "all",
        model_name=req.model
    )
    return result

@app.get("/api/chat/stream")
async def chat_stream_endpoint(
    query: str = Query(..., description="The user query"),
    module_id: str = Query("all", description="Selected module ID"),
    model: Optional[str] = Query(None, description="Model to use")
):
    """Streams token-by-token response using Server-Sent Events (SSE)."""
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    return StreamingResponse(
        agent.stream_query(query=query, module_id=module_id, model_name=model),
        media_type="text/event-stream"
    )

# Mount static folder
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
async def serve_index():
    """Serves the frontend application."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Vennela Multispeciality Hospital AI Assistant API is running. UI not found."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
