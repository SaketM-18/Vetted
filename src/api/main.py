import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse
from starlette.staticfiles import StaticFiles
from src.api.routes import router as api_router
from src.config import settings

app = FastAPI(
    title="Elip Conversational Job Search & Two-Way Trust Engine",
    description=(
        "Hybrid Search (BM25 + pgvector + RRF) and Two-Way Trust Engine for CS Tech Internships in India. "
        "Provides candidate protection against ghost/scam listings and employer protection via resume faithfulness."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web", "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Include API Router
app.include_router(api_router)


@app.get("/", response_class=FileResponse)
def serve_ui():
    """Serves the modern, interactive Single-Page Application (SPA) UI."""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Elip Two-Way Trust API is active. UI not found.", "docs": "/docs"}


@app.get("/app", response_class=FileResponse)
def serve_ui_alias():
    """Alias to serve the UI."""
    return serve_ui()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
