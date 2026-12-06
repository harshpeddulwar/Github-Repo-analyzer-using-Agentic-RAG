"""
FastAPI Backend Server for GitHub Repo Analyzer
Connects Vanilla HTML/CSS/JS frontend to the Agentic RAG Pipeline.
"""

import os
import sys
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

# Load environment variables (.env)
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from config_loader import load_config
from src.cloning import clone_repository, walk_repository, repo_id_from_path, REPO_DIR
from src.parsing import load_and_chunk_repository
from src.embedding import EmbeddingPipe
from src.VectorDB import QdrantStore
from src.logger import get_logger, get_recent_logs, LOG_FILE
from agents.orchestrator_agent import OrchestratorAgent

logger = get_logger("fastapi_server")

app = FastAPI(
    title="GitHub Repo Analyzer API",
    description="Agentic RAG Backend API with FastAPI",
    version="1.0.0"
)

# CORS middleware for development and local access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global State & Lazy Resource Singletons
# ---------------------------------------------------------------------------
class AppState:
    config: Optional[dict] = None
    embedder: Optional[EmbeddingPipe] = None
    vector_db: Optional[QdrantStore] = None
    orchestrator: Optional[OrchestratorAgent] = None
    active_repo_path: Optional[str] = None
    active_repo_name: Optional[str] = None
    qa_history: List[Dict[str, Any]] = []

state = AppState()

def get_config():
    if state.config is None:
        state.config = load_config()
    return state.config

def get_embedder():
    if state.embedder is None:
        cfg = get_config()
        state.embedder = EmbeddingPipe(
            model_name=cfg["embedding"]["model"],
            batch_size=cfg["embedding"]["batch_size"],
        )
    return state.embedder

def get_vector_db():
    if state.vector_db is None:
        cfg = get_config()
        vcfg = cfg["vector_db"]
        state.vector_db = QdrantStore(
            collection_name=vcfg["collection_name"],
            vector_size=vcfg["vector_size"],
            url=vcfg["url"],
            path=vcfg["path"],
        )
    return state.vector_db

def get_or_create_orchestrator(repo_path: str):
    cfg = get_config()
    embedder = get_embedder()
    vector_db = get_vector_db()
    llm_model = cfg["llm"]["model"]
    state.orchestrator = OrchestratorAgent(
        repo_path=repo_path,
        embedder=embedder,
        vector_db=vector_db,
        model=llm_model,
        repo_id=repo_id_from_path(repo_path),
        config=cfg,
    )
    return state.orchestrator

def init_default_repo():
    """Detect if an existing repo exists in repos/ and set as default."""
    if os.path.exists(REPO_DIR):
        existing = [
            d for d in os.listdir(REPO_DIR)
            if os.path.isdir(os.path.join(REPO_DIR, d)) and not d.startswith(".")
        ]
        if existing and not state.active_repo_name:
            default_repo = existing[0]
            state.active_repo_name = default_repo
            state.active_repo_path = os.path.join(REPO_DIR, default_repo)
            try:
                get_or_create_orchestrator(state.active_repo_path)
            except Exception as e:
                logger.warning("Could not auto-initialize orchestrator for default repo: %s", e)

# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------
class IngestRequest(BaseModel):
    repo_url: str
    reindex: bool = True

class SelectRepoRequest(BaseModel):
    repo_name: str

class QueryRequest(BaseModel):
    query: str

# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/status")
async def get_status():
    """Returns active repo, vector counts, model info, and existing repos."""
    init_default_repo()
    cfg = get_config()
    
    total_vectors = 0
    repo_vectors = 0
    try:
        vdb = get_vector_db()
        total_vectors = vdb.count()
        if state.active_repo_name:
            repo_vectors = vdb.count(state.active_repo_name)
    except Exception as e:
        logger.warning("Vector DB count failed: %s", e)

    existing_repos = []
    if os.path.exists(REPO_DIR):
        existing_repos = [
            d for d in os.listdir(REPO_DIR)
            if os.path.isdir(os.path.join(REPO_DIR, d)) and not d.startswith(".")
        ]

    return {
        "status": "online",
        "active_repo_name": state.active_repo_name,
        "active_repo_path": state.active_repo_path,
        "repo_vectors": repo_vectors,
        "total_vectors": total_vectors,
        "existing_repos": existing_repos,
        "llm_model": cfg.get("llm", {}).get("model", ""),
        "embedding_model": cfg.get("embedding", {}).get("model", "")
    }

@app.get("/api/repos")
async def list_repos():
    """List all available cloned repos in repos/ with vector counts."""
    vdb = get_vector_db()
    repos_info = []
    if os.path.exists(REPO_DIR):
        for d in os.listdir(REPO_DIR):
            full_path = os.path.join(REPO_DIR, d)
            if os.path.isdir(full_path) and not d.startswith("."):
                is_indexed = False
                count = 0
                try:
                    is_indexed = vdb.has_repo(d)
                    count = vdb.count(d)
                except Exception:
                    pass
                repos_info.append({
                    "name": d,
                    "path": full_path,
                    "is_active": (d == state.active_repo_name),
                    "is_indexed": is_indexed,
                    "vectors": count
                })
    return {"repos": repos_info}

@app.post("/api/select-repo")
async def select_repo(req: SelectRepoRequest):
    """Switch active repo to an already cloned repo."""
    target_name = req.repo_name.strip()
    target_path = os.path.join(REPO_DIR, target_name)
    if not os.path.isdir(target_path):
        raise HTTPException(status_code=404, detail=f"Repository '{target_name}' not found.")

    state.active_repo_name = target_name
    state.active_repo_path = target_path
    state.qa_history = []
    
    try:
        get_or_create_orchestrator(target_path)
    except Exception as e:
        logger.error("Failed to initialize orchestrator: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    vdb = get_vector_db()
    is_indexed = vdb.has_repo(target_name)
    vectors = vdb.count(target_name)

    return {
        "success": True,
        "repo_name": target_name,
        "repo_path": target_path,
        "is_indexed": is_indexed,
        "vectors": vectors,
        "message": f"Active repository set to {target_name}."
    }

@app.post("/api/ingest")
async def ingest_repo(req: IngestRequest):
    """Clone, chunk AST, generate embeddings, and store in Qdrant."""
    target = req.repo_url.strip()
    if not target:
        raise HTTPException(status_code=400, detail="Repository URL or name cannot be empty.")

    logger.info("Starting ingestion for: %s (reindex=%s)", target, req.reindex)

    # 1. Resolve or clone repository
    if target.startswith("http://") or target.startswith("https://"):
        local_path = clone_repository(target)
        if not local_path:
            raise HTTPException(status_code=400, detail=f"Failed to clone repository from '{target}'.")
        repo_name = os.path.basename(os.path.normpath(local_path))
    else:
        if os.path.isdir(os.path.join(REPO_DIR, target)):
            local_path = os.path.join(REPO_DIR, target)
            repo_name = target
        elif os.path.isdir(target):
            local_path = os.path.abspath(target)
            repo_name = os.path.basename(os.path.normpath(local_path))
        else:
            raise HTTPException(status_code=404, detail=f"Local repository path '{target}' not found.")

    embedder = get_embedder()
    vector_db = get_vector_db()
    vector_db.ensure_collection()

    upserted_count = 0
    removed_count = 0
    chunks_count = 0

    if req.reindex:
        logger.info("Parsing AST chunks for %s ...", local_path)
        chunks = load_and_chunk_repository(local_path)
        chunks_count = len(chunks)
        if chunks:
            logger.info("Generating embeddings for %d chunks ...", chunks_count)
            enriched = embedder.embed_chunks(chunks, repo_id=repo_name)
            logger.info("Upserting %d points into Qdrant ...", len(enriched))
            upserted_count = vector_db.upsert(enriched)
            removed_count = vector_db.delete_stale(
                repo_name, keep_ids=[c["chunk_id"] for c in enriched]
            )
            logger.info("Indexed %d chunks for %s (%d stale removed)", upserted_count, repo_name, removed_count)
    else:
        if not vector_db.has_repo(repo_name):
            logger.warning("Repo %s has no vectors yet in Qdrant.", repo_name)

    state.active_repo_name = repo_name
    state.active_repo_path = local_path
    state.qa_history = []
    get_or_create_orchestrator(local_path)

    total_vectors = vector_db.count(repo_name)

    return {
        "success": True,
        "repo_name": repo_name,
        "repo_path": local_path,
        "chunks_indexed": upserted_count or chunks_count,
        "stale_removed": removed_count,
        "total_vectors": total_vectors,
        "message": f"Successfully processed repository: {repo_name}"
    }

@app.post("/api/query")
async def answer_query(req: QueryRequest):
    """Executes multi-agent question answering on the active repository."""
    user_query = req.query.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if not state.active_repo_path:
        raise HTTPException(status_code=400, detail="No active repository loaded. Please ingest or select a repo first.")

    if state.orchestrator is None:
        get_or_create_orchestrator(state.active_repo_path)

    try:
        logger.info("Agentic RAG query: %s", user_query)
        result = state.orchestrator.answer(user_query)

        history_item = {
            "query": user_query,
            "answer": result.get("answer", ""),
            "plan": result.get("plan", {}),
            # "verification": result.get("verification", {}),
            "evidence": result.get("evidence", ""),
            "sub_results": result.get("sub_results", [])
        }
        state.qa_history.append(history_item)

        return {
            "success": True,
            "query": user_query,
            "answer": result.get("answer", "No answer generated."),
            "evidence": result.get("evidence", ""),
            "plan": result.get("plan", {}),
            # "verification": result.get("verification", {}),
            "sub_results": result.get("sub_results", [])
        }
    except Exception as e:
        logger.error("Query failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/repo-details")
async def get_repo_details():
    """Returns file tree and statistics for active repository."""
    if not state.active_repo_path or not os.path.exists(state.active_repo_path):
        return {
            "active": False,
            "name": None,
            "files": [],
            "total_files": 0,
            "total_lines": 0,
            "languages": {}
        }

    files = walk_repository(state.active_repo_path)
    file_list = []
    total_lines = 0
    language_counts = {}

    for f in files:
        rel = os.path.relpath(f, state.active_repo_path).replace("\\", "/")
        ext = os.path.splitext(f)[1].lower()
        lines = 0
        try:
            with open(f, "rb") as fh:
                lines = sum(1 for _ in fh)
        except OSError:
            pass
        total_lines += lines
        language_counts[ext] = language_counts.get(ext, 0) + 1

        file_list.append({
            "path": rel,
            "name": os.path.basename(f),
            "extension": ext,
            "lines": lines
        })

    vdb = get_vector_db()
    vector_count = 0
    try:
        vector_count = vdb.count(state.active_repo_name)
    except Exception:
        pass

    return {
        "active": True,
        "name": state.active_repo_name,
        "path": state.active_repo_path,
        "total_files": len(file_list),
        "total_lines": total_lines,
        "vectors": vector_count,
        "languages": language_counts,
        "files": file_list[:250]
    }

@app.get("/api/history")
async def get_history():
    return {"history": state.qa_history}

@app.post("/api/history/clear")
async def clear_history():
    state.qa_history = []
    if state.orchestrator:
        state.orchestrator.history = []
    return {"success": True, "message": "History cleared"}

@app.get("/api/logs")
async def get_logs():
    logs = get_recent_logs(limit=150)
    return {"logs": logs}

# ---------------------------------------------------------------------------
# Static Web App Mount (HTML, CSS, JS)
# ---------------------------------------------------------------------------
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="web_root")

if __name__ == "__main__":
    import uvicorn
    init_default_repo()
    print("=" * 65)
    print("🚀 FastAPI Agentic RAG Server started!")
    print("👉 Open in browser: http://localhost:8000")
    print("=" * 65)
    uvicorn.run(app, host="0.0.0.0", port=8000)
