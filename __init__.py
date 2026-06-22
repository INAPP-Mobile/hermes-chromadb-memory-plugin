"""ChromaDB memory plugin — MemoryProvider interface.

Semantic search and persistent memory via a ChromaDB v2 instance.

Config (env vars or ~/.hermes/chromadb.json):
  CHROMADB_URL         — ChromaDB base URL (default: http://localhost:8000)
  CHROMADB_API_TOKEN   — API token for token-based auth (optional)
  CHROMADB_USERNAME    — HTTP Basic auth username (optional)
  CHROMADB_PASSWORD    — HTTP Basic auth password (optional)
  CHROMADB_COLLECTION  — Collection name (default: hermes-memory)
  CHROMADB_USER_ID     — User identifier (default: hermes-user)
  CHROMADB_TENANT      — Tenant name (default: default_tenant)
  CHROMADB_DATABASE    — Database name (default: default_database)
  OLLAMA_URL           — Ollama base URL (default: http://localhost:11434)
  OLLAMA_MODEL         — Embedding model (default: nomic-embed-text)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Dict, List
from urllib.parse import urljoin

from agent.memory_provider import MemoryProvider
from tools.registry import tool_error

logger = logging.getLogger(__name__)

# Circuit breaker
_BREAKER_THRESHOLD = 5
_BREAKER_COOLDOWN_SECS = 120

# ── HTTP helpers ────────────────────────────────────────────────────────────

def _request(method: str, url: str, data: dict | None = None,
             headers: dict | None = None, timeout: float = 10.0) -> dict | list:
    """Thin wrapper around urllib to avoid extra dependencies."""
    import urllib.request
    import urllib.error

    _headers = {"Content-Type": "application/json"}
    if headers:
        _headers.update(headers)

    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers=_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        body_text = ""
        try:
            body_text = e.read().decode()
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code}: {body_text or e.reason}") from e
    except Exception as e:
        raise RuntimeError(f"Request failed: {e}") from e


# ── Config ──────────────────────────────────────────────────────────────────

def _load_config() -> dict:
    from hermes_constants import get_hermes_home

    config = {
        "url": os.environ.get("CHROMADB_URL", "http://localhost:8000"),
        "api_token": os.environ.get("CHROMADB_API_TOKEN", ""),
        "username": os.environ.get("CHROMADB_USERNAME", ""),
        "password": os.environ.get("CHROMADB_PASSWORD", ""),
        "collection": os.environ.get("CHROMADB_COLLECTION", "hermes-memory"),
        "user_id": os.environ.get("CHROMADB_USER_ID", "hermes-user"),
        "tenant": os.environ.get("CHROMADB_TENANT", "default_tenant"),
        "database": os.environ.get("CHROMADB_DATABASE", "default_database"),
        "ollama_url": os.environ.get("OLLAMA_URL", "http://localhost:11434"),
        "ollama_model": os.environ.get("OLLAMA_MODEL", "nomic-embed-text"),
    }

    config_path = get_hermes_home() / "chromadb.json"
    if config_path.exists():
        try:
            file_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            config.update({k: v for k, v in file_cfg.items()
                           if v is not None and v != ""})
        except Exception:
            pass

    return config


def _auth_headers(cfg: dict) -> dict:
    """Build auth headers from config."""
    if cfg.get("api_token"):
        return {"X-Chroma-Token": cfg["api_token"]}
    import base64
    if cfg.get("username") and cfg.get("password"):
        creds = base64.b64encode(
            f"{cfg['username']}:{cfg['password']}".encode()
        ).decode()
        return {"Authorization": f"Basic {creds}"}
    return {}


# ── Embedding helper ────────────────────────────────────────────────────────

def _embed_texts(texts: list[str], ollama_url: str, ollama_model: str) -> list[list[float]]:
    """Generate embeddings via Ollama /v1/embeddings endpoint."""
    url = f"{ollama_url.rstrip('/')}/v1/embeddings"
    payload = {"model": ollama_model, "input": texts}
    headers = {"Content-Type": "application/json"}

    import urllib.request
    import urllib.error

    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            data = json.loads(resp.read())
            # Return embeddings in the same order as input
            return [item["embedding"] for item in data["data"]]
    except Exception as e:
        raise RuntimeError(f"Ollama embedding failed: {e}") from e


# ── Tool schemas ────────────────────────────────────────────────────────────

PROFILE_SCHEMA = {
    "name": "chromadb_profile",
    "description": (
        "Retrieve all stored memories. Fast, no reranking. Use at conversation start."
    ),
    "parameters": {"type": "object", "properties": {}, "required": []},
}

SEARCH_SCHEMA = {
    "name": "chromadb_search",
    "description": (
        "Search memories by meaning. Returns relevant facts ranked by similarity."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "top_k": {"type": "integer", "description": "Max results (default: 10, max: 50)."},
        },
        "required": ["query"],
    },
}

CONCLUDE_SCHEMA = {
    "name": "chromadb_conclude",
    "description": (
        "Store a durable fact. Use for explicit preferences, corrections, or decisions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "conclusion": {"type": "string", "description": "The fact to store."},
        },
        "required": ["conclusion"],
    },
}


# ── MemoryProvider implementation ───────────────────────────────────────────

class ChromaDBMemoryProvider(MemoryProvider):
    """ChromaDB v2 memory with semantic search via Ollama embeddings."""

    def __init__(self):
        self._config = None
        self._collection_id = None
        self._prefetch_result = ""
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread = None
        self._sync_thread = None
        self._consecutive_failures = 0
        self._breaker_open_until = 0.0

    @property
    def name(self) -> str:
        return "chromadb"

    def is_available(self) -> bool:
        cfg = _load_config()
        url = cfg.get("url", "")
        if not url:
            return False
        try:
            _request("GET", f"{url.rstrip('/')}/api/v2/heartbeat",
                     headers=_auth_headers(cfg), timeout=5.0)
            return True
        except Exception:
            return False

    def save_config(self, values, hermes_home):
        from pathlib import Path
        config_path = Path(hermes_home) / "chromadb.json"
        existing = {}
        if config_path.exists():
            try:
                existing = json.loads(config_path.read_text())
            except Exception:
                pass
        existing.update(values)
        from utils import atomic_json_write
        atomic_json_write(config_path, existing, mode=0o600)

    def get_config_schema(self):
        return [
            {"key": "url", "description": "ChromaDB base URL", "default": "http://localhost:8000", "env_var": "CHROMADB_URL"},
            {"key": "tenant", "description": "ChromaDB tenant", "default": "default_tenant", "env_var": "CHROMADB_TENANT"},
            {"key": "database", "description": "ChromaDB database", "default": "default_database", "env_var": "CHROMADB_DATABASE"},
            {"key": "collection", "description": "Collection name", "default": "hermes-memory", "env_var": "CHROMADB_COLLECTION"},
            {"key": "user_id", "description": "User identifier", "default": "hermes-user", "env_var": "CHROMADB_USER_ID"},
            {"key": "api_token", "description": "ChromaDB API token (optional)", "secret": True, "env_var": "CHROMADB_API_TOKEN"},
            {"key": "ollama_url", "description": "Ollama base URL", "default": "http://localhost:11434", "env_var": "OLLAMA_URL"},
            {"key": "ollama_model", "description": "Ollama embedding model", "default": "nomic-embed-text", "env_var": "OLLAMA_MODEL"},
        ]

    # -- Internal helpers -----------------------------------------------------

    def _is_breaker_open(self) -> bool:
        if self._consecutive_failures < _BREAKER_THRESHOLD:
            return False
        if time.monotonic() >= self._breaker_open_until:
            self._consecutive_failures = 0
            return False
        return True

    def _record_success(self):
        self._consecutive_failures = 0

    def _record_failure(self):
        self._consecutive_failures += 1
        if self._consecutive_failures >= _BREAKER_THRESHOLD:
            self._breaker_open_until = time.monotonic() + _BREAKER_COOLDOWN_SECS

    def _api(self, method: str, path: str, data=None, timeout=10.0):
        """Make an API call to the tenant/database-scoped ChromaDB path."""
        base = self._config["url"].rstrip("/")
        tenant = self._config.get("tenant", "default_tenant")
        database = self._config.get("database", "default_database")
        url = f"{base}/api/v2/tenants/{tenant}/databases/{database}{path}"
        headers = _auth_headers(self._config)
        return _request(method, url, data=data, headers=headers, timeout=timeout)

    def _ensure_collection(self):
        """Get or create the collection, cache its ID."""
        if self._collection_id:
            return
        coll_name = self._config.get("collection", "hermes-memory")
        try:
            # Try to list existing collections first
            result = self._api("GET", "/collections")
            for c in result:
                if c.get("name") == coll_name:
                    self._collection_id = c.get("id")
                    break
        except Exception:
            pass

        if not self._collection_id:
            try:
                result = self._api("POST", "/collections", data={
                    "name": coll_name,
                    "configuration": {"embedding_function": None},
                    "get_or_create": True,
                })
                self._collection_id = result.get("id")
            except Exception:
                # Fallback: try listing again (race condition)
                result = self._api("GET", "/collections")
                for c in result:
                    if c.get("name") == coll_name:
                        self._collection_id = c.get("id")
                        break

    def _user_filter(self) -> dict:
        return {"user_id": {"$eq": self._config.get("user_id", "hermes-user")}}

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings via Ollama."""
        return _embed_texts(
            texts,
            self._config.get("ollama_url", "http://localhost:11434"),
            self._config.get("ollama_model", "nomic-embed-text"),
        )

    # -- Lifecycle -----------------------------------------------------------

    def initialize(self, session_id: str, **kwargs) -> None:
        self._config = _load_config()
        self._config["user_id"] = kwargs.get("user_id") or self._config.get("user_id", "hermes-user")
        self._collection_id = None
        try:
            self._ensure_collection()
        except Exception as e:
            logger.warning("ChromaDB collection setup failed: %s", e)

    def system_prompt_block(self) -> str:
        cfg = self._config or {}
        return (
            f"# ChromaDB Memory ({cfg.get('url', 'not configured')})\n"
            f"Active. Collection: {cfg.get('collection', 'hermes-memory')}. "
            f"User: {cfg.get('user_id', 'hermes-user')}. "
            f"Embeddings: {cfg.get('ollama_model', 'nomic-embed-text')} @ {cfg.get('ollama_url', 'not configured')}.\n"
            "Use chromadb_search to find memories, chromadb_conclude to store facts, "
            "chromadb_profile for a full overview."
        )

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=3.0)
        with self._prefetch_lock:
            result = self._prefetch_result
            self._prefetch_result = ""
        if not result:
            return ""
        return f"## ChromaDB Memory\n{result}"

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if self._is_breaker_open() or not self._collection_id:
            return

        def _run():
            try:
                self._ensure_collection()
                filter_ = self._user_filter()
                # Generate embedding for the query
                embeddings = self._embed([query])
                result = self._api("POST", f"/collections/{self._collection_id}/query", data={
                    "query_embeddings": embeddings,
                    "n_results": 5,
                    "where": filter_,
                    "include": ["documents"],
                })
                docs = (result.get("documents") or [[]])[0] if result.get("documents") else []
                if docs:
                    with self._prefetch_lock:
                        self._prefetch_result = "\n".join(f"- {d}" for d in docs)
                self._record_success()
            except Exception as e:
                self._record_failure()
                logger.debug("ChromaDB prefetch failed: %s", e)

        self._prefetch_thread = threading.Thread(target=_run, daemon=True, name="chromadb-prefetch")
        self._prefetch_thread.start()

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        if self._is_breaker_open() or not self._collection_id:
            return

        def _sync():
            try:
                self._ensure_collection()
                doc = f"User: {user_content}\nAssistant: {assistant_content}"
                doc_id = f"turn-{uuid.uuid4().hex[:12]}"
                # Generate embedding for the document
                embeddings = self._embed([doc])
                self._api("POST", f"/collections/{self._collection_id}/upsert", data={
                    "ids": [doc_id],
                    "embeddings": embeddings,
                    "documents": [doc],
                    "metadatas": [{"user_id": self._config.get("user_id", "hermes-user"),
                                   "type": "conversation"}],
                })
                self._record_success()
            except Exception as e:
                self._record_failure()
                logger.warning("ChromaDB sync failed: %s", e)

        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=5.0)
        self._sync_thread = threading.Thread(target=_sync, daemon=True, name="chromadb-sync")
        self._sync_thread.start()

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [PROFILE_SCHEMA, SEARCH_SCHEMA, CONCLUDE_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if self._is_breaker_open():
            return json.dumps({
                "error": "ChromaDB temporarily unavailable (multiple consecutive failures). Will retry automatically."
            })

        try:
            self._ensure_collection()
        except Exception as e:
            return tool_error(f"Failed to connect to ChromaDB: {e}")

        if tool_name == "chromadb_profile":
            try:
                filter_ = self._user_filter()
                result = self._api("POST", f"/collections/{self._collection_id}/get", data={
                    "where": filter_,
                    "include": ["documents"],
                })
                docs = result.get("documents") or []
                if not docs:
                    return json.dumps({"result": "No memories stored yet."})
                return json.dumps({"result": "\n".join(docs), "count": len(docs)})
            except Exception as e:
                self._record_failure()
                return tool_error(f"Failed to fetch profile: {e}")

        elif tool_name == "chromadb_search":
            query = args.get("query", "")
            if not query:
                return tool_error("Missing required parameter: query")
            top_k = min(int(args.get("top_k", 10)), 50)
            try:
                filter_ = self._user_filter()
                # Generate embedding for the query
                embeddings = self._embed([query])
                result = self._api("POST", f"/collections/{self._collection_id}/query", data={
                    "query_embeddings": embeddings,
                    "n_results": top_k,
                    "where": filter_,
                    "include": ["documents", "distances"],
                })
                docs = (result.get("documents") or [[]])[0]
                dists = (result.get("distances") or [[]])[0]
                items = []
                for i, doc in enumerate(docs):
                    score = 1.0 - float(dists[i]) if i < len(dists) else 0.0
                    items.append({"memory": doc, "score": round(score, 4)})
                if not items:
                    return json.dumps({"result": "No relevant memories found."})
                return json.dumps({"results": items, "count": len(items)})
            except Exception as e:
                self._record_failure()
                return tool_error(f"Search failed: {e}")

        elif tool_name == "chromadb_conclude":
            conclusion = args.get("conclusion", "")
            if not conclusion:
                return tool_error("Missing required parameter: conclusion")
            try:
                doc_id = f"fact-{uuid.uuid4().hex[:12]}"
                # Generate embedding for the conclusion
                embeddings = self._embed([conclusion])
                self._api("POST", f"/collections/{self._collection_id}/upsert", data={
                    "ids": [doc_id],
                    "embeddings": embeddings,
                    "documents": [conclusion],
                    "metadatas": [{"user_id": self._config.get("user_id", "hermes-user"),
                                   "type": "fact"}],
                })
                self._record_success()
                return json.dumps({"result": "Fact stored."})
            except Exception as e:
                self._record_failure()
                return tool_error(f"Failed to store: {e}")

        return tool_error(f"Unknown tool: {tool_name}")

    def shutdown(self) -> None:
        for t in (self._prefetch_thread, self._sync_thread):
            if t and t.is_alive():
                t.join(timeout=5.0)


def register(ctx) -> None:
    ctx.register_memory_provider(ChromaDBMemoryProvider())
