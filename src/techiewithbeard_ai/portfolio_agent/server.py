import ipaddress
import logging
import os
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, SecretStr

from techiewithbeard_ai.schema.provider import ModelConfig
from techiewithbeard_ai.portfolio_agent.discovery import discover_mcp_tools
from techiewithbeard_ai.portfolio_agent.graph import build_portfolio_agent_graph

logger = logging.getLogger(__name__)

DEFAULT_TARGET_URL = "https://www.techiewithbeard.com"
ALLOWED_TARGET_HOSTS = {
    "techiewithbeard.com",
    "www.techiewithbeard.com",
    "vishnu-portfolio-api.onrender.com",
}


def _is_private_or_internal_host(hostname: str) -> bool:
    host = hostname.strip().lower().strip("[]")
    if not host or host in {"localhost", "0.0.0.0", "::", "::1"} or host.endswith((".local", ".internal", ".localhost")):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        return False


def _sanitize_target_url(raw_url: Optional[str]) -> str:
    if not raw_url or not isinstance(raw_url, str):
        return DEFAULT_TARGET_URL
    try:
        parsed = urlparse(raw_url.strip())
        if parsed.username or parsed.password:
            return DEFAULT_TARGET_URL
        host = (parsed.hostname or "").lower()
        is_local = not os.environ.get("RENDER") and host in {"localhost", "127.0.0.1"}
        if host in ALLOWED_TARGET_HOSTS and parsed.scheme == "https":
            return f"{parsed.scheme}://{parsed.netloc}"
        if is_local and parsed.scheme in {"http", "https"}:
            return f"{parsed.scheme}://{parsed.netloc}"
    except Exception:
        pass
    return DEFAULT_TARGET_URL


def _sanitize_openai_base_url(raw_url: Optional[str], has_custom_key: bool) -> Optional[str]:
    # Never forward server OPENAI_API_KEY to a caller-supplied base URL.
    if not has_custom_key or not raw_url or not isinstance(raw_url, str):
        return None
    try:
        parsed = urlparse(raw_url.strip())
        if parsed.scheme != "https" or parsed.username or parsed.password or not parsed.hostname:
            return None
        if _is_private_or_internal_host(parsed.hostname):
            return None
        return raw_url.strip().rstrip("/")
    except Exception:
        return None


def _sanitize_ollama_url(raw_url: Optional[str]) -> str:
    if os.environ.get("RENDER") or not raw_url or not isinstance(raw_url, str):
        return "http://localhost:11434"
    try:
        parsed = urlparse(raw_url.strip())
        host = (parsed.hostname or "").lower()
        if parsed.scheme in {"http", "https"} and host in {"localhost", "127.0.0.1"} and not parsed.username and not parsed.password:
            return f"{parsed.scheme}://{parsed.netloc}"
    except Exception:
        pass
    return "http://localhost:11434"


def _allowed_cors_origins() -> List[str]:
    origins = [
        "https://www.techiewithbeard.com",
        "https://techiewithbeard.com",
        "https://vishnu-portfolio.onrender.com",
        "https://vishnu-portfolio-api.onrender.com",
    ]
    extra = os.environ.get("ALLOWED_ORIGINS", "")
    for item in extra.split(","):
        cleaned = item.strip()
        if cleaned:
            origins.append(cleaned)
    if not os.environ.get("RENDER"):
        origins.extend(["http://localhost:4200", "http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:4200"])
    return origins


app = FastAPI(
    title="Vishnu Thankappan Portfolio LangGraph Agent",
    description="Token-efficient LangGraph multi-agent service powering MCP & portfolio queries.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "x-openai-key", "x-hf-token", "x-visitor-id", "x-session-id"],
)

MAX_FREE_PROMPTS = 3
SESSION_STORE: Dict[str, Dict[str, Any]] = {}


def get_supabase_headers():
    supabase_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("SUPABASE_ANON_KEY")
    if not supabase_key:
        return None
    return {
        "apikey": supabase_key,
        "Authorization": f"Bearer {supabase_key}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }


def check_and_update_session_quota(session_id: str, has_custom_auth: bool) -> tuple[bool, int]:
    """
    Returns (is_allowed, quota_remaining).
    If user provided custom credentials (OpenAI key or Hugging Face token), unlimited queries are granted (-1).
    Persists to Supabase table 'agent_rate_limits' when SUPABASE_URL is configured.
    """
    if has_custom_auth:
        return True, -1

    now = time.time()
    sid = session_id or "anonymous"

    # 1. Try Supabase PostgREST persistence
    supabase_url = os.environ.get("SUPABASE_URL")
    sb_headers = get_supabase_headers()

    if supabase_url and sb_headers:
        try:
            endpoint = f"{supabase_url.rstrip('/')}/rest/v1/agent_rate_limits?id=eq.{sid}&select=prompts_used"
            resp = requests.get(endpoint, headers=sb_headers, timeout=3)
            if resp.status_code == 200:
                rows = resp.json()
                prompts_used = rows[0].get("prompts_used", 0) if rows else 0
                if prompts_used >= MAX_FREE_PROMPTS:
                    return False, 0

                new_count = prompts_used + 1
                upsert_url = f"{supabase_url.rstrip('/')}/rest/v1/agent_rate_limits"
                requests.post(
                    upsert_url,
                    headers=sb_headers,
                    json={
                        "id": sid,
                        "prompts_used": new_count,
                        "last_prompt_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                    timeout=3,
                )
                return True, MAX_FREE_PROMPTS - new_count
        except Exception as e:
            print(f"Notice: Supabase quota sync ({e}). Falling back to local memory store.")

    # 2. Local in-memory fallback
    for s in list(SESSION_STORE.keys()):
        if now - SESSION_STORE[s].get("timestamp", 0) > 86400:
            SESSION_STORE.pop(s, None)

    entry = SESSION_STORE.setdefault(sid, {"prompts": 0, "timestamp": now})
    entry["timestamp"] = now

    if entry["prompts"] >= MAX_FREE_PROMPTS:
        return False, 0

    entry["prompts"] += 1
    remaining = MAX_FREE_PROMPTS - entry["prompts"]
    return True, remaining


class QueryRequest(BaseModel):
    question: str
    target_url: Optional[str] = "https://www.techiewithbeard.com"
    provider: Optional[str] = "openai"  # "openai", "hugging face", "ollama"
    chat_model: Optional[str] = None
    openai_base_url: Optional[str] = None
    ollama_url: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    references: List[str] = []
    selected_tool: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    thought_trace: List[str] = []
    quota_remaining: Optional[int] = None
    is_free_tier: bool = False
    requires_custom_key: bool = False


import gradio as gr
from techiewithbeard_ai.portfolio_agent.ui import create_gradio_ui


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "portfolio-langgraph-agent",
        "environment": os.environ.get("RENDER", "local"),
    }


@app.post("/agent/query", response_model=QueryResponse)
async def query_langgraph_agent(
    payload: QueryRequest,
    x_openai_key: Optional[str] = Header(None, alias="x-openai-key"),
    x_hf_token: Optional[str] = Header(None, alias="x-hf-token"),
    x_visitor_id: Optional[str] = Header(None, alias="x-visitor-id"),
    x_session_id: Optional[str] = Header(None, alias="x-session-id"),
    authorization: Optional[str] = Header(None),
):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    target_url = _sanitize_target_url(payload.target_url)

    # Determine custom credentials vs shared key
    custom_openai_key = x_openai_key or (
        authorization.replace("Bearer ", "").strip() if authorization and "Bearer " in authorization else None
    )
    custom_hf_token = x_hf_token
    is_ollama = (not os.environ.get("RENDER")) and ((payload.provider or "").lower() == "ollama")

    has_custom_auth = bool(custom_openai_key or custom_hf_token or is_ollama)

    # 100-character restriction is ONLY on free tier
    max_chars = 1000 if has_custom_auth else 100
    if len(question) > max_chars:
        return QueryResponse(
            answer=(
                f"Queries are limited to a maximum of 1,000 characters (your question has {len(question)} characters). Please ask a more focused question!"
                if has_custom_auth
                else f"Queries on the free demo tier are limited to a maximum of 100 characters (your question has {len(question)} characters). Connect your personal API key in Settings (⚙️) for longer queries and unlimited chats!"
            ),
            references=[],
            is_free_tier=not has_custom_auth,
        )

    session_id = x_visitor_id or x_session_id or "anonymous"

    # Check freemium session quota (3 prompts free on shared demo key)
    is_allowed, quota_remaining = check_and_update_session_quota(session_id, has_custom_auth)
    if not is_allowed:
        return QueryResponse(
            answer=(
                "✨ **You've completed your 3 free exploratory questions!**\n\n"
                "Thank you for exploring Vishnu's portfolio agent! To ensure this demo remains fast and accessible for everyone, free exploratory queries are capped at 3 per visitor.\n\n"
                "To continue chatting and exploring without any limits:\n\n"
                "1. Click **Settings (⚙️)** in the top bar (or use the banner below).\n"
                "2. Add your personal **OpenAI API Key** (`sk-...`) or free **Hugging Face Token** (`hf_...`).\n"
                "3. Your credentials stay strictly in your browser session memory and unlock **unlimited questions**.\n\n"
                f"You can also explore Vishnu's verified architecture directly at {target_url.rstrip('/')}/experience or get in touch at {target_url.rstrip('/')}/contact!"
            ),
            references=[
                f"{target_url.rstrip('/')}/experience",
                f"{target_url.rstrip('/')}/demos",
                f"{target_url.rstrip('/')}/contact",
            ],
            quota_remaining=0,
            is_free_tier=True,
            requires_custom_key=True,
        )

    provider = (payload.provider or "openai").lower()
    # On production, default to openai if an unroutable local provider was chosen
    if os.environ.get("RENDER") and provider not in ["openai", "hugging face", "huggingface"]:
        provider = "openai"

    api_key_str = custom_openai_key or os.environ.get("OPENAI_API_KEY")
    hf_token_str = custom_hf_token or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    safe_openai_base_url = _sanitize_openai_base_url(
        payload.openai_base_url,
        has_custom_key=bool(custom_openai_key),
    )
    safe_ollama_url = _sanitize_ollama_url(payload.ollama_url)

    config = ModelConfig(
        provider=provider,
        chat_model=payload.chat_model or ("gpt-4o-mini" if provider == "openai" else "Qwen/Qwen2.5-7B-Instruct"),
        openai_api_key=SecretStr(api_key_str) if api_key_str else None,
        openai_base_url=safe_openai_base_url,
        hf_token=SecretStr(hf_token_str) if hf_token_str else None,
        ollama_url=safe_ollama_url,
        temperature=0.1,
        max_new_tokens=512,
    )

    try:
        tools = discover_mcp_tools(target_url)
        graph = build_portfolio_agent_graph(config, target_url)

        initial_state = {
            "question": question,
            "target_url": target_url,
            "tools": tools,
            "selected_tool": None,
            "tool_args": {},
            "raw_data": None,
            "pruned_data": None,
            "final_answer": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "thought_trace": [f"Target URL: {target_url}", f"Provider: {provider}"],
        }

        result = graph.invoke(initial_state)

        p_tokens = result.get("prompt_tokens", 0)
        c_tokens = result.get("completion_tokens", 0)

        references = [f"{target_url.rstrip('/')}/experience", f"{target_url.rstrip('/')}/demos"]

        return QueryResponse(
            answer=result.get("final_answer", "Agent executed."),
            references=references,
            selected_tool=result.get("selected_tool"),
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            total_tokens=p_tokens + c_tokens,
            thought_trace=result.get("thought_trace", []),
            quota_remaining=quota_remaining,
            is_free_tier=not has_custom_auth,
            requires_custom_key=False,
        )
    except Exception:
        logger.exception("Agent graph execution failed")
        raise HTTPException(status_code=500, detail="Agent graph execution failed.")


# Mount Gradio interactive cockpit at root
gradio_demo = create_gradio_ui()
app = gr.mount_gradio_app(app, gradio_demo, path="/")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("techiewithbeard_ai.portfolio_agent.server:app", host="0.0.0.0", port=port, reload=True)
