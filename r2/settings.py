"""All configuration, read once from the environment / .env. See .env.example."""
import os

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
except ImportError:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def env(name, default=""):
    v = os.environ.get(name)
    if v is None:
        return default
    v = v.split(" #")[0].strip()          # tolerate inline comments in .env
    return v if v != "" else default


# --- TigerGraph -------------------------------------------------------------
TG_HOST = env("TG_HOST")
TG_GRAPH = env("TG_GRAPH", "AgenticGraphRAG_R2")
TG_USERNAME = env("TG_USERNAME", "tigergraph")
TG_PASSWORD = env("TG_PASSWORD")
TG_SECRET = env("TG_SECRET")
TG_RESTPP_PORT = env("TG_RESTPP_PORT")
TG_GS_PORT = env("TG_GS_PORT")
TG_TIMEOUT_S = int(env("TG_TIMEOUT_S", "60"))

# --- LLM (any OpenAI-compatible endpoint) -------------------------------------
# Presets fill in the base URL; LLM_BASE_URL overrides.
LLM_PROVIDER = env("LLM_PROVIDER", "groq").lower()
_PRESETS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4.1-mini"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openai/gpt-oss-120b"),
    "anthropic": ("https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY", "claude-haiku-4-5"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY", "openai/gpt-oss-120b"),
    "ollama": ("http://localhost:11434/v1", "", "llama3.1:8b"),
    "custom": ("", "LLM_API_KEY", ""),
}
_base, _keyvar, _model = _PRESETS.get(LLM_PROVIDER, _PRESETS["custom"])
LLM_BASE_URL = env("LLM_BASE_URL", _base)
LLM_API_KEY = env("LLM_API_KEY") or (env(_keyvar) if _keyvar else "") or "none"
# Optional fallback keys for the same provider and model (comma-separated). When
# a key hits a per-day quota the client moves to the next one; the model and all
# settings stay the same, so answers are unaffected.
LLM_API_KEYS = [LLM_API_KEY] + [k.strip() for k in env("LLM_FALLBACK_KEYS", "").split(",")
                                if k.strip() and k.strip() != LLM_API_KEY]
LLM_MODEL = env("LLM_MODEL", _model)
LLM_TEMPERATURE = float(env("LLM_TEMPERATURE", "0"))
LLM_SEED = int(env("LLM_SEED", "7"))
LLM_MAX_OUTPUT_TOKENS = int(env("LLM_MAX_OUTPUT_TOKENS", "4000"))
# reasoning effort for reasoning models that accept it (gpt-oss, o-series)
LLM_REASONING_EFFORT = env("LLM_REASONING_EFFORT", "low")
# USD per 1M tokens, for metrics.json cost_usd_total
PRICE_INPUT_PER_M = float(env("PRICE_INPUT_PER_M", "0.15"))
PRICE_OUTPUT_PER_M = float(env("PRICE_OUTPUT_PER_M", "0.60"))
# client-side pacing for rate-limited tiers; 0 = off
LLM_TOKENS_PER_MINUTE = int(env("LLM_TOKENS_PER_MINUTE", "0"))

# --- agent ------------------------------------------------------------------
MAX_AGENT_ROUNDS = int(env("MAX_AGENT_ROUNDS", "5"))
TOOL_RESULT_CHAR_BUDGET = int(env("TOOL_RESULT_CHAR_BUDGET", "9000"))

# --- files ------------------------------------------------------------------
LOG_DIR = os.path.join(ROOT, env("LOG_DIR", "logs"))
TG_QUERY_LOG = os.path.join(LOG_DIR, "tigergraph_queries.jsonl")
BUILD_DIR = os.path.join(ROOT, "build")
