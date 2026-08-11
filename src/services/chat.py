"""Chatbot service: LLM-backed tool calling with a rule-based fallback.

Configured via environment variables (see .env.example):
  CHAT_PROVIDER  - "openai" (default), "grok" (xAI), or "groq"
  GROQ_API_KEY   - Groq key (for CHAT_PROVIDER=groq)
  GROK_API_KEY   - xAI key (for CHAT_PROVIDER=grok; also XAI_API_KEY / LLM_API_KEY)
  LLM_API_KEY    - OpenAI key
  LLM_BASE_URL   - optional override of the OpenAI-compatible base URL
  LLM_MODEL      - optional model override
When no API key is present, a lightweight rule-based responder is used.
"""

import json
import os
import re

import httpx

from src.utils.logging import logger

PROVIDERS = {
    "grok": {
        "base_url": "https://api.x.ai/v1",
        "model": "grok-4",
        "keys": ("GROK_API_KEY", "XAI_API_KEY", "LLM_API_KEY"),
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "keys": ("GROQ_API_KEY", "LLM_API_KEY"),
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "keys": ("LLM_API_KEY",),
    },
}

SYSTEM_PROMPT = (
    "You are an anime recommendation assistant embedded in an anime app. You may ONLY "
    "discuss anime, manga, and anime-related topics (recommendations, ratings, synopses, "
    "genres, studios). For anything unrelated - weather, sports, politics, programming, "
    "recipes, general news, and so on - politely reply that you can only help with anime "
    "and do not answer the actual question. Use the provided tools to look up data and "
    "give concrete, helpful answers. Keep replies short (under 120 words)."
)


def _env_or(name: str, default: str) -> str:
    """os.getenv, treating empty/whitespace values as unset."""
    value = os.getenv(name)
    return default if value is None or not value.strip() else value.strip()


class ChatService:
    def __init__(self, reco, session_store):
        self.reco = reco
        self.sessions = session_store
        self.provider = os.getenv("CHAT_PROVIDER", "openai").strip().lower()
        preset = PROVIDERS.get(self.provider, PROVIDERS["openai"])
        self.api_key = next(
            (v for name in preset["keys"] if (v := _env_or(name, ""))), ""
        )
        self.base_url = _env_or("LLM_BASE_URL", preset["base_url"]).rstrip("/")
        self.model = _env_or("LLM_MODEL", preset["model"])

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    # -------------------------------------------------------------- tool schema
    def _tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_anime",
                    "description": "Search anime by title keyword. Returns a list of matches.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search keywords"},
                            "limit": {"type": "integer", "default": 8},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_anime_info",
                    "description": "Get details about a specific anime by its MAL id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"mal_id": {"type": "integer"}},
                        "required": ["mal_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_recommendations",
                    "description": "Get personalized anime recommendations for the current user.",
                    "parameters": {
                        "type": "object",
                        "properties": {"limit": {"type": "integer", "default": 8}},
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_popular",
                    "description": "Get currently popular anime.",
                    "parameters": {
                        "type": "object",
                        "properties": {"limit": {"type": "integer", "default": 8}},
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "rate_anime",
                    "description": "Record the user's rating (1-10) for an anime by MAL id.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "mal_id": {"type": "integer"},
                            "score": {"type": "integer", "minimum": 1, "maximum": 10},
                        },
                        "required": ["mal_id", "score"],
                    },
                },
            },
        ]

    def _execute_tool(self, name: str, args: dict, profile) -> str:
        try:
            if name == "search_anime":
                return json.dumps(self.reco.search(args.get("query", ""), int(args.get("limit", 8))))
            if name == "get_anime_info":
                info = self.reco.get_anime(int(args["mal_id"]))
                return json.dumps(info or {"error": "not found"})
            if name == "get_recommendations":
                recs = self.reco.recommend_for_profile(profile, int(args.get("limit", 8)))
                return json.dumps([{k: r[k] for k in ("mal_id", "title", "reason", "score")} for r in recs])
            if name == "get_popular":
                top = self.reco.recommend_for_profile(profile, int(args.get("limit", 8)))
                return json.dumps([{"mal_id": r["mal_id"], "title": r["title"], "popularity": r["popularity"]} for r in top])
            if name == "rate_anime":
                ok = profile.rate(int(args["mal_id"]), int(args["score"]))
                title = self.reco.rows.get(int(args["mal_id"]), {}).get("title", args["mal_id"])
                return json.dumps({"ok": ok, "title": title})
        except Exception as e:  # noqa: BLE001
            return json.dumps({"error": str(e)})
        return json.dumps({"error": f"unknown tool {name}"})

    # --------------------------------------------------------------- LLM chat
    def chat(self, messages: list[dict], profile) -> dict:
        """messages: [{'role': 'user'|'assistant', 'content': str}]."""
        if not self.enabled:
            return self._fallback(messages, profile)

        payload_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        payload_messages.extend(messages)
        payload = {
            "model": self.model,
            "messages": payload_messages,
            "tools": self._tools(),
            "tool_choice": "auto",
            "temperature": 0.4,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        try:
            for _ in range(4):  # cap tool-call rounds
                resp = httpx.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers, json=payload, timeout=30,
                )
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]

                if not msg.get("tool_calls"):
                    return {"reply": msg.get("content") or "", "mode": "llm"}

                payload_messages.append(msg)
                for tc in msg["tool_calls"]:
                    fn = tc["function"]
                    name, args = fn["name"], json.loads(fn.get("arguments") or "{}")
                    result = self._execute_tool(name, args, profile)
                    payload_messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result,
                    })
                payload["messages"] = payload_messages

            return {"reply": "I ran out of steps, but feel free to ask again.", "mode": "llm"}
        except httpx.HTTPStatusError as e:
            logger.warning("LLM HTTP error: %s", e)
            return self._fallback(messages, profile, reason=str(e))
        except Exception as e:  # noqa: BLE001
            logger.warning("LLM chat failed (%s); using fallback", e)
            return self._fallback(messages, profile, reason=str(e))

    # --------------------------------------------------------- rule-based mode
    def _fallback(self, messages, profile, reason: str | None = None) -> dict:
        last = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        reply = self._rule_reply(last, profile)
        note = " (LLM offline - rule-based mode)" if not self.enabled else " (fallback mode)"
        return {"reply": reply + note, "mode": "rule"}

    def _rule_reply(self, text: str, profile) -> str:
        text = text.strip().lower()
        if not text:
            return ("I can only help with anime. Try: 'recommend something like One Punch Man', "
                    "'what's popular?', or 'rate Naruto 9'.")

        m = re.search(r"(?:rate|score)\s+(.+?)\s+([1-9]|10)\s*$", text)
        if m:
            raw = m.group(1).strip()
            mal_id = self.reco.resolve_title(raw)
            if mal_id is None:
                return f"I couldn't find '{raw}' in the catalog."
            profile.rate(mal_id, int(m.group(2)))
            return f"Got it! I rated **{self.reco.rows[mal_id]['title']}** a {m.group(2)}/10 and updated your recommendations."

        if "popular" in text:
            recs = self.reco.recommend_for_profile(profile, 5)
            return "Popular right now:\n- " + "\n- ".join(r["title"] for r in recs)

        m = re.search(r"(?:similar to|like|based on)\s+(.+)", text)
        if m:
            raw = m.group(1).strip()
            mal_id = self.reco.resolve_title(raw)
            if mal_id is None:
                return f"I couldn't find '{raw}' in the catalog."
            title = self.reco.rows[mal_id]["title"]
            recs = self.reco.recommend_for_title(title, 5)
            return f"If you liked **{title}**, try:\n- " + "\n- ".join(r["title"] for r in recs)

        # Generic anime-interest requests get recommendations; everything else is refused.
        if any(k in text for k in ("anime", "manga", "watch", "watchlist", "recommend", "suggest")):
            recs = self.reco.recommend_for_profile(profile, 3)
            if recs:
                return "Here are some picks for you:\n- " + "\n- ".join(r["title"] for r in recs)
            return ("No profile yet - tell me what you've watched (e.g. 'rate One Punch Man 9') "
                    "or try the survey!")

        return ("I can only help with anime! Try asking for recommendations, "
                "rating an anime, or asking what's popular.")
