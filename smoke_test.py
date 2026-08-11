"""
End-to-end smoke test for the Anime Recommendation API.

Run:  uv run python smoke_test.py
Requires: artifacts/ present (validated at startup).
"""

import time

from fastapi.testclient import TestClient

from main import app


def run():
    with TestClient(app) as c:
        # health
        assert c.get("/api/health").json()["status"] == "ok"

        # search
        res = c.get("/api/search", params={"q": "one punch", "limit": 5}).json()["results"]
        assert len(res) >= 3, res
        print(f"[ok] search -> {[r['title'] for r in res[:3]]}")

        # recommendations include an image_url
        img = c.get("/api/recommendations", params={"limit": 3}).json()["recommendations"]
        assert all("image_url" in r for r in img)
        assert img[0]["image_url"].startswith("http")
        print(f"[ok] image_url in recs -> {img[0]['image_url'][:40]}...")

        # default recommendations
        t0 = time.time()
        recs = c.get("/api/recommendations", params={"limit": 5}).json()["recommendations"]
        dt = time.time() - t0
        assert len(recs) == 5
        print(f"[ok] default recs ({dt*1000:.0f}ms) -> {[r['title'] for r in recs[:3]]}")

        # anime detail + related (exactly 10)
        d = c.get("/api/anime/16498").json()
        assert d["anime"]["title"] == "Shingeki no Kyojin"
        assert len(d["related"]) == 10
        assert d["anime"]["image_url"].startswith("http")
        print(f"[ok] anime detail + related (n={len(d['related'])}) -> {[r['title'] for r in d['related'][:2]]}")

        # survey -> personalized recommendations
        # "A Silent Voice" is not in the catalog -> must be rejected gracefully
        surv = c.post("/api/survey", json={"items": [
            {"title": "Violet Evergarden", "score": 10},
            {"title": "A Silent Voice", "score": 9},
        ]}).json()
        assert len(surv["accepted"]) == 1
        assert surv["rejected"] == ["A Silent Voice"]
        # rated titles are excluded from the feed: 15 requested - 1 rated = 14
        assert len(surv["recommendations"]) == 14
        print(f"[ok] survey accepted={len(surv['accepted'])} rejected={surv['rejected']}")

        t0 = time.time()
        recs = c.get("/api/recommendations", params={"limit": 5}).json()["recommendations"]
        dt = time.time() - t0
        print(f"[ok] personalized recs ({dt*1000:.0f}ms) -> {[r['title'] for r in recs[:3]]}")

        # events (implicit feedback)
        assert c.post("/api/events", json={"type": "anime_view", "mal_id": 1535}).json()["ok"]
        print("[ok] events recorded")

        # chat (rule-based when LLM_API_KEY absent)
        chat = c.post("/api/chat", json={"message": "recommend something like Naruto"}).json()
        assert "Naruto" in chat["reply"] or "rule" in chat["mode"]
        print(f"[ok] chat ({chat['mode']}) -> {chat['reply'][:60]}...")

        # chat refuses non-anime topics
        refused = c.post("/api/chat", json={"message": "what's the weather today?"}).json()
        assert "anime" in refused["reply"].lower()
        print(f"[ok] chat refuses non-anime -> {refused['reply'][:60]}...")

        # profile state includes rated titles
        prof = c.get("/api/profile").json()
        assert prof["survey_taken"] is True
        assert len(prof["rated"]) == 1
        assert "title" in prof["rated"][0]
        print(f"[ok] profile rated={[(r['title'], r['score']) for r in prof['rated']]}")

        # static frontend
        assert c.get("/").status_code == 200
        assert c.get("/css/style.css").status_code == 200
        print("[ok] frontend served")

        # legacy endpoint
        legacy = c.post("/api/recommend", json={"title": "One Punch Man"}).json()
        assert len(legacy["recommendations"]) > 0
        print(f"[ok] legacy /recommend -> {legacy['recommendations'][0]['title']}")

        # reset clears survey + interaction history
        assert c.post("/api/reset").json()["reset"]
        prof = c.get("/api/profile").json()
        assert prof["survey_taken"] is False
        assert len(prof["rated"]) == 0
        print("[ok] reset cleared profile")

        # 404s
        assert c.post("/api/recommend", json={"title": "Not a Real Anime"}).status_code == 404
        assert c.get("/api/anime/99999999").status_code == 404
        print("[ok] 404 handling")

    print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    run()
