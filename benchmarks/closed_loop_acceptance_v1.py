"""Offline acceptance reference, not a production integration.

Central model selection; follow existing hsh/MCP and model catalog, do not replace model weights. Next: register all real adapters with explicit provider/billing route, availability and replayable receipts. Compare direct Gemini vs intermediaries; fallback only among permitted routes.
Related work: #341.
Run: python3 benchmarks/closed_loop_acceptance_v1.py
All examples are synthetic. No network, provider, paid compute, or production data.
"""

def choose(candidates, capability, remaining_cents):
    eligible = [m for m in candidates
                if m["capability"] == capability and m["available"] is True
                and m["rights"] == "approved" and type(m["quote_cents"]) is int
                and 0 <= m["quote_cents"] <= remaining_cents]
    return min(eligible, key=lambda m: (m["quote_cents"], m["id"]))["id"] if eligible else None

def test():
    base = {"capability": "video", "available": True, "rights": "approved"}
    models = [dict(base, id="expensive", quote_cents=20),
              dict(base, id="cheap", quote_cents=5),
              dict(base, id="blocked", quote_cents=0, rights="unknown"),
              dict(base, id="unavailable", quote_cents=1, available=False)]
    assert choose(models, "video", 10) == "cheap"
    assert choose(models[::-1], "video", 10) == "cheap"
    assert choose(models, "video", 4) is None
    assert choose(models, "music", 100) is None
    assert choose([dict(base, id="bad", quote_cents=-1)], "video", 10) is None

if __name__ == "__main__":
    test()
    print("synthetic acceptance reference: PASS")
