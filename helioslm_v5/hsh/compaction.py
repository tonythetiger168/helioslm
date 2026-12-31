"""hsh H6: context compaction (``compaction`` plugin).

After dsh's compaction seam (docs/subsystems/compaction.md). Compaction
replaces old history with a summary *in the log*, so the rule "every
request rebuilds from the log" still holds:

  compaction/start   {turn}                         log-only lock
  compaction/summary {summary, first, last, tokens, usage}
  context/shadow     {first, last}                  hides that range
  user/message       {content: summary, source: "compaction"}
  compaction/end     {turn, error?}                 releases the lock

Inside a turn the kept part is the current turn: the shadowed range ends
just before the latest ``turn/start``, so a tool call and its result are
never split. Between turns (``compact`` by hand) everything is folded.
A ``compaction/start`` without its ``compaction/end`` (the process died
mid-way) is detectable from the log.

Automatic mode: mounted on an agent, the plugin listens to
``agent/request`` and compacts when the estimated size of the next
request passes ``threshold_tokens``. ``compact(agent)`` runs it by hand.
The summary comes from ``summarize(messages) -> (text, usage)``; the
default asks the agent's own model through ``ctx.llm``.

Reversible pruning (v5.303): a summary is lossy, but the shadowed events
stay in the append-only log, so nothing is really gone. With
``reversible`` on (the plugin default) the summary message ends with a
recovery pointer naming the shadowed seq range, and the plugin registers
a ``recall`` tool that reads those originals back from the log (a seq
range and/or a substring query, capped at ``max_chars``). The idea comes
from published long-horizon agent work (archived originals plus recovery
pointers in place of the pruned span); this is an independent
implementation on hsh's own log, not ported code.
"""
from __future__ import annotations

import json

from .session import derive_messages, register_event_type

for _t in ("compaction/start", "compaction/summary", "compaction/end"):
    register_event_type(_t)

SUMMARY_PROMPT = (
    "Summarize the conversation so far for your own later use: the task, "
    "decisions made, files and commands involved, results, and what is "
    "still open. Be specific and brief.")


def estimate_tokens(messages):
    """~4 characters per token over the JSON of the messages."""
    return len(json.dumps(messages, ensure_ascii=False)) // 4


def _cut(events, in_turn):
    """(first, last) seq range to shadow, or None if nothing new to compact.

    Inside a turn: everything model-visible before the current turn.
    Between turns (manual compaction): everything. Minus what an earlier
    compaction already shadowed; its summary message is included, so
    summaries nest. The summary is appended at the end of the log, so the
    kept part must not have surface events yet: automatic compaction only
    runs before the turn's first request (see ``compaction``)."""
    starts = [e["seq"] for e in events if e["type"] == "turn/start"]
    boundary = starts[-1] if in_turn and starts else len(events)
    done = [(e["data"]["first"], e["data"]["last"]) for e in events
            if e["type"] == "context/shadow"]
    shadowable = {"user/message", "assistant/message", "tool/result"}
    seqs = [e["seq"] for e in events
            if e["type"] in shadowable and e["seq"] < boundary
            and not any(a <= e["seq"] <= b for a, b in done)]
    return (seqs[0], seqs[-1]) if seqs else None


def _lock_open(events):
    marks = [e["type"] for e in events
             if e["type"] in ("compaction/start", "compaction/end")]
    return bool(marks) and marks[-1] == "compaction/start"


def pointer_text(first, last):
    """The recovery pointer appended to a reversible summary."""
    return (f"[Originals of this summary are kept: log seq {first}-{last}. "
            f"Call recall(first={first}, last={last}) or recall(query=...) "
            "to read exact text before relying on a detail.]")


def compact(agent, summarize=None, reversible=False):
    """Compact ``agent``'s history now. Returns the summary, or None when
    there is nothing before the current turn to compact (or it failed;
    the failure is logged on ``compaction/end``). ``reversible`` adds a
    recovery pointer for the ``recall`` tool to the summary message."""
    s = agent.session
    events = s.events
    if _lock_open(events):
        raise RuntimeError("an earlier compaction never finished (orphaned lock)")
    rng = _cut(events, s.open_turn() is not None)
    if rng is None:
        return None
    first, last = rng
    old = [m for m in derive_messages([e for e in events if e["seq"] <= last], "none")
           if m["role"] != "system"]
    s.append("compaction/start", {"turn": agent.turn})
    try:
        text, usage = (summarize or _model_summary)(agent, old)
    except Exception as exc:
        s.append("compaction/end", {"turn": agent.turn,
                                    "error": f"{type(exc).__name__}: {exc}"})
        return None
    s.append("compaction/summary", {"summary": text, "first": first, "last": last,
                                    "tokens": estimate_tokens(old), "usage": usage or {},
                                    "reversible": bool(reversible)})
    s.append("context/shadow", {"first": first, "last": last})
    content = "[Summary of earlier conversation]\n" + text
    if reversible:
        content += "\n\n" + pointer_text(first, last)
    s.append("user/message", {"content": content, "source": "compaction"})
    s.append("compaction/end", {"turn": agent.turn})
    return text


def _model_summary(agent, messages):
    req = {"header": {"config": dict(agent.config)},
           "messages": messages + [{"role": "user", "content": SUMMARY_PROMPT}]}
    out = agent._agents.ctx.llm.call(req, scope=agent.key)
    return out["content"], out["usage"]


def _render(ev):
    """One shadowed surface event as a ``#seq role: text`` line."""
    t, d = ev["type"], ev["data"]
    if t == "user/message":
        return f"#{ev['seq']} user: {d.get('content', '')}"
    if t == "assistant/message":
        m = d.get("message", {})
        line = f"#{ev['seq']} assistant: {m.get('content', '')}"
        names = [tc.get("name") or (tc.get("function") or {}).get("name") or "?"
                 for tc in m.get("tool_calls") or []]
        if names:
            line += f" [tool calls: {', '.join(names)}]"
        return line
    m = d.get("message", {})
    return f"#{ev['seq']} tool: {m.get('content', '')}"


def recall_originals(events, first=None, last=None, query=None, max_chars=8000):
    """Exact text of shadowed (compacted-away) events, from the log.

    Only events inside some ``context/shadow`` range are returned (the rest
    is model-visible anyway). ``first``/``last`` bound the seq range;
    ``query`` keeps events whose text contains it (case-insensitive).
    Output is capped at ``max_chars``; a cut says so."""
    ranges = [(e["data"]["first"], e["data"]["last"]) for e in events
              if e["type"] == "context/shadow"]
    if not ranges:
        return "Nothing has been compacted yet; the whole history is visible."
    lo = first if first is not None else min(a for a, _ in ranges)
    hi = last if last is not None else max(b for _, b in ranges)
    q = query.lower() if query else None
    lines = []
    for ev in events:
        if ev["type"] not in ("user/message", "assistant/message", "tool/result"):
            continue
        if not (lo <= ev["seq"] <= hi) or not any(a <= ev["seq"] <= b for a, b in ranges):
            continue
        line = _render(ev)
        if q and q not in line.lower():
            continue
        lines.append(line)
    if not lines:
        return "No compacted message matches that range or query."
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + (f"\n[cut at {max_chars} chars; narrow first/last "
                                 "or add a query]")
    return out


def compaction(ctx, config=None):
    """Automatic compaction for the agent this plugin is mounted on.

    Config: ``threshold_tokens`` (24000), ``summarize``, ``reversible``
    (True: recovery pointers + the ``recall`` tool), ``recall_max_chars``
    (8000)."""
    cfg = config or {}
    threshold = cfg.get("threshold_tokens", 24_000)
    summarize = cfg.get("summarize")
    reversible = cfg.get("reversible", True)
    max_chars = int(cfg.get("recall_max_chars", 8000))

    if reversible and getattr(ctx, "tools", None) is not None:
        from .tools import ToolDefinition

        def agent_of(scope):
            return next((a for a in ctx.agents._live.values() if a.key is scope), None)

        def recall_run(args, exe):
            agent = agent_of(exe.scope)
            if agent is None:
                raise RuntimeError("recall needs an agent session")
            return recall_originals(agent.session.events, args.get("first"),
                                    args.get("last"), args.get("query"), max_chars)

        ctx.tools.register(ToolDefinition(
            "recall", "Read the exact original text of conversation that was replaced "
            "by a summary (compaction). Use the seq range from the summary's recovery "
            "pointer, a query string, or both, when you need a detail the summary "
            "dropped (a number, a path, an error message, a decision).",
            {"type": "object", "properties": {
                "first": {"type": "integer", "description": "first log seq to read"},
                "last": {"type": "integer", "description": "last log seq to read"},
                "query": {"type": "string",
                          "description": "keep only messages containing this text"}},
             "additionalProperties": False}, recall_run,
            render=lambda a, v: v, concurrency_safe=True), ctx=ctx)

    def on_request(agent, config, nxt):
        events = agent.session.events
        start = max(e["seq"] for e in events if e["type"] == "turn/start")
        fresh_turn = not any(e["seq"] > start and e["type"] in
                             ("user/message", "assistant/message", "tool/result")
                             for e in events)
        # Only before the turn's first request: later, the summary would land
        # after this turn's own messages. A long tool loop inside one turn is
        # compacted at the start of the next turn.
        if fresh_turn and estimate_tokens(derive_messages(events, agent.keep_thinking)) > threshold:
            compact(agent, summarize, reversible)
        return nxt(agent, config)

    ctx.on("agent/request", on_request)


compaction.inject = ["agents", "llm", "tools"]
