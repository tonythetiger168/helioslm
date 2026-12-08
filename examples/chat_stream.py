"""Ask a running llama-server (or any OpenAI-compatible server) one question
and stream the answer to the terminal. Standard library only.

    llama-server -m helioslm-tw-26b-a4b-l24-Q4_K.gguf -c 32768 -ngl 99 --reasoning-budget 0 --port 8080 &
    python examples/chat_stream.py "請用三句話介紹台灣的夜市文化。"

The README model demo (docs/demo.gif) is a render of this request's stream.
"""
import argparse
import json
import sys
import urllib.request


def sse_text(lines):
    """Yield content deltas from OpenAI-style server-sent-event lines."""
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        for choice in json.loads(line[6:]).get("choices", []):
            text = (choice.get("delta") or {}).get("content")
            if text:
                yield text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question")
    ap.add_argument("--base", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="local")
    ap.add_argument("--max-tokens", type=int, default=400)
    args = ap.parse_args(argv)
    body = json.dumps({"model": args.model, "stream": True, "temperature": 0.3,
                       "max_tokens": args.max_tokens,
                       "messages": [{"role": "user", "content": args.question}]}).encode()
    req = urllib.request.Request(args.base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        for text in sse_text(resp):
            sys.stdout.write(text)
            sys.stdout.flush()
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
