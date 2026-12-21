#!/usr/bin/env python3
"""Qwen 2.5 1.5B local agent — fast, persistent memory, mobile web UI, offline self-test.
Python 3.9+ stdlib only. Requires Ollama with qwen2.5:1.5b pulled.
"""
import argparse
import ast
import http.client
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("MODEL", "qwen2.5:1.5b")
SANDBOX = os.path.abspath(os.environ.get("AGENT_SANDBOX", "./agent_workspace"))
MEMORY_FILE = os.path.join(SANDBOX, ".agent_memory.json")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "8"))
NUM_CTX = int(os.environ.get("NUM_CTX", "4096"))
NUM_PREDICT = int(os.environ.get("NUM_PREDICT", "384"))
MAX_TURNS = 8
KEEP_ALIVE = "30m"


def _log(*args):
    print(*args, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- Ollama client
class OllamaClient:
    """Persistent HTTP connection to Ollama (keep-alive) with one retry."""

    def __init__(self, url):
        u = urlparse(url if "://" in url else "http://" + url)
        self.host = u.hostname or "localhost"
        self.port = u.port or 11434
        self.conn = None

    def _connect(self):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=180)
        return self.conn

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            finally:
                self.conn = None

    def _post(self, path, payload):
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        last = None
        for _ in (1, 2):
            try:
                conn = self._connect()
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                if resp.status >= 400:
                    raise RuntimeError(
                        "Ollama HTTP %s: %s" % (resp.status, data.decode(errors="replace")[:300])
                    )
                return data
            except (http.client.HTTPException, OSError) as e:
                last = e
                self.close()
        raise RuntimeError("Cannot reach Ollama at %s: %s" % (OLLAMA_URL, last))

    def chat(self, messages):
        payload = {
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "format": "json",
            "keep_alive": KEEP_ALIVE,
            "options": {
                "temperature": 0,
                "num_ctx": NUM_CTX,
                "num_predict": NUM_PREDICT,
                "num_thread": os.cpu_count() or 4,
            },
        }
        data = json.loads(self._post("/api/chat", payload))
        return data["message"]["content"]


CLIENT = OllamaClient(OLLAMA_URL)


def call_model(messages):
    return CLIENT.chat(messages)


def warmup():
    """Load the model up front so the first prompt is fast. Optional."""
    try:
        t0 = time.time()
        CLIENT._post("/api/generate", {
            "model": MODEL, "prompt": "hi", "stream": False,
            "keep_alive": KEEP_ALIVE, "options": {"num_predict": 1, "num_ctx": NUM_CTX},
        })
        _log("model warm in %.1fs" % (time.time() - t0))
    except Exception as e:
        _log("warning: warmup failed (%s)" % e)


# ---------------------------------------------------------------- Sandbox + tools
def safe_path(path):
    p = os.path.abspath(os.path.join(SANDBOX, str(path)))
    if os.path.commonpath([SANDBOX, p]) != SANDBOX:
        raise ValueError("path escapes sandbox")
    return p


def _pow(a, b):
    if abs(b) > 1000:
        raise ValueError("exponent too large")
    return a ** b


_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Mod: lambda a, b: a % b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Pow: _pow,
}
_UNARY = {ast.UAdd: lambda x: x, ast.USub: lambda x: -x}
_FUNCS = {k: getattr(math, k) for k in
          ("sqrt", "sin", "cos", "tan", "log", "log10", "exp", "floor", "ceil", "fabs")}
_FUNCS.update({"abs": abs, "round": round, "min": min, "max": max})


def safe_eval(expr):
    expr = str(expr).strip()
    if len(expr) > 500:
        raise ValueError("expression too long")
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError("disallowed syntax: %s" % type(node).__name__)

    return ev(tree)


def t_calculator(args):
    return str(safe_eval(args.get("expression", "")))


def t_list_files(args):
    p = safe_path(args.get("path", "."))
    out = []
    for root, dirs, files in os.walk(p):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        rel = os.path.relpath(root, SANDBOX)
        for f in files:
            out.append(f if rel == "." else os.path.join(rel, f))
    return "\n".join(sorted(out)[:200]) or "(empty)"


def t_read_file(args):
    with open(safe_path(args["path"]), "r", encoding="utf-8", errors="replace") as f:
        return f.read(20000)


def t_write_file(args):
    content = str(args.get("content", ""))
    p = safe_path(args["path"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)
    return "Wrote %d chars to %s" % (len(content), args["path"])


def t_run_python(args):
    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", dir=SANDBOX,
                                      delete=False, encoding="utf-8")
    tmp.write(str(args.get("code", "")))
    tmp.close()
    try:
        r = subprocess.run([sys.executable, tmp.name], cwd=SANDBOX,
                           capture_output=True, text=True, timeout=20)
        out = (r.stdout + ("\nSTDERR:\n" + r.stderr if r.stderr else "")).strip()
        return (out or "(no output)")[:4000] + "\n[exit %d]" % r.returncode
    except subprocess.TimeoutExpired:
        return "Timed out after 20s"
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ---------------------------------------------------------------- Persistent memory
_MEM_LOCK = threading.Lock()


def _empty_memory():
    return {"facts": [], "turns": []}


def load_memory():
    with _MEM_LOCK:
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                mem = json.load(f)
            if not isinstance(mem, dict):
                raise ValueError
            mem.setdefault("facts", [])
            mem.setdefault("turns", [])
            return mem
        except (FileNotFoundError, json.JSONDecodeError, ValueError):
            return _empty_memory()


def save_memory(mem):
    with _MEM_LOCK:
        os.makedirs(SANDBOX, exist_ok=True)
        tmp = MEMORY_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(mem, f, ensure_ascii=False, indent=1)
        os.replace(tmp, MEMORY_FILE)


def add_turn(user, assistant):
    mem = load_memory()
    mem.setdefault("turns", []).append({
        "user": str(user)[:400],
        "assistant": str(assistant)[:400],
        "ts": int(time.time()),
    })
    mem["turns"] = mem["turns"][-MAX_TURNS:]
    save_memory(mem)


def t_remember(args):
    key = str(args.get("key", "")).strip()
    value = str(args.get("value", "")).strip()
    if not key:
        raise ValueError("key required")
    mem = load_memory()
    mem["facts"] = [f for f in mem.get("facts", []) if f.get("key") != key]
    mem["facts"].append({"key": key, "value": value})
    mem["facts"] = mem["facts"][-50:]
    save_memory(mem)
    return "Remembered %s = %s" % (key, value[:200])


def t_recall(args):
    q = str(args.get("query", "")).strip().lower()
    mem = load_memory()
    hits = [f for f in mem.get("facts", [])
            if q in str(f.get("key", "")).lower() or q in str(f.get("value", "")).lower()]
    if not q:
        hits = mem.get("facts", [])
    if not hits:
        return "No matching facts."
    return "\n".join("%s: %s" % (f.get("key"), f.get("value")) for f in hits[:20])


TOOLS = {
    "calculator": t_calculator,
    "list_files": t_list_files,
    "read_file": t_read_file,
    "write_file": t_write_file,
    "run_python": t_run_python,
    "remember": t_remember,
    "recall": t_recall,
}


def memory_context():
    mem = load_memory()
    lines = []
    facts = mem.get("facts", [])
    if facts:
        lines.append("Known facts (persisted from earlier sessions):")
        for f in facts[-20:]:
            lines.append("- %s: %s" % (f.get("key", ""), str(f.get("value", ""))[:200]))
    turns = mem.get("turns", [])[-3:]
    if turns:
        lines.append("Recent conversation:")
        for t in turns:
            lines.append("User: " + str(t.get("user", ""))[:200])
            lines.append("Assistant: " + str(t.get("assistant", ""))[:200])
    return "\n".join(lines)[:1500]


SYSTEM = """You are a fast local agent with tools inside a sandbox.
Reply with ONE JSON object only. No markdown, no text outside JSON.

Call a tool: {"thought":"short reason","tool":"NAME","args":{...}}
Finish:      {"thought":"done","final":"concise answer"}

Tools:
- calculator {"expression":"2+2*10"}
- list_files {"path":"."}
- read_file  {"path":"notes.txt"}
- write_file {"path":"out.txt","content":"..."}
- run_python {"code":"print(2**10)"}   (20s timeout)
- remember   {"key":"name","value":"Brian"}  (save a fact permanently)
- recall     {"query":""}                    (list or search saved facts)

Rules: one tool per reply; wait for the Observation; use tools instead of guessing;
keep thought under 12 words; finish with final when the user's goal is done."""


def build_system():
    ctx = memory_context()
    return SYSTEM + ("\n\n" + ctx if ctx else "")


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    break
    return None


# ---------------------------------------------------------------- Agent loop
def run_agent(user_prompt, verbose=True):
    messages = [
        {"role": "system", "content": build_system()},
        {"role": "user", "content": user_prompt + "\n\nReply with a JSON action."},
    ]
    for step in range(1, MAX_STEPS + 1):
        t0 = time.time()
        raw = call_model(messages)
        dt = time.time() - t0
        action = parse_json(raw)
        if not isinstance(action, dict):
            ans = raw.strip()
            add_turn(user_prompt, ans)
            if verbose:
                _log("[%d] (%.1fs) raw answer" % (step, dt))
            return ans, step
        final = action.get("final")
        if final:
            ans = str(final).strip()
            add_turn(user_prompt, ans)
            if verbose:
                _log("[%d] (%.1fs) final: %s" % (step, dt, ans))
            return ans, step
        name = action.get("tool")
        args = action.get("args") or action.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        if name not in TOOLS:
            obs = "Unknown tool %r. Valid: %s" % (name, ", ".join(TOOLS))
        else:
            try:
                obs = str(TOOLS[name](args))
            except Exception as e:
                obs = "Tool error: %s: %s" % (type(e).__name__, e)
        if verbose:
            _log("[%d] (%.1fs) %s\n    -> %s(%s)\n    <- %s" % (
                step, dt, str(action.get("thought", ""))[:80],
                name, json.dumps(args, ensure_ascii=False)[:120], obs[:240]))
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content":
            "Observation (%s):\n%s\nReply with the next JSON action or a final answer." % (name, obs[:2500])})
    add_turn(user_prompt, "(step limit reached)")
    return "(step limit reached without final answer)", MAX_STEPS


# ---------------------------------------------------------------- Web UI (mobile friendly)
WEB_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Qwen Local Agent</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#0f1117;color:#e6e6e6;display:flex;flex-direction:column;height:100dvh}
header{padding:10px 14px;background:#171a21;border-bottom:1px solid #262a35;font-weight:600}
#log{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:10px}
.msg{max-width:88%;padding:9px 12px;border-radius:14px;white-space:pre-wrap;word-break:break-word;line-height:1.35;font-size:15px}
.user{align-self:flex-end;background:#2563eb;color:#fff}
.bot{align-self:flex-start;background:#1e2330;border:1px solid #2b3140}
.meta{font-size:11px;color:#8b93a7;margin-top:4px}
#bar{display:flex;gap:8px;padding:10px;background:#171a21;border-top:1px solid #262a35;padding-bottom:calc(10px + env(safe-area-inset-bottom))}
#q{flex:1;padding:11px 12px;border-radius:12px;border:1px solid #2b3140;background:#0f1117;color:#e6e6e6;font-size:16px}
#send{padding:0 18px;border:0;border-radius:12px;background:#2563eb;color:#fff;font-size:16px;font-weight:600}
#send:disabled{opacity:.5}
</style></head><body>
<header>Qwen Local Agent</header>
<div id="log"></div>
<div id="bar"><input id="q" placeholder="Ask or command..." autocomplete="off"><button id="send">Send</button></div>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),send=document.getElementById('send');
function add(text,cls,meta){const d=document.createElement('div');d.className='msg '+cls;d.textContent=text;if(meta){const m=document.createElement('div');m.className='meta';m.textContent=meta;d.appendChild(m);}log.appendChild(d);log.scrollTop=log.scrollHeight;return d;}
add('Ready. Tools run in a sandbox on the server. Memory persists between chats.','bot');
async function ask(){const text=q.value.trim();if(!text)return;q.value='';add(text,'user');send.disabled=true;const pending=add('Thinking...','bot');try{const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:text})});const j=await r.json();pending.textContent=j.answer||j.error||'No answer';const m=document.createElement('div');m.className='meta';m.textContent=j.error?'error':((j.steps||0)+' step(s), '+(j.ms||0)+' ms');pending.appendChild(m);}catch(e){pending.textContent='Error: '+e;}finally{send.disabled=false;q.focus();}}
send.onclick=ask;q.addEventListener('keydown',e=>{if(e.key==='Enter')ask();});
</script></body></html>"""

AGENT_LOCK = threading.Lock()


class WebHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, WEB_HTML, "text/html; charset=utf-8")
        else:
            self._send(404, '{"error":"not found"}')

    def do_POST(self):
        if self.path != "/api/ask":
            self._send(404, '{"error":"not found"}')
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n) or b"{}")
            prompt = str(payload.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("empty prompt")
            t0 = time.time()
            with AGENT_LOCK:
                answer, steps = run_agent(prompt, verbose=False)
            self._send(200, json.dumps({
                "answer": answer, "steps": steps, "ms": int((time.time() - t0) * 1000)}))
        except Exception as e:
            self._send(200, json.dumps({"error": "%s: %s" % (type(e).__name__, e)}))


def serve_web(port, host="0.0.0.0"):
    os.makedirs(SANDBOX, exist_ok=True)
    warmup()
    srv = ThreadingHTTPServer((host, port), WebHandler)
    _log("Web UI: http://localhost:%d  (listening on %s:%d)" % (port, host, port))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


# ---------------------------------------------------------------- CLI modes
def interactive():
    os.makedirs(SANDBOX, exist_ok=True)
    warmup()
    print("Local agent | model=%s | sandbox=%s" % (MODEL, SANDBOX))
    print("Commands: /memory  /forget  /stats  /exit")
    while True:
        try:
            prompt = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt in ("/exit", "/quit"):
            break
        if prompt == "/memory":
            mem = load_memory()
            print(json.dumps({"facts": mem["facts"], "turns": len(mem["turns"])},
                             ensure_ascii=False, indent=1))
            continue
        if prompt == "/forget":
            save_memory(_empty_memory())
            print("memory cleared")
            continue
        if prompt == "/stats":
            print("model=%s ctx=%d predict=%d sandbox=%s" % (MODEL, NUM_CTX, NUM_PREDICT, SANDBOX))
            continue
        run_agent(prompt)
    CLIENT.close()


def once(prompt, verbose=True):
    os.makedirs(SANDBOX, exist_ok=True)
    ans, _ = run_agent(prompt, verbose=verbose)
    print(ans, flush=True)
    CLIENT.close()
    return ans


# ---------------------------------------------------------------- Offline self-test
def self_test():
    global SANDBOX, MEMORY_FILE, call_model
    old_sandbox, old_mem, orig_call = SANDBOX, MEMORY_FILE, call_model
    tmp = tempfile.mkdtemp(prefix="agent_selftest_")
    SANDBOX = tmp
    MEMORY_FILE = os.path.join(tmp, ".agent_memory.json")
    results = []

    def check(name, cond):
        ok = bool(cond)
        results.append((name, ok))
        print(("PASS  " if ok else "FAIL  ") + name)

    try:
        check("parse plain JSON", parse_json('{"a":1}') == {"a": 1})
        check("parse fenced JSON", parse_json('```json\n{"a":1}\n```') == {"a": 1})
        check("parse JSON in prose", parse_json('here {"final":"ok"} done') == {"final": "ok"})
        check("parse rejects junk", parse_json("no json here") is None)

        check("calculator arithmetic", safe_eval("2 + 3 * 4") == 14)
        check("calculator function", abs(safe_eval("sqrt(9)") - 3.0) < 1e-9)
        try:
            safe_eval("__import__('os').system('echo hacked')")
            blocked = False
        except Exception:
            blocked = True
        check("calculator blocks code execution", blocked)

        try:
            safe_path("../../etc/passwd")
            escaped = False
        except ValueError:
            escaped = True
        check("sandbox blocks path escape", escaped)

        t_write_file({"path": "selftest/note.txt", "content": "hello 42"})
        check("write_file + read_file", t_read_file({"path": "selftest/note.txt"}) == "hello 42")
        check("list_files", "selftest/note.txt" in t_list_files({}))
        out = t_run_python({"code": "print(6*7)"})
        check("run_python", "42" in out and "exit 0" in out)

        save_memory(_empty_memory())
        check("remember", "Remembered" in t_remember({"key": "color", "value": "blue"}))
        check("recall", "blue" in t_recall({"query": "col"}))
        check("recall miss", "No matching" in t_recall({"query": "nothing-here"}))
        add_turn("hello there", "hi!")
        mem = load_memory()
        check("turn saved", any(t.get("user") == "hello there" for t in mem["turns"]))
        check("memory injected into system prompt",
              "color" in build_system() and "hello there" in build_system())

        calls = {"n": 0}

        def fake_model(messages):
            calls["n"] += 1
            if calls["n"] == 1:
                return json.dumps({"thought": "need math", "tool": "calculator",
                                   "args": {"expression": "6*7"}})
            return json.dumps({"thought": "done", "final": "The answer is 42"})

        call_model = fake_model
        save_memory(_empty_memory())
        ans, steps = run_agent("what is 6*7?", verbose=False)
        check("agent loop: tool call + final", ans == "The answer is 42" and steps == 2)
        check("agent loop: persists turn",
              any(t.get("user") == "what is 6*7?" for t in load_memory()["turns"]))

        def fake_model2(messages):
            sys_prompt = messages[0]["content"]
            ok = "The answer is 42" in sys_prompt or "6*7" in sys_prompt
            return json.dumps({"thought": "done", "final": "memory ok" if ok else "memory missing"})

        call_model = fake_model2
        ans2, _ = run_agent("do you remember?", verbose=False)
        check("cross-run memory recall", ans2 == "memory ok")
    finally:
        call_model = orig_call
        SANDBOX, MEMORY_FILE = old_sandbox, old_mem
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok in results if not ok]
    print("\n%d/%d tests passed" % (len(results) - len(failed), len(results)))
    if failed:
        print("Failed: " + ", ".join(failed))
    return not failed


def main():
    ap = argparse.ArgumentParser(description="Local Qwen agent (Ollama)")
    ap.add_argument("--once", metavar="PROMPT", help="run one prompt and exit")
    ap.add_argument("--web", action="store_true", help="start mobile-friendly web UI")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--self-test", action="store_true", help="run offline tests (no model needed)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(0 if self_test() else 1)
    if args.once is not None:
        once(args.once, verbose=not args.quiet)
        return
    if args.web:
        serve_web(args.port)
        return
    interactive()


if __name__ == "__main__":
    main()
