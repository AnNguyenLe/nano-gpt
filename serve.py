"""serve.py -- a small local chat-style web UI for the NumPy nanoGPT.

    python serve.py                       # loads model.ckpt if present, else untrained random weights
    python serve.py --checkpoint my.ckpt --port 8000

Then open http://127.0.0.1:8000 . Standard library only (http.server); no new dependencies.
The server binds to 127.0.0.1 by default and never touches the network otherwise.

IMPORTANT, and the UI says so: this is a tiny character-level language model, not an assistant.
It CONTINUES the text you give it. It has a context window of cfg.T characters (64 by default) and
a vocabulary of only the characters in its training corpus. Prompt + new characters can never
exceed cfg.T (there is deliberately no sliding window; see README / C8), so the server keeps the
LAST (T - max_new) characters of your prompt and tells the client what it actually used.

Endpoints:
    GET  /               the chat page (web/index.html)
    GET  /api/info       model + vocabulary + limits
    POST /api/generate   JSON body -> streamed NDJSON, one {"token": "x"} line per character,
                         then a final {"done": true, ...} line (or {"error": "..."}).
"""
from __future__ import annotations

import argparse
import json
import math
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from nanogpt import checkpoint, sampling
from nanogpt.config import DEFAULT_SEED, INT_DTYPE, ModelConfig, make_rng
from nanogpt.kv_cache import KVCache
from nanogpt.model import GPT
from nanogpt.tokenizer import DATA_DIR, load_corpus_and_tokenizer

ROOT = Path(__file__).resolve().parent
INDEX_HTML = ROOT / "web" / "index.html"
MAX_BODY_BYTES = 64 * 1024
MAX_PROMPT_CHARS_IN = 10_000  # reject absurd inputs before doing any work
DEFAULT_TRACE_TOP_N = 6


class RequestError(ValueError):
    """A client error: becomes HTTP 400 with the message in the body."""


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without any HTTP)
# ---------------------------------------------------------------------------
def sanitize_prompt(text: str, stoi: dict):
    """Drop characters the tokenizer cannot encode. Returns (clean_text, dropped_chars)."""
    clean, dropped = [], []
    for ch in text:
        (clean if ch in stoi else dropped).append(ch)
    return "".join(clean), sorted(set(dropped))


def default_max_new(cfg: ModelConfig) -> int:
    """40 characters for T<=64 (capped at T-1), scaling to 5/8 of context for larger T."""
    target = 40 if cfg.T <= 64 else (cfg.T * 5) // 8
    return min(target, cfg.T - 1)


def parse_request(body: dict, cfg: ModelConfig, stoi: dict) -> dict:
    """Validate a /api/generate body and return the normalised parameters."""
    if not isinstance(body, dict):
        raise RequestError("body must be a JSON object")
    prompt = body.get("prompt", "")
    if not isinstance(prompt, str):
        raise RequestError("prompt must be a string")
    if len(prompt) > MAX_PROMPT_CHARS_IN:
        raise RequestError(f"prompt too long (limit {MAX_PROMPT_CHARS_IN} characters before truncation)")

    def num(name, default, lo, hi, integer=False):
        v = body.get(name, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise RequestError(f"{name} must be a number")
        # json.loads accepts NaN / Infinity / 1e999: reject them BEFORE int() would raise
        if isinstance(v, float) and not math.isfinite(v):
            raise RequestError(f"{name} must be a finite number")
        if integer and int(v) != v:
            raise RequestError(f"{name} must be an integer")
        if not (lo <= v <= hi):
            raise RequestError(f"{name} must be between {lo} and {hi}")
        return int(v) if integer else float(v)

    max_new = num("max_new", default_max_new(cfg), 1, cfg.T - 1, integer=True)
    temperature = num("temperature", 0.8, 0.05, 5.0)
    greedy = body.get("greedy", False)
    if not isinstance(greedy, bool):
        raise RequestError("greedy must be true or false")
    top_k = body.get("top_k", None)
    if top_k is not None:
        top_k = num("top_k", None, 1, cfg.V, integer=True)
    seed = body.get("seed", None)
    if seed is not None:
        seed = num("seed", None, 0, 2**31 - 1, integer=True)
    trace = body.get("trace", False)
    if not isinstance(trace, bool):
        raise RequestError("trace must be true or false")
    top_n = body.get("top_n", None)
    if top_n is None:
        top_n = min(DEFAULT_TRACE_TOP_N, cfg.V)
    else:
        top_n = num("top_n", None, 1, cfg.V, integer=True)

    clean, dropped = sanitize_prompt(prompt, stoi)
    if not clean:
        raise RequestError(
            "nothing left to continue after removing characters this model does not know"
            + (f" (removed: {''.join(dropped)!r})" if dropped else "")
        )
    keep = cfg.T - max_new  # characters of prompt that fit alongside max_new new ones
    used = clean[-keep:]
    return {
        "prompt": used,
        "truncated": len(clean) - len(used),
        "dropped": dropped,
        "max_new": max_new,
        "temperature": temperature,
        "top_k": top_k,
        "greedy": greedy,
        "seed": seed,
        "trace": trace,
        "top_n": top_n,
    }


def stream_completion(model, params, tok, prompt, max_new, rng, *, temperature=0.8, top_k=None, greedy=False):
    """Yield the generated characters one at a time. Same cached decoding path as generate.py;
    for the same rng it produces exactly the same ids (tested)."""
    cfg = model.cfg
    ids = tok.encode(prompt)
    if ids.size + max_new > cfg.T:
        raise RequestError("prompt + max_new exceeds the context length")
    kv = KVCache(cfg, 1)
    logits = model.prefill(ids[None, :].astype(INT_DTYPE), params, kv)[:, -1, :]
    for i in range(max_new):
        if greedy:
            nxt = sampling.greedy(logits)
        else:
            nxt = sampling.sample(logits, rng, temperature=temperature, top_k=top_k)
        yield tok.decode(nxt)
        if i < max_new - 1:
            logits = model.forward_step(nxt[:, None].astype(INT_DTYPE), params, kv)[:, -1, :]


def _entropy_bits(probs: np.ndarray) -> float:
    p = probs[probs > 0.0]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


def build_step_trace(
    logits: np.ndarray,
    chosen_id: int,
    tok,
    *,
    step: int,
    total_steps: int,
    context_len: int,
    context_max: int,
    temperature: float,
    top_k,
    greedy: bool,
    top_n: int = DEFAULT_TRACE_TOP_N,
) -> dict:
    """Build a JSON-serializable explanation of one next-character decision.

    Pure helper: reads logits without modifying the core model, KVCache, or RNG.
    """
    raw_logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    V = raw_logits.shape[0]
    chosen_id = int(chosen_id)
    top_n = max(1, min(int(top_n), V))

    raw_probs = sampling.probabilities(raw_logits, temperature=1.0, top_k=None)
    if greedy:
        eff_probs = raw_probs
        kept_mask = np.ones(V, dtype=bool)
        sort_scores = raw_logits
        mode = "greedy"
    else:
        scaled = sampling.apply_temperature(raw_logits, temperature)
        eff_probs = sampling.probabilities(raw_logits, temperature=temperature, top_k=top_k)
        if top_k is not None:
            kept_mask = np.isfinite(sampling.apply_top_k(scaled, top_k))
        else:
            kept_mask = np.ones(V, dtype=bool)
        sort_scores = scaled
        mode = "sample"

    order = np.argsort(-sort_scores, kind="stable")
    rank_lookup = np.empty(V, dtype=INT_DTYPE)
    rank_lookup[order] = np.arange(1, V + 1, dtype=INT_DTYPE)

    shown_ids = [int(idx) for idx in order[:top_n]]
    if chosen_id not in shown_ids:
        shown_ids.append(chosen_id)

    candidates = [
        {
            "char": tok.itos[idx],
            "id": idx,
            "rank": int(rank_lookup[idx]),
            "logit": float(raw_logits[idx]),
            "raw_prob": float(raw_probs[idx]),
            "prob": float(eff_probs[idx]),
            "kept": bool(kept_mask[idx]),
            "chosen": idx == chosen_id,
        }
        for idx in shown_ids
    ]

    shown_prob_sum = float(sum(eff_probs[idx] for idx in shown_ids))
    other_prob = max(0.0, 1.0 - shown_prob_sum)
    other_count = V - len(shown_ids)

    entropy = _entropy_bits(eff_probs)
    raw_entropy = _entropy_bits(raw_probs)
    max_entropy = math.log2(V) if V > 1 else 0.0

    return {
        "step": int(step),
        "total_steps": int(total_steps),
        "context_len": int(context_len),
        "context_max": int(context_max),
        "chosen_id": chosen_id,
        "chosen_rank": int(rank_lookup[chosen_id]),
        "chosen_logit": float(raw_logits[chosen_id]),
        "chosen_prob": float(eff_probs[chosen_id]),
        "chosen_raw_prob": float(raw_probs[chosen_id]),
        "entropy_bits": entropy,
        "raw_entropy_bits": raw_entropy,
        "max_entropy_bits": max_entropy,
        "effective_choices": float(2.0 ** entropy),
        "mode": mode,
        "temperature": float(temperature),
        "top_k": top_k,
        "candidates": candidates,
        "other_prob": other_prob,
        "other_count": int(other_count),
    }


def stream_completion_with_trace(
    model,
    params,
    tok,
    prompt,
    max_new,
    rng,
    *,
    temperature=0.8,
    top_k=None,
    greedy=False,
    top_n=DEFAULT_TRACE_TOP_N,
):
    """Yield ``(char, trace_dict)`` pairs one at a time.

    Uses the exact same KV-cache decoding path and RNG draws as ``stream_completion``
    (and ``generate.py``), so the generated characters are identical for the same seed.
    """
    cfg = model.cfg
    ids = tok.encode(prompt)
    if ids.size + max_new > cfg.T:
        raise RequestError("prompt + max_new exceeds the context length")
    kv = KVCache(cfg, 1)
    logits = model.prefill(ids[None, :].astype(INT_DTYPE), params, kv)[:, -1, :]
    for i in range(max_new):
        if greedy:
            nxt = sampling.greedy(logits)
        else:
            nxt = sampling.sample(logits, rng, temperature=temperature, top_k=top_k)
        ch = tok.decode(nxt)
        trace = build_step_trace(
            logits,
            int(nxt[0]),
            tok,
            step=i + 1,
            total_steps=max_new,
            context_len=int(ids.size + i),
            context_max=cfg.T,
            temperature=temperature,
            top_k=top_k,
            greedy=greedy,
            top_n=top_n,
        )
        yield ch, trace
        if i < max_new - 1:
            logits = model.forward_step(nxt[:, None].astype(INT_DTYPE), params, kv)[:, -1, :]


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------
class ChatState:
    """Everything the handler needs; built once, shared read-only (plus one compute lock)."""

    def __init__(self, model, params, tok, *, source: str, trained: bool, corpus_source: str = "synthetic"):
        self.model = model
        self.params = params
        self.tok = tok
        self.source = source
        self.trained = trained
        self.corpus_source = corpus_source
        self.lock = threading.Lock()  # one generation at a time: NumPy is CPU-bound anyway

    def info(self) -> dict:
        c = self.model.cfg
        return {
            "source": self.source,
            "trained": self.trained,
            "corpus_source": self.corpus_source,
            "context_length": c.T,
            "vocab_size": c.V,
            "vocab": "".join(self.tok.itos),
            "config": {"L": c.L, "d": c.d, "H": c.H, "T": c.T, "V": c.V},
            "default_max_new": default_max_new(c),
        }


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")


def host_is_allowed(host_header, allowed) -> bool:
    """DNS-rebinding guard: when bound to loopback, only loopback Host names are served.
    ``allowed`` is None when the user deliberately bound a non-loopback address."""
    if allowed is None:
        return True
    if not host_header:
        return False
    name = host_header.strip().lower()
    if name.startswith("["):
        name = name.split("]", 1)[0] + "]"
    else:
        name = name.rsplit(":", 1)[0] if ":" in name else name
    return name in allowed


def make_handler(state: ChatState, allowed_hosts=None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "nanogpt-numpy"

        def log_message(self, fmt, *args):  # quiet by default
            pass

        def _send(self, code, body: bytes, ctype: str):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # client left before we could answer; nothing useful to do

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if not host_is_allowed(self.headers.get("Host"), allowed_hosts):
                return self._json(403, {"error": "forbidden host"})
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                try:
                    self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
                except OSError:
                    self._json(500, {"error": "web/index.html is missing"})
            elif path == "/api/info":
                self._json(200, state.info())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if not host_is_allowed(self.headers.get("Host"), allowed_hosts):
                return self._json(403, {"error": "forbidden host"})
            if self.path.split("?", 1)[0] != "/api/generate":
                return self._json(404, {"error": "not found"})
            # A cross-site page can only send "simple" content types without a CORS preflight, which
            # this server never answers. Requiring application/json therefore blocks cross-site POSTs.
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                return self._json(415, {"error": "Content-Type must be application/json"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._json(400, {"error": "bad Content-Length"})
            if length <= 0 or length > MAX_BODY_BYTES:
                return self._json(400, {"error": f"body must be 1..{MAX_BODY_BYTES} bytes"})
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                req = parse_request(body, state.model.cfg, state.tok.stoi)
            except (RequestError, json.JSONDecodeError, UnicodeDecodeError) as e:
                return self._json(400, {"error": str(e)})

            seed = req["seed"] if req["seed"] is not None else secrets.randbelow(2**31)
            # NDJSON stream; the connection closes at the end (HTTP/1.0 semantics).
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                with state.lock:
                    n = 0
                    if req["trace"]:
                        start = {
                            "start": True,
                            "seed": seed,
                            "used_prompt": req["prompt"],
                            "truncated": req["truncated"],
                            "dropped": req["dropped"],
                            "max_new": req["max_new"],
                        }
                        self.wfile.write((json.dumps(start) + "\n").encode("utf-8"))
                        self.wfile.flush()
                        for ch, trace in stream_completion_with_trace(
                            state.model, state.params, state.tok, req["prompt"], req["max_new"],
                            make_rng(seed), temperature=req["temperature"], top_k=req["top_k"],
                            greedy=req["greedy"], top_n=req["top_n"],
                        ):
                            self.wfile.write((json.dumps({"token": ch, "trace": trace}) + "\n").encode("utf-8"))
                            self.wfile.flush()
                            n += 1
                    else:
                        for ch in stream_completion(
                            state.model, state.params, state.tok, req["prompt"], req["max_new"],
                            make_rng(seed), temperature=req["temperature"], top_k=req["top_k"],
                            greedy=req["greedy"],
                        ):
                            self.wfile.write((json.dumps({"token": ch}) + "\n").encode("utf-8"))
                            self.wfile.flush()
                            n += 1
                done = {"done": True, "tokens": n, "seed": seed, "used_prompt": req["prompt"],
                        "truncated": req["truncated"], "dropped": req["dropped"]}
                self.wfile.write((json.dumps(done) + "\n").encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser went away mid-stream
            except Exception as e:  # report instead of a silent half-stream
                try:
                    self.wfile.write((json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n").encode("utf-8"))
                except OSError:
                    pass

    return Handler


def _resolve_data_dir(data_dir_arg: str | Path | None, checkpoint_path: str | Path | None) -> Path:
    if data_dir_arg is not None:
        return Path(data_dir_arg)
    if checkpoint_path:
        candidate = DATA_DIR / Path(checkpoint_path).stem
        if (candidate / "corpus.txt").exists():
            return candidate
    return DATA_DIR


def build_state(
    checkpoint_path: str | None,
    *,
    random_init_seed: int = DEFAULT_SEED,
    data_dir: str | Path | None = None,
) -> ChatState:
    resolved_dir = _resolve_data_dir(data_dir, checkpoint_path)
    corpus_info, tok = load_corpus_and_tokenizer(resolved_dir)
    if checkpoint_path and Path(checkpoint_path).exists():
        try:
            cfg, params, _ = checkpoint.load(checkpoint_path)
        except (OSError, ValueError) as e:
            raise SystemExit(f"cannot load checkpoint {str(checkpoint_path)!r}: {e}")
        if cfg.V != tok.vocab_size:
            raise SystemExit(f"checkpoint vocab {cfg.V} does not match the corpus tokenizer {tok.vocab_size}")
        return ChatState(GPT(cfg), params, tok, source=str(checkpoint_path), trained=True,
                         corpus_source=corpus_info.source)
    cfg = ModelConfig(V=tok.vocab_size)
    model = GPT(cfg)
    return ChatState(model, model.init_params(make_rng(random_init_seed)), tok,
                     source="random initialisation (untrained)", trained=False,
                     corpus_source=corpus_info.source)


class _HTTPServer(ThreadingHTTPServer):
    request_queue_size = 64  # avoid macOS default backlog=5 resets under concurrent bursts


def make_server(state: ChatState, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    allowed = LOOPBACK_HOSTS if host in ("127.0.0.1", "localhost", "::1") else None
    return _HTTPServer((host, port), make_handler(state, allowed))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Local chat-style web UI for the NumPy nanoGPT.")
    ap.add_argument("--checkpoint", default="model.ckpt", help="checkpoint to load (default: model.ckpt)")
    ap.add_argument("--data-dir", metavar="DIR", default=None,
                    help="directory containing corpus.txt (default: data/, or data/<ckpt-stem>/ if present)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    state = build_state(args.checkpoint, data_dir=args.data_dir)
    server = make_server(state, args.host, args.port)
    c = state.model.cfg
    print(f"model: {state.source} | L={c.L} d={c.d} H={c.H} T={c.T} V={c.V}")
    if not state.trained:
        print(f"NOTE: {args.checkpoint!r} not found, serving UNTRAINED weights (output will be noise).")
        print("      Train one first:  python -u train.py --save model.ckpt")
    print(f"open http://{args.host}:{server.server_address[1]}   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
