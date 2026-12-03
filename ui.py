"""ZERO UI Local Web Workbench for local-pdf-rag.

Zero extra dependencies (Python stdlib http.server + ragpdf).
Wraps ragpdf's real offline CPU retrieval, abstention, and verbatim citation
engine with no retrieval or scoring logic invented in the UI layer.

    python ui.py --port 8000 --no-browser
"""

from __future__ import annotations

import argparse
import functools
import json
import mimetypes
import os
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from ragpdf import answer as ans
from ragpdf import chunk as ch
from ragpdf import embed as emb
from ragpdf import retrieve as ret

ROOT = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(ROOT, "ui")
DEFAULT_INDEX = os.path.join(ROOT, "index")
DEFAULT_PDF = os.path.join(ROOT, "human-nutrition-text.pdf")
FINETUNED_DIR = os.path.join(ROOT, "models", "finetuned-retriever")


def _safe_guess_type(path: str) -> str:
    """MIME lookup that never fails if Windows Registry access is restricted."""
    ext = os.path.splitext(path)[1].lower()
    table = {
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".ico": "image/x-icon",
    }
    if ext in table:
        return table[ext]
    try:
        ctype, _ = mimetypes.guess_type(path)
        return ctype or "application/octet-stream"
    except PermissionError:
        return "application/octet-stream"


class RagState:
    """Lazy-initialized state holding chunks, embeddings, BM25, and optional models.

    Nothing is loaded at module import time (respecting CLAUDE.md rule 3).
    """

    def __init__(self, index_dir: str = DEFAULT_INDEX, pdf_path: str = DEFAULT_PDF):
        self.index_dir = index_dir
        self.pdf_path = pdf_path
        self._lock = threading.Lock()
        self._loaded = False
        self.chunks: list[dict] = []
        self.base_vecs = None
        self.ft_vecs = None
        self.bm25: ret.BM25 | None = None
        self._models: dict[str, object] = {}
        self._generators: dict[str, tuple] = {}
        self._page_cache: list[str] | None = None

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self.chunks, self.base_vecs = emb.load(self.index_dir)
            self.bm25 = ret.BM25([c["text"] for c in self.chunks])
            ft_vecs_path = os.path.join(self.index_dir, "embeddings_finetuned.npy")
            if os.path.isdir(FINETUNED_DIR) and os.path.exists(ft_vecs_path):
                import numpy as np
                self.ft_vecs = np.load(ft_vecs_path)
            self._loaded = True

    def available_retrievers(self) -> list[dict]:
        self.ensure_loaded()
        out = [
            {
                "id": "bm25",
                "label": "BM25+ (Keyword · Instant CPU)",
                "kind": "sparse",
                "ready": True,
            },
            {
                "id": "dense-base",
                "label": "Dense Base (all-mpnet-base-v2)",
                "kind": "dense",
                "ready": self.base_vecs is not None,
            },
        ]
        if self.ft_vecs is not None:
            out.append(
                {
                    "id": "dense-finetuned",
                    "label": "Dense Fine-Tuned (Set A train split)",
                    "kind": "dense",
                    "ready": True,
                }
            )
        return out

    def _get_dense_model(self, retriever_id: str):
        if retriever_id not in self._models:
            if retriever_id == "dense-finetuned":
                from sentence_transformers import SentenceTransformer
                self._models[retriever_id] = SentenceTransformer(FINETUNED_DIR, device="cpu")
            else:
                self._models[retriever_id] = emb._model()
        return self._models[retriever_id]

    def _get_generator(self, model_id: str):
        if model_id not in self._generators:
            self._generators[model_id] = ans.load_generator(model_id)
        return self._generators[model_id]

    def status(self) -> dict:
        self.ensure_loaded()
        pages = [c["page"] for c in self.chunks] if self.chunks else [0]
        return {
            "chunks": len(self.chunks),
            "embedding_dim": int(self.base_vecs.shape[1]) if self.base_vecs is not None else 0,
            "page_min": int(min(pages)),
            "page_max": int(max(pages)),
            "min_score": ans.MIN_SCORE,
            "default_model": ans.MODEL_ID,
            "pdf_present": os.path.exists(self.pdf_path),
            "retrievers": self.available_retrievers(),
        }

    def samples(self) -> dict:
        in_corpus = []
        out_of_corpus = []
        q_path = os.path.join(ROOT, "eval", "questions.json")
        ooc_path = os.path.join(ROOT, "eval", "out_of_corpus.json")
        if os.path.exists(q_path):
            with open(q_path, encoding="utf-8") as f:
                data = json.load(f)
            in_corpus = [
                {
                    "query": item["query"],
                    "section": item.get("section", ""),
                    "gold_pages": item.get("gold_pages", []),
                }
                for item in data[:8]
            ]
        if os.path.exists(ooc_path):
            with open(ooc_path, encoding="utf-8") as f:
                out_of_corpus = json.load(f)[:5]
        return {"in_corpus": in_corpus, "out_of_corpus": out_of_corpus}

    def query(
        self,
        query_text: str,
        retriever_id: str = "bm25",
        k: int = 5,
        generate: bool = False,
        model_id: str = ans.MODEL_ID,
    ) -> dict:
        self.ensure_loaded()
        q = (query_text or "").strip()
        if not q:
            raise ValueError("Query must not be empty.")
        k_int = int(k)
        if k_int < 1 or k_int > len(self.chunks):
            raise ValueError(f"k must be between 1 and {len(self.chunks)}")

        t0 = time.perf_counter()
        if retriever_id == "bm25":
            idx, scores = self.bm25.top(q, k_int)
            retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
            generator, gen_reason = (None, "generation not requested")
            if generate:
                generator, gen_reason = self._get_generator(model_id or ans.MODEL_ID)

            if not idx or scores[0] <= 0.0:
                result = {
                    "answer": "The textbook does not cover this.",
                    "pages": [],
                    "scores": [],
                    "generated": False,
                    "abstained": True,
                    "reason": "BM25 top score 0.000 (no keyword overlap in corpus)",
                }
            else:
                result = ans.answer(q, self.chunks, idx, scores, generator=generator, min_score=0.0)
                if not result.get("generated"):
                    result["reason"] = "extractive baseline (BM25+ keyword retrieval)"
            if generate and generator is None:
                result["reason"] = f"{result['reason']} | generation skipped: {gen_reason}"
        else:
            vecs = self.ft_vecs if (retriever_id == "dense-finetuned" and self.ft_vecs is not None) else self.base_vecs
            model = self._get_dense_model(retriever_id)
            q_vec = emb.embed_query(q, model)
            idx, scores = ret.dense(q_vec, vecs, k_int)
            retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

            generator, gen_reason = (None, "generation not requested")
            if generate:
                generator, gen_reason = self._get_generator(model_id or ans.MODEL_ID)
            result = ans.answer(q, self.chunks, idx, scores, generator=generator, min_score=ans.MIN_SCORE)
            if generate and generator is None:
                result["reason"] = f"{result['reason']} | generation skipped: {gen_reason}"

        passages = []
        for rank, (ci, sc) in enumerate(zip(idx, scores), start=1):
            c = self.chunks[ci]
            passages.append(
                {
                    "rank": rank,
                    "chunk_index": int(ci),
                    "page": int(c["page"]),
                    "start": int(c.get("start", 0)),
                    "end": int(c.get("end", len(c["text"]))),
                    "score": round(float(sc), 4),
                    "text": c["text"],
                }
            )

        payload = dict(result)
        payload["query"] = q
        payload["retriever"] = retriever_id
        payload["retrieval_ms"] = retrieval_ms
        payload["passages"] = passages
        return payload

    def inspect_chunk(self, chunk_index: int, verify_pdf: bool = False) -> dict:
        self.ensure_loaded()
        if chunk_index < 0 or chunk_index >= len(self.chunks):
            raise IndexError(f"chunk_index {chunk_index} out of range (0..{len(self.chunks) - 1})")
        c = self.chunks[chunk_index]
        info = {
            "chunk_index": chunk_index,
            "page": int(c["page"]),
            "start": int(c.get("start", 0)),
            "end": int(c.get("end", len(c["text"]))),
            "length": len(c["text"]),
            "text": c["text"],
            "verified": None,
            "verify_note": "PDF check not requested",
        }
        if verify_pdf:
            if not os.path.exists(self.pdf_path):
                info["verify_note"] = "Source PDF not present on disk"
            else:
                if self._page_cache is None:
                    self._page_cache = ch.page_texts(self.pdf_path)
                pdf_idx = c["page"] + ch.PAGE_OFFSET
                if 0 <= pdf_idx < len(self._page_cache):
                    raw_slice = self._page_cache[pdf_idx][c["start"]:c["end"]]
                    matched = raw_slice == c["text"]
                    info["verified"] = matched
                    info["verify_note"] = (
                        f"EXACT SLICE MATCH: page_text(pdf, {c['page']})[{c['start']}:{c['end']}] == chunk['text']"
                        if matched
                        else "MISMATCH against PDF text layer"
                    )
                else:
                    info["verified"] = False
                    info["verify_note"] = f"PDF page index {pdf_idx} out of bounds"
        return info

    def verify_sample_invariant(self, sample_size: int = 25) -> dict:
        self.ensure_loaded()
        if not os.path.exists(self.pdf_path):
            return {
                "checked": 0,
                "passed": 0,
                "total_chunks": len(self.chunks),
                "ok": None,
                "note": "human-nutrition-text.pdf not found on disk",
            }
        t0 = time.perf_counter()
        if self._page_cache is None:
            self._page_cache = ch.page_texts(self.pdf_path)
        n = len(self.chunks)
        step = max(1, n // max(1, sample_size))
        indices = list(range(0, n, step))[:sample_size]
        passed = 0
        for ci in indices:
            c = self.chunks[ci]
            pdf_idx = c["page"] + ch.PAGE_OFFSET
            if 0 <= pdf_idx < len(self._page_cache):
                if self._page_cache[pdf_idx][c["start"]:c["end"]] == c["text"]:
                    passed += 1
        return {
            "checked": len(indices),
            "passed": passed,
            "total_chunks": n,
            "ok": passed == len(indices),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "note": f"Spot-checked {passed}/{len(indices)} chunks across {n} total against human-nutrition-text.pdf",
        }


def make_handler(state: RagState):
    class ZeroRagHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=UI_DIR, **kwargs)

        def guess_type(self, path):
            return _safe_guess_type(path)

        def log_message(self, format, *args):
            pass

        def _send_json(self, data: dict, status: int = HTTPStatus.OK):
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if route == "/api/status":
                try:
                    self._send_json(state.status())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if route == "/api/samples":
                self._send_json(state.samples())
                return

            if route == "/api/chunk":
                try:
                    ci = int((qs.get("idx") or ["-1"])[0])
                    verify = (qs.get("verify") or ["0"])[0] in ("1", "true", "yes")
                    self._send_json(state.inspect_chunk(ci, verify_pdf=verify))
                except (ValueError, IndexError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if route == "/api/verify":
                try:
                    self._send_json(state.verify_sample_invariant())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if route == "/":
                self.path = "/index.html"
            super().do_GET()

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/ask":
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length else "{}"
                req = json.loads(body)
                result = state.query(
                    query_text=req.get("query", ""),
                    retriever_id=req.get("retriever", "bm25"),
                    k=int(req.get("k", 5)),
                    generate=bool(req.get("generate", False)),
                    model_id=req.get("model_id") or ans.MODEL_ID,
                )
                self._send_json(result)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return ZeroRagHandler


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    no_browser: bool = False,
    index_dir: str = DEFAULT_INDEX,
    pdf_path: str = DEFAULT_PDF,
):
    state = RagState(index_dir=index_dir, pdf_path=pdf_path)
    handler_cls = make_handler(state)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    actual_port = httpd.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"[local-pdf-rag ZERO UI] Serving {url} (index: {index_dir})")
    if not no_browser:
        threading.Timer(0.6, functools.partial(webbrowser.open, url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[local-pdf-rag ZERO UI] Shutting down.")
    finally:
        httpd.server_close()


def main(argv=None):
    p = argparse.ArgumentParser(description="ZERO UI web workbench for local-pdf-rag")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.add_argument("--pdf", default=DEFAULT_PDF)
    args = p.parse_args(argv)
    serve(host=args.host, port=args.port, no_browser=args.no_browser, index_dir=args.index, pdf_path=args.pdf)


if __name__ == "__main__":
    main()
