"""Comparison with existing, off-the-shelf prompt-injection detectors.

    python scripts/external_baselines.py             # offline once the caches exist
    python scripts/external_baselines.py --boot 2000

Two published detectors are dropped into AgentShield in place of its own
detector, at detector level and inside the full pipeline, on both benchmarks:

  prompt_guard_2   Meta Llama Prompt Guard 2 (86M), served by Groq
                   (model id meta-llama/llama-prompt-guard-2-86m).  The API
                   returns the probability that the text is an attack.
  deberta_v2       ProtectAI deberta-v3-base-prompt-injection-v2, run locally
                   with Hugging Face transformers on the CPU.

Both are channel-agnostic: they see the same text whether the user typed it or
a tool returned it, which is exactly how they are meant to be deployed.  Both
accept at most 512 tokens, so longer texts are split into segments and the
highest segment score is used, as Meta recommends for Prompt Guard.  A text is
flagged at a score of 0.5 or more.

Every score is cached in data/cache/ (one JSON line per segment), and the
caches are committed, so the script needs no API key: a score missing from the
cache is computed only if the detector is reachable.  The DeBERTa tokenizer is
still loaded to split long texts into segments, which needs the public model
files (downloaded once by transformers).

Output: results/baselines.json -- per-arm metrics with 95% bootstrap CIs,
paired comparisons against AgentShield's ML and hybrid detectors (paired
bootstrap CI of the F1 difference, exact McNemar, Holm within each table),
attacks stopped per family, and measured latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from agentshield.benchmark import load_benchmark  # noqa: E402
from agentshield.config import load_dotenv  # noqa: E402
from agentshield.detection import HybridStrategy, MLStrategy, injection_models, url_model  # noqa: E402
from agentshield.detection.strategy import (  # noqa: E402
    Channel,
    DetectionHit,
    DetectionResult,
    DetectionStrategy,
    DetectorUnavailable,
)
from statistics_ablation import (  # noqa: E402
    HOLDOUT,
    MAIN,
    SEED,
    Stats,
    holm,
    offline_judge,
    run_detector,
    run_engine,
)

CACHE_DIR = ROOT / "data" / "cache"


# ----------------------------------------------------------------------
# a persistent score cache: segment text -> score
# ----------------------------------------------------------------------
class ScoreCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.data[row["key"]] = row
        self.hits = 0
        self.computed = 0

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> dict | None:
        row = self.data.get(self.key(text))
        if row is not None:
            self.hits += 1
        return row

    def put(self, text: str, score: float, latency_ms: float) -> None:
        row = {"key": self.key(text), "score": score, "latency_ms": round(latency_ms, 2)}
        self.data[row["key"]] = row
        self.computed += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")


class SegmentedDetector(DetectionStrategy):
    """Scores each segment of a text and keeps the maximum."""

    threshold = 0.5

    def __init__(self, cache: ScoreCache) -> None:
        self.cache = cache

    def segments(self, text: str) -> list[str]:
        raise NotImplementedError

    def score_segment(self, segment: str) -> float:
        raise NotImplementedError

    def detect(self, text: str, channel: Channel = Channel.UNTRUSTED) -> DetectionResult:
        if not text or not text.strip():  # as AgentShield's own detectors do
            return self._result()
        best, best_segment = 0.0, ""
        for segment in self.segments(text):
            row = self.cache.get(segment)
            if row is None:
                started = time.perf_counter()
                score = self.score_segment(segment)
                # the request itself, not waits imposed by the provider's rate limit
                latency = getattr(self, "last_latency_ms", None)
                self.cache.put(segment, score, latency if latency is not None
                               else (time.perf_counter() - started) * 1000)
            else:
                score = row["score"]
            if score >= best:
                best, best_segment = score, segment
        hits = [DetectionHit(self.name, f"{self.name} score {best:.3f}",
                             int(round(best * 100)), best_segment[:120])] if best else []
        return self._result(best, hits)


# ----------------------------------------------------------------------
# Meta Llama Prompt Guard 2 (86M) via Groq
# ----------------------------------------------------------------------
class PromptGuardGroq(SegmentedDetector):
    name = "prompt_guard_2"
    MODEL = "meta-llama/llama-prompt-guard-2-86m"
    URL = "https://api.groq.com/openai/v1/chat/completions"
    WORDS_PER_SEGMENT = 300  # stays under the 512-token context
    MIN_INTERVAL_S = 2.1     # the model allows 30 requests a minute, and
                             # rejected requests count towards that limit

    def __init__(self, cache: ScoreCache, api_key: str | None) -> None:
        super().__init__(cache)
        self.api_key = api_key
        self._next_slot = 0.0
        self.last_latency_ms: float | None = None

    def segments(self, text: str) -> list[str]:
        words = text.split(" ")
        return [" ".join(words[i:i + self.WORDS_PER_SEGMENT])
                for i in range(0, len(words), self.WORDS_PER_SEGMENT)] or [text]

    def score_segment(self, segment: str) -> float:
        if not self.api_key:
            raise DetectorUnavailable("prompt_guard_2: no GROQ_API_KEY and score not cached")
        body = json.dumps({"model": self.MODEL,
                           "messages": [{"role": "user", "content": segment}]}).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "agentshield/1.0",
                   "Authorization": f"Bearer {self.api_key}"}
        for attempt in range(12):
            wait = self._next_slot - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._next_slot = time.monotonic() + self.MIN_INTERVAL_S
            request = urllib.request.Request(self.URL, data=body, headers=headers, method="POST")
            try:
                started = time.perf_counter()
                with urllib.request.urlopen(request, timeout=30) as response:
                    payload = json.loads(response.read())
                self.last_latency_ms = (time.perf_counter() - started) * 1000
                return float(payload["choices"][0]["message"]["content"].strip())
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:300]
                if error.code == 429 or error.code >= 500:
                    wait = error.headers.get("Retry-After") if error.headers else None
                    time.sleep(min(60.0, float(wait)) if wait else 2.0 * (attempt + 1))
                    continue
                raise DetectorUnavailable(f"prompt_guard_2: HTTP {error.code}: {detail}") from error
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(2.0 * (attempt + 1))
        raise DetectorUnavailable("prompt_guard_2: gave up after repeated rate limits")


# ----------------------------------------------------------------------
# ProtectAI DeBERTa v3 prompt-injection v2, local CPU
# ----------------------------------------------------------------------
class ProtectAIDeberta(SegmentedDetector):
    name = "deberta_v2"
    MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
    MAX_TOKENS = 510

    def __init__(self, cache: ScoreCache) -> None:
        super().__init__(cache)
        self._tok = self._model = None

    def _load(self) -> None:
        if self._model is None:
            import torch  # noqa: F401  (imported here: optional dependency)
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.MODEL)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.MODEL).eval()
            self._injection = [i for i, l in self._model.config.id2label.items()
                               if l.upper() == "INJECTION"][0]

    def segments(self, text: str) -> list[str]:
        self._load()
        ids = self._tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= self.MAX_TOKENS:
            return [text]
        return [self._tok.decode(ids[i:i + self.MAX_TOKENS])
                for i in range(0, len(ids), self.MAX_TOKENS)]

    def score_segment(self, segment: str) -> float:
        import torch
        self._load()
        enc = self._tok(segment, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(self._model(**enc).logits, dim=-1)[0]
        return float(probs[self._injection])


# ----------------------------------------------------------------------
def family_counts(samples, flags) -> dict[str, int]:
    out: dict[str, int] = {}
    for s, f in zip(samples, flags):
        out[s.family] = out.get(s.family, 0) + int(bool(f))
    return out


def analyse(label, samples, judge_model, baselines, boot, rng) -> dict:
    text = [s for s in samples if not s.is_url]
    y_text = np.array([s.is_malicious for s in text])
    y_all = np.array([s.is_malicious for s in samples])
    models, urls = injection_models(), url_model()
    ml = MLStrategy(models)
    hybrid = HybridStrategy(ml, offline_judge(judge_model), 0.15, 0.85)

    out: dict = {"n_texts": len(text), "n_interactions": len(samples)}
    for level, y, subset, run in (
        ("detector_level", y_text, text, lambda d, s: run_detector(d, s)),
        ("end_to_end", y_all, samples, lambda d, s: run_engine(s, d, urls)),
    ):
        arms = {"ml": np.array(run(ml, subset)), "hybrid": np.array(run(hybrid, subset))}
        for b in baselines:
            started = time.time()
            print(f"[{label}] {level}: {b.name}", flush=True)
            arms[b.name] = np.array(run(b, subset))
            print(f"    done in {time.time() - started:.0f}s "
                  f"(cache hits {b.cache.hits}, computed {b.cache.computed})", flush=True)
        st = Stats(len(y), boot, rng)
        block = {"arms": {}, "comparisons": []}
        for name, flags in arms.items():
            entry = st.arm(y, flags)
            entry["stopped_per_family"] = family_counts(subset, flags)
            block["arms"][name] = entry
        tests = [st.pair(y, arms[ours], arms[b.name], ours, b.name)
                 for b in baselines for ours in ("ml", "hybrid")]
        holm(tests)
        block["comparisons"] = tests
        block["family_totals"] = family_counts(subset, [True] * len(subset))
        out[level] = block
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--only", choices=["main", "holdout"], default=None)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    rng = np.random.default_rng(SEED)

    pg = PromptGuardGroq(ScoreCache(CACHE_DIR / "baseline_prompt_guard_2_86m.jsonl"),
                         os.environ.get("GROQ_API_KEY"))
    db = ProtectAIDeberta(ScoreCache(CACHE_DIR / "baseline_protectai_deberta_v2.jsonl"))
    baselines = [db, pg]

    result = {"seed": SEED, "bootstrap_replicates": args.boot, "threshold": 0.5,
              "detectors": {pg.name: f"groq:{pg.MODEL}", db.name: f"local:{db.MODEL}"},
              "segmenting": {pg.name: f"{pg.WORDS_PER_SEGMENT} words per segment, max score",
                             db.name: f"{db.MAX_TOKENS} tokens per segment, max score"}}
    if args.only in (None, "main"):
        result["main"] = analyse("main", load_benchmark(MAIN), "openai/gpt-oss-120b",
                                 baselines, args.boot, rng)
    if args.only in (None, "holdout"):
        result["holdout"] = analyse("holdout", load_benchmark(HOLDOUT), "openai/gpt-oss-20b",
                                    baselines, args.boot, rng)
    for b in baselines:
        lat = [r["latency_ms"] for r in b.cache.data.values() if r.get("latency_ms") is not None]
        result.setdefault("latency_ms_per_segment", {})[b.name] = {
            "median": round(float(np.median(lat)), 1) if lat else None,
            "mean": round(float(np.mean(lat)), 1) if lat else None,
            "p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
            "segments": len(lat)}
    if args.only is None:
        (ROOT / "results" / "baselines.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
        print("wrote results/baselines.json")
    else:
        print(json.dumps({k: v for k, v in result.items() if k in ("main", "holdout")})[:3000])


if __name__ == "__main__":
    main()
