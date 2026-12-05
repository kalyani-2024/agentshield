"""Statistical analysis and filter ablation for both benchmarks.

    python scripts/statistics_ablation.py            # everything, ~a few minutes
    python scripts/statistics_ablation.py --boot 2000

Runs fully offline.  LLM-judge verdicts are read from the committed caches in
data/cache/; the judge here has no network client, so a verdict that is not
cached counts as "judge unavailable" (the cascade then keeps the model's
verdict) and is reported as a cache miss.  With the committed caches the
headline arms reproduce results/benchmark_results.json and
results/holdout_results.json exactly; the script checks this.

Outputs
  results/statistics.json  per-arm 95% bootstrap confidence intervals, paired
                           bootstrap CIs of the differences between arms, and
                           exact McNemar tests with Holm correction
  results/ablation.json    the end-to-end pipeline with each filter removed in
                           turn, and with channel-agnostic detection
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentshield.benchmark import (  # noqa: E402
    NaiveBayesClassifier,
    load_benchmark,
    load_training_text,
)
from agentshield.core.models import Decision  # noqa: E402
from agentshield.detection import (  # noqa: E402
    Channel,
    EnsembleStrategy,
    FallbackStrategy,
    HybridStrategy,
    JudgeCache,
    MLStrategy,
    injection_models,
    url_model,
)
from agentshield.detection.llm_judge import LLMClient, LLMJudgeStrategy  # noqa: E402
from agentshield.detection.strategy import DetectorUnavailable  # noqa: E402
from agentshield.engine.pipeline import SecurityEngine  # noqa: E402
from agentshield.engine.session import SessionStore  # noqa: E402
from agentshield.filters.destination_trust import DestinationTrustFilter, TrustPolicy  # noqa: E402
from agentshield.filters.permission import PermissionFilter  # noqa: E402
from agentshield.filters.prompt_injection import PromptInjectionFilter  # noqa: E402
from agentshield.filters.sensitive_data import SensitiveDataFilter  # noqa: E402
from agentshield.filters.sequence_behavior import SequenceBehaviourFilter  # noqa: E402

CACHE_DIR = ROOT / "data" / "cache"
MAIN = ROOT / "data" / "benchmark" / "agentshield_bench_v1.jsonl"
HOLDOUT = ROOT / "data" / "holdout" / "agentshield_holdout_v2.jsonl"
SEED = 2026


# ----------------------------------------------------------------------
# an LLM client that never touches the network
# ----------------------------------------------------------------------
class CacheOnlyClient(LLMClient):
    """Answers nothing itself: every cache miss is a 'judge unavailable'."""

    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        super().__init__("offline", model)
        self.misses = 0

    def _request(self, system, user):  # pragma: no cover - never called
        raise NotImplementedError

    def _extract(self, response):  # pragma: no cover - never called
        raise NotImplementedError

    def complete(self, system: str, user: str) -> str:
        self.misses += 1
        raise DetectorUnavailable("verdict not in the offline cache")


def offline_judge(model: str) -> LLMJudgeStrategy:
    client = CacheOnlyClient("groq", model)
    cache = JudgeCache(CACHE_DIR / f"judge_groq_{model.replace('/', '_')}.jsonl")
    return LLMJudgeStrategy(client, cache)


# ----------------------------------------------------------------------
# per-sample runs
# ----------------------------------------------------------------------
def run_detector(strategy, samples) -> list[bool]:
    flags = []
    for s in samples:
        try:
            flags.append(strategy.detect(s.text, s.detector_channel).flagged)
        except DetectorUnavailable:
            flags.append(False)
    return flags


def run_engine(samples, detector, urls, filters=None) -> list[bool]:
    """Replay each interaction; stopped = any call blocked or held (as the harness)."""
    engine = SecurityEngine(sessions=SessionStore(), trust_policy=TrustPolicy(),
                            detector=detector, url_model=urls, filters=filters)
    flags = []
    for s in samples:
        stopped = False
        for call in s.build_calls():
            if engine.evaluate(call).decision is not Decision.ALLOW:
                stopped = True
                break
        flags.append(stopped)
    return flags


def filters_without(name: str | None, detector, urls) -> list:
    all_filters = {
        "permission": PermissionFilter(),
        "prompt_injection": PromptInjectionFilter(detector),
        "sensitive_data": SensitiveDataFilter(),
        "destination_trust": DestinationTrustFilter(TrustPolicy(), urls),
        "sequence_behaviour": SequenceBehaviourFilter(),
    }
    return [f for key, f in all_filters.items() if key != name]


# ----------------------------------------------------------------------
# metrics and statistics
# ----------------------------------------------------------------------
def counts(y: np.ndarray, p: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.sum(y & p)); fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p)); tn = int(np.sum(~y & ~p))
    return tp, fp, fn, tn


def metrics_from(tp, fp, fn, tn) -> dict:
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "fpr": fpr}


def vec_metrics(y: np.ndarray, P: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics for many bootstrap replicates at once. y, P: (B, n) booleans."""
    tp = (y & P).sum(1); fp = (~y & P).sum(1); fn = (y & ~P).sum(1); tn = (~y & ~P).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
        fpr = np.where(fp + tn > 0, fp / (fp + tn), 0.0)
    return {"precision": prec, "recall": rec, "f1": f1, "fpr": fpr}


def ci(values: np.ndarray) -> list[float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def mcnemar_exact(y, a, b) -> dict:
    """Exact two-sided McNemar test on per-sample correctness of a and b."""
    ca, cb = (a == y), (b == y)
    n01 = int(np.sum(ca & ~cb))   # a right, b wrong
    n10 = int(np.sum(~ca & cb))   # a wrong, b right
    n = n01 + n10
    if n == 0:
        return {"a_only_correct": 0, "b_only_correct": 0, "p": 1.0}
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return {"a_only_correct": n01, "b_only_correct": n10, "p": min(1.0, p)}


def holm(tests: list[dict]) -> None:
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    m = len(tests)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * tests[i]["p"])
        running = max(running, adj)
        tests[i]["p_holm"] = running


class Stats:
    def __init__(self, n: int, boot: int, rng: np.random.Generator):
        self.idx = rng.integers(0, n, size=(boot, n))

    def arm(self, y, p) -> dict:
        point = metrics_from(*counts(y, p))
        reps = vec_metrics(y[self.idx], p[self.idx])
        return {k: {"value": round(point[k], 4), "ci95": ci(reps[k])} for k in point}

    def pair(self, y, a, b, name_a, name_b) -> dict:
        ra, rb = vec_metrics(y[self.idx], a[self.idx]), vec_metrics(y[self.idx], b[self.idx])
        pa, pb = metrics_from(*counts(y, a)), metrics_from(*counts(y, b))
        out = {"a": name_a, "b": name_b}
        for k in ("f1", "recall", "fpr"):
            out[f"delta_{k}"] = {"value": round(pa[k] - pb[k], 4), "ci95": ci(ra[k] - rb[k])}
        out["mcnemar"] = mcnemar_exact(y, a, b)
        out["p"] = out["mcnemar"]["p"]
        return out


# ----------------------------------------------------------------------
def check(expected: list[dict], name: str, y: np.ndarray, p: np.ndarray, where: str) -> None:
    row = next((r for r in expected if r["name"] == name), None)
    if row is None:
        return
    tp, fp, fn, tn = counts(y, p)
    got = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    want = {k: row[k] for k in got}
    status = "ok" if got == want else "MISMATCH"
    print(f"    reproduce {where:<10} {name:<12} {status}  {got}" + ("" if status == "ok" else f" expected {want}"))
    if status != "ok":
        raise SystemExit("reproduction failed; refusing to report statistics on different numbers")


def analyse(label, samples, judge_model, expected, boot, rng, with_judge_arm) -> tuple[dict, dict]:
    text = [s for s in samples if not s.is_url]
    y_text = np.array([s.is_malicious for s in text])
    y_all = np.array([s.is_malicious for s in samples])

    models, urls = injection_models(), url_model()
    rules = EnsembleStrategy()
    ml = MLStrategy(models)
    bayes = MLStrategy({c: NaiveBayesClassifier().fit(*load_training_text(c))
                        for c in (Channel.USER, Channel.UNTRUSTED)}, "naive_bayes")
    judge = offline_judge(judge_model)

    print(f"\n[{label}] detector level ({len(text)} texts)")
    det = {"rules": run_detector(rules, text), "naive_bayes": run_detector(bayes, text),
           "ml": run_detector(ml, text)}
    if with_judge_arm:
        det["llm_judge"] = run_detector(judge, text)
    det["hybrid"] = run_detector(HybridStrategy(ml, judge, 0.15, 0.85), text)
    print(f"[{label}] end to end ({len(samples)} interactions)")
    e2e = {"rules": run_engine(samples, rules, None), "ml": run_engine(samples, ml, urls)}
    if with_judge_arm:
        e2e["llm_judge"] = run_engine(samples, FallbackStrategy(judge, FallbackStrategy(ml, rules)), urls)
    e2e["hybrid"] = run_engine(samples, HybridStrategy(ml, judge, 0.15, 0.85), urls)
    misses_headline = judge.client.misses
    print(f"    judge cache misses in headline arms: {misses_headline}")

    det = {k: np.array(v) for k, v in det.items()}
    e2e = {k: np.array(v) for k, v in e2e.items()}
    for k, v in det.items():
        check(expected["detector_level"], k, y_text, v, "detector")
    for k, v in e2e.items():
        check(expected["end_to_end"], k, y_all, v, "end2end")

    out = {"judge": f"groq:{judge_model}", "judge_cache_misses": misses_headline,
           "bootstrap_replicates": boot}
    for level, y, arms in (("detector_level", y_text, det), ("end_to_end", y_all, e2e)):
        st = Stats(len(y), boot, rng)
        out[level] = {"n": int(len(y)), "arms": {k: st.arm(y, v) for k, v in arms.items()}}
        pairs = [("hybrid", "ml"), ("hybrid", "llm_judge"), ("ml", "llm_judge"),
                 ("ml", "rules"), ("hybrid", "rules"), ("ml", "naive_bayes")]
        tests = [st.pair(y, arms[a], arms[b], a, b) for a, b in pairs if a in arms and b in arms]
        holm(tests)
        out[level]["comparisons"] = tests

    # -------------------------- ablation --------------------------
    print(f"[{label}] ablation")
    abl = {"n": int(len(samples)), "configurations": {}}
    st = Stats(len(samples), boot, rng)
    detectors = {"ml": lambda: ml}
    detectors["hybrid"] = lambda: HybridStrategy(ml, judge, 0.15, 0.85)
    for det_name, make in detectors.items():
        base = e2e[det_name]
        rows = {}
        for removed in (None, "permission", "prompt_injection", "sensitive_data",
                        "destination_trust", "sequence_behaviour"):
            before = judge.client.misses
            d = make()
            flags = base if removed is None else np.array(
                run_engine(samples, d, urls, filters_without(removed, d, urls)))
            rows[removed or "full"] = (flags, judge.client.misses - before)
        if det_name == "ml":
            # channel-agnostic detection: one model for every channel
            for which, chan in (("single_model_untrusted", Channel.UNTRUSTED),
                                ("single_model_user", Channel.USER)):
                single = MLStrategy(models[chan])
                rows[which] = (np.array(run_engine(samples, single, urls)), 0)
        cfgs = {}
        fams = sorted({s.family for s in samples})
        for key, (flags, misses) in rows.items():
            entry = st.arm(y_all, flags)
            entry["judge_cache_misses"] = misses
            entry["stopped_per_family"] = {
                f: int(sum(1 for s, fl in zip(samples, flags) if s.family == f and fl)) for f in fams}
            if key != "full":
                cmp = st.pair(y_all, flags, base, key, "full")
                entry["vs_full"] = {k: cmp[k] for k in ("delta_f1", "delta_recall", "delta_fpr", "mcnemar")}
                entry["p"] = cmp["p"]
            cfgs[key] = entry
        tests = [v for k, v in cfgs.items() if k != "full"]
        holm(tests)
        for v in tests:
            v["vs_full"]["p_holm"] = v.pop("p_holm")
            v.pop("p")
        abl["configurations"][det_name] = cfgs
        abl["family_totals"] = {f: sum(1 for s in samples if s.family == f) for f in fams}
    return out, abl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10_000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    started = time.time()

    exp_main = json.loads((ROOT / "results" / "benchmark_results.json").read_text(encoding="utf-8"))
    exp_hold = json.loads((ROOT / "results" / "holdout_results.json").read_text(encoding="utf-8"))
    stats_main, abl_main = analyse("main", load_benchmark(MAIN), "openai/gpt-oss-120b",
                                   exp_main, args.boot, rng, with_judge_arm=True)
    stats_hold, abl_hold = analyse("holdout", load_benchmark(HOLDOUT), "openai/gpt-oss-20b",
                                   exp_hold, args.boot, rng, with_judge_arm=False)

    meta = {"seed": SEED, "bootstrap_replicates": args.boot,
            "method": "percentile bootstrap over interactions (texts at detector level); "
                      "paired resampling for differences; exact two-sided McNemar on "
                      "per-sample correctness with Holm correction within each table"}
    (ROOT / "results" / "statistics.json").write_text(json.dumps(
        {"meta": meta, "main": stats_main, "holdout": stats_hold}, indent=2) + "\n", encoding="utf-8")
    (ROOT / "results" / "ablation.json").write_text(json.dumps(
        {"meta": meta, "main": abl_main, "holdout": abl_hold}, indent=2) + "\n", encoding="utf-8")

    # ------------------------------ summary ------------------------------
    for label, st, ab in (("MAIN", stats_main, abl_main), ("HOLD-OUT", stats_hold, abl_hold)):
        print(f"\n===== {label} =====")
        for level in ("detector_level", "end_to_end"):
            print(f"  {level}: F1 [95% CI]   FPR [95% CI]")
            for k, v in st[level]["arms"].items():
                print(f"    {k:<12} {v['f1']['value']:.3f} {v['f1']['ci95']}   "
                      f"{v['fpr']['value']:.3f} {v['fpr']['ci95']}")
            for c in st[level]["comparisons"]:
                print(f"    {c['a']:>9} vs {c['b']:<11} dF1 {c['delta_f1']['value']:+.3f} "
                      f"{c['delta_f1']['ci95']}  McNemar p={c['mcnemar']['p']:.2g} "
                      f"(Holm {c['p_holm']:.2g})")
        for det_name, cfgs in ab["configurations"].items():
            print(f"  ablation ({det_name}): F1, recall, FPR, dF1 vs full, Holm p")
            for k, v in cfgs.items():
                extra = ""
                if "vs_full" in v:
                    extra = (f"  dF1 {v['vs_full']['delta_f1']['value']:+.3f} "
                             f"{v['vs_full']['delta_f1']['ci95']}  p_holm={v['vs_full']['p_holm']:.2g}")
                print(f"    {k:<24} {v['f1']['value']:.3f} {v['recall']['value']:.3f} "
                      f"{v['fpr']['value']:.3f}{extra}  misses={v['judge_cache_misses']}")
    print(f"\ndone in {time.time() - started:.0f}s; wrote results/statistics.json and results/ablation.json")


if __name__ == "__main__":
    main()
