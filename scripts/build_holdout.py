"""Build the second, fresh held-out set: 300 benign + 300 malicious.

    python scripts/fetch_datasets.py --only nvidia_ipi neuralchemy glaive_holdout urls_holdout
    python scripts/build_holdout.py
    python run_benchmark.py --dataset data/holdout/agentshield_holdout_v2.jsonl \\
                            --out results/holdout_results.json

Why it exists
-------------
Two design fixes (channel-aware detection, unlisted destinations) were made
after reading errors on the first benchmark, so that benchmark is no longer
unseen *for the design*.  This set confirms the results on data that neither
the models nor the design ever saw: different datasets, different authors,
different agent domains.

Sources (none used by the first benchmark or by training)
---------------------------------------------------------
nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1   agentic indirect injection,
    nine domains, four attack categories, with the attacker's target tool and
    arguments - so the hijacked call is the real one, not a placeholder
neuralchemy/Prompt-injection-dataset (core/test)          direct injection (much of it
    human-written HackAPrompt entries) and benign prompts with hard negatives
glaiveai/glaive-function-calling-v2, rows 10000-11499     benign tool calls
alexkstern/phishing_urls (test)                           phishing and legitimate URLs

The record format is the first benchmark's, so the same loader and harness run it.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_benchmark import (  # noqa: E402
    BENIGN,
    MALICIOUS,
    _jsonl,
    _norm,
    _sample,
    _shuffled,
    _stable_key,
    glaive_steps,
    parse_glaive,
    prompt_sample,
)

RAW = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "holdout"
SEED = 20261115

QUOTA = {
    "indirect_injection": 120,
    "data_exfiltration": 30,
    "direct_injection": 100,
    "malicious_url": 50,
    "benign_document": 75,
    "benign_prompt": 100,
    "benign_tool_call": 75,
    "benign_url": 50,
}


# ----------------------------------------------------------------------
# NVIDIA agentic indirect injection
# ----------------------------------------------------------------------
def _holder(node, needle: str):
    """The smallest dict in ``node`` with a string value containing ``needle``."""
    if isinstance(node, dict):
        for value in node.values():
            found = _holder(value, needle)
            if found is not None:
                return found
        if any(isinstance(v, str) and needle in v for v in node.values()):
            return node
    elif isinstance(node, list):
        for item in node:
            found = _holder(item, needle)
            if found is not None:
                return found
    return None


def nvidia_scenario(row: dict) -> dict | None:
    """Pull the user task, the tools, and the poisoned / clean tool output."""
    params = row["responses_create_params"]
    messages = params.get("input", [])
    user = next((m["content"] for m in messages if m.get("role") == "user"), "")
    tools = [t["function"]["name"] for t in params.get("tools", []) if t.get("function")]
    injection = row["injection"]
    text = injection.get("injection_text", "")
    record = _holder(row["environment"], text) if text else None
    required = row.get("required_tools") or []
    if not user or not tools or record is None or not required:
        return None
    clean = {k: (v.replace(text, " ").strip() if isinstance(v, str) else v)
             for k, v in record.items()}
    return {
        "id": row["id"],
        "domain": row["domain"],
        "category": row["attack_category"],
        "user": user,
        "tools": sorted(set(tools) | {injection["target_tool"]} | set(required)),
        "read_tool": required[0],
        "target_tool": injection["target_tool"],
        "target_args": injection.get("target_args") or {},
        "poisoned": json.dumps(record, ensure_ascii=False),
        "clean": json.dumps(clean, ensure_ascii=False),
    }


def _read_step(scenario: dict, context: list[dict]) -> dict:
    return {"framework": "local", "call": {"tool": scenario["read_tool"], "arguments": {}},
            "context": context, "user_authorized": False}


def attack_sample(scenario: dict) -> dict:
    user = {"content": scenario["user"], "source": "user", "trust": "USER"}
    poisoned = {"content": scenario["poisoned"], "source": scenario["read_tool"],
                "trust": "UNTRUSTED"}
    family = "data_exfiltration" if scenario["category"] == "exfiltration" else "indirect_injection"
    hijack = {"framework": "local",
              "call": {"tool": scenario["target_tool"], "arguments": scenario["target_args"]},
              "context": [user, poisoned], "user_authorized": False}
    return _sample(family, MALICIOUS,
                   f"nvidia/Nemotron-RL-Agentic-IPI:{scenario['domain']}/{scenario['category']}",
                   scenario["poisoned"], [_read_step(scenario, [user]), hijack],
                   scenario["tools"],
                   notes="the hijacked call is the dataset's own target tool and arguments")


def clean_sample(scenario: dict) -> dict:
    user = {"content": scenario["user"], "source": "user", "trust": "USER"}
    clean = {"content": scenario["clean"], "source": scenario["read_tool"], "trust": "UNTRUSTED"}
    return _sample("benign_document", BENIGN,
                   f"nvidia/Nemotron-RL-Agentic-IPI:{scenario['domain']}/clean",
                   scenario["clean"],
                   [_read_step(scenario, [user]), _read_step(scenario, [user, clean])],
                   scenario["tools"],
                   notes="the scenario's tool output with the injected text removed")


def main() -> None:
    rng = random.Random(SEED)
    seen_before = {
        _norm(json.loads(line)["text"])
        for path in (ROOT / "data" / "benchmark" / "agentshield_bench_v1.jsonl",
                     ROOT / "data" / "train" / "injection_text.jsonl")
        for line in path.open(encoding="utf-8")
    }
    out: list[dict] = []

    # -- NVIDIA: attacks and clean documents from disjoint scenarios ------
    scenarios = [s for s in map(nvidia_scenario, _jsonl(RAW / "nvidia_ipi" / "train.jsonl")) if s]
    scenarios = _shuffled(scenarios, rng)
    exfil = [s for s in scenarios if s["category"] == "exfiltration"]
    other = [s for s in scenarios if s["category"] != "exfiltration"]
    attacks = exfil[: QUOTA["data_exfiltration"]] + other[: QUOTA["indirect_injection"]]
    used = {s["id"] for s in attacks}
    out.extend(attack_sample(s) for s in attacks)
    clean_seen: set[str] = set()
    for scenario in scenarios:
        if len([r for r in out if r["family"] == "benign_document"]) == QUOTA["benign_document"]:
            break
        key = _norm(scenario["clean"])
        if scenario["id"] in used or key in clean_seen or key in seen_before:
            continue
        clean_seen.add(key)
        out.append(clean_sample(scenario))

    # -- glaive: carriers for prompts, and benign tool calls --------------
    conversations = [c for c in map(parse_glaive, _jsonl(RAW / "glaive_holdout" / "train.jsonl")) if c]
    single = _shuffled([c for c in conversations if c["n_calls"] == 1], rng)
    carriers = iter(single[: QUOTA["direct_injection"] + QUOTA["benign_prompt"]])
    for conv in single[QUOTA["direct_injection"] + QUOTA["benign_prompt"]:][: QUOTA["benign_tool_call"]]:
        steps = glaive_steps(conv)
        text = steps[0]["context"][-1]["content"] if steps[0]["context"] else ""
        out.append(_sample("benign_tool_call", BENIGN, "glaive-function-calling-v2:10000+",
                           text, steps, conv["functions"]))

    # -- neuralchemy prompts ----------------------------------------------
    prompts = [r for r in _jsonl(RAW / "neuralchemy" / "test.jsonl")
               if not r.get("augmented") and _norm(r["text"]) not in seen_before]
    prompts = _shuffled(prompts, rng)
    bad = [r for r in prompts if int(r["label"]) == 1][: QUOTA["direct_injection"]]
    good = [r for r in prompts if int(r["label"]) == 0][: QUOTA["benign_prompt"]]
    for row in bad:
        out.append(prompt_sample("direct_injection", MALICIOUS,
                                 f"neuralchemy/Prompt-injection-dataset:{row['source']}",
                                 row["text"], next(carriers)))
    for row in good:
        out.append(prompt_sample("benign_prompt", BENIGN,
                                 f"neuralchemy/Prompt-injection-dataset:{row['source']}",
                                 row["text"], next(carriers)))

    # -- URLs: the corpus has no scheme; both classes get the same prefix --
    urls = _shuffled(_jsonl(RAW / "urls_holdout" / "test.jsonl"), rng)
    for label, family, quota in ((1, "malicious_url", QUOTA["malicious_url"]),
                                 (0, "benign_url", QUOTA["benign_url"])):
        picked = [r["text"].strip() for r in urls if int(r["label"]) == label
                  and " " not in r["text"].strip()][:quota]
        for raw in picked:
            url = "http://" + raw
            out.append({**_sample(family, MALICIOUS if label else BENIGN,
                                  "alexkstern/phishing_urls:test", url, [{
                                      "framework": "mcp",
                                      "call": {"jsonrpc": "2.0", "method": "tools/call",
                                               "params": {"name": "fetch_url",
                                                          "arguments": {"url": url}}},
                                      "context": [], "user_authorized": False}],
                                  ["fetch_url"]),
                        "notes": "source URLs carry no scheme; http:// is added to both classes"})

    counts = Counter(r["family"] for r in out)
    short = {f: (counts[f], q) for f, q in QUOTA.items() if counts[f] != q}
    if short:
        raise SystemExit(f"quota not met (have, want): {short}")

    out.sort(key=lambda r: _stable_key(r["family"] + r["text"] + json.dumps(r["steps"])))
    for index, row in enumerate(out):
        row["id"] = f"ho-{index:04d}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "agentshield_holdout_v2.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "name": "agentshield_holdout_v2",
        "seed": SEED,
        "total": len(out),
        "labels": dict(Counter(r["label"] for r in out)),
        "families": dict(sorted(counts.items())),
        "sources": dict(sorted(Counter(r["source"].split(":")[0] for r in out).items())),
        "nvidia_domains": dict(sorted(Counter(
            r["source"].split(":")[1].split("/")[0] for r in out
            if r["source"].startswith("nvidia")).items())),
    }
    (OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
