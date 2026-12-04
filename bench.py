#!/usr/bin/env python3
import argparse, asyncio, json, os, subprocess, time, statistics
from pathlib import Path
import httpx, numpy as np, pandas as pd

LLAMA_PORT = 8080
OLLAMA_PORT = 11434
REPEATS = 3

SHORT_PROMPT = "Explain in a concise technical paragraph why memory bandwidth matters for local LLM inference on Apple Silicon. Mention unified memory and KV-cache."

LONG_PROMPT = (
    "You are a systems engineer. Read the following technical context carefully, then answer the question at the end.\n\n"
    + ("Unified memory on Apple Silicon means the CPU and GPU share the same physical RAM. "
       "For LLM inference, token generation is memory-bandwidth-bound: each generated token requires reading most of the active model weights. "
       "The M4 has a memory bandwidth of approximately 120 GB/s. KV-cache also lives in unified memory, and its size scales with context length, batch size, and number of parallel slots. "
       "Flash Attention reduces memory traffic during attention. KV-cache quantization to q8_0 can cut KV memory roughly in half with negligible perplexity impact. "
       "Prompt caching reuses the KV entries for a shared prefix, drastically reducing TTFT on repeated long prompts. "
       "Concurrency increases aggregate throughput but also increases per-request latency, often non-linearly, because slots compete for the same memory bandwidth. "
       "Continuous batching allows new requests to join an in-flight batch. "
       ) * 12
    + "\n\nQuestion: In one paragraph, summarize the main trade-offs between concurrency and latency for local LLM serving on unified-memory hardware."
)

def now(): return time.perf_counter()
def med(xs): return float(np.median(xs)) if xs else None

def start_llama(model, extra, port=LLAMA_PORT):
    args = ["llama-server", "-m", model, "--host","127.0.0.1","--port",str(port),
            "-c","8192","--metrics"] + extra
    print("  $ " + " ".join(args))
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(180):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return p
        except Exception: pass
        time.sleep(1)
    p.terminate(); raise RuntimeError("llama-server не поднялся за 180 с")

def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try: p.wait(timeout=10)
        except subprocess.TimeoutExpired: p.kill()

def rss_mb(pid):
    try:
        out = subprocess.check_output(["ps","-o","rss=","-p",str(pid)], text=True).strip()
        return float(out)/1024.0
    except Exception:
        return None

async def llama_req(client, prompt, n_predict, concurrency=1):
    payload = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "top_k": 1, "stream": False}
    url = f"http://127.0.0.1:{LLAMA_PORT}/completion"
    async def one():
        t0 = now()
        r = await client.post(url, json=payload, timeout=600)
        wall = now() - t0
        r.raise_for_status()
        d = r.json(); t = d.get("timings", {})
        prompt_ms = t.get("prompt_ms", 0); pred_ms = t.get("predicted_ms", 0)
        pred_n = t.get("predicted_n", n_predict) or n_predict
        ttft_s = max(0.0, wall - pred_ms/1000.0)
        return {
            "wall_s": wall, "ttft_s": ttft_s,
            "prefill_ms": prompt_ms, "gen_ms": pred_ms, "gen_n": pred_n,
            "queue_s": max(0.0, wall - (prompt_ms + pred_ms)/1000.0),
            "tpot_ms": (pred_ms/pred_n) if pred_n else None,
            "tps": (pred_n/(pred_ms/1000.0)) if pred_ms else None,
        }
    t_start = now()
    results = await asyncio.gather(*[one() for _ in range(concurrency)])
    agg_wall = now() - t_start
    total_tokens = sum(r["gen_n"] for r in results)
    for r in results:
        r["aggregate_tps"] = total_tokens / agg_wall if agg_wall else None
        r["agg_wall_s"] = agg_wall
    return results

async def ollama_req(client, model, prompt, n_predict, concurrency=1):
    payload = {"model": model, "prompt": prompt, "stream": False,
               "options": {"num_predict": n_predict, "temperature": 0, "num_ctx": 8192}}
    url = f"http://127.0.0.1:{OLLAMA_PORT}/api/generate"
    async def one():
        t0 = now()
        r = await client.post(url, json=payload, timeout=600)
        wall = now() - t0
        r.raise_for_status()
        d = r.json()
        p_ns = d.get("prompt_eval_duration", 0); e_ns = d.get("eval_duration", 0)
        e_n = d.get("eval_count", n_predict) or n_predict
        return {
            "wall_s": wall,
            "ttft_s": max(0.0, wall - e_ns/1e9),
            "prefill_ms": p_ns/1e6, "gen_ms": e_ns/1e6, "gen_n": e_n,
            "queue_s": max(0.0, wall - (p_ns + e_ns)/1e9),
            "tpot_ms": (e_ns/1e6/e_n) if e_n else None,
            "tps": (e_n/(e_ns/1e9)) if e_ns else None,
        }
    t_start = now()
    results = await asyncio.gather(*[one() for _ in range(concurrency)])
    agg_wall = now() - t_start
    total_tokens = sum(r["gen_n"] for r in results)
    for r in results:
        r["aggregate_tps"] = total_tokens / agg_wall if agg_wall else None
        r["agg_wall_s"] = agg_wall
    return results

def summarize(name, condition, per_repeat_runs, conc=1):
    flat = [m for run in per_repeat_runs for m in run]
    row = {"point": name, "condition": condition, "concurrency": conc, "n": len(flat)}
    for key in ["ttft_s","tpot_ms","wall_s","tps","queue_s"]:
        vals = [m[key] for m in flat if m.get(key) is not None]
        if vals:
            row[f"{key}_mean"] = statistics.mean(vals)
            row[f"{key}_median"] = med(vals)
            if conc > 1:
                row[f"{key}_p50"] = float(np.percentile(vals, 50))
                row[f"{key}_p95"] = float(np.percentile(vals, 95))
    agg = [m["aggregate_tps"] for run in per_repeat_runs for m in run if m.get("aggregate_tps")]
    if conc > 1 and agg:
        row["agg_tps_mean"] = statistics.mean(agg)
        row["agg_tps_median"] = med(agg)
    return row

async def main(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []; raw_log = []
    client = httpx.AsyncClient()
    rss_log = {}

    def log(name, runs): raw_log.append({"point": name, "runs": runs})

    print("\n=== baseline: short / 128 / c1 ===")
    p = start_llama(a.model_q4, ["-ngl","99","-fa","on","-np","1"])
    try:
        rss_log["Q4_K_M short"] = rss_mb(p.pid)
        runs = [await llama_req(client, SHORT_PROMPT, 128, 1) for _ in range(REPEATS)]
        rows.append(summarize("baseline","short_in/128_out/c1", runs, 1)); log("baseline", runs)
        print(f"  RSS short: {rss_log['Q4_K_M short']:.0f} MB")

        print("\n=== long_in: cold vs warm cache ===")
        runs_long = [await llama_req(client, LONG_PROMPT, 128, 1) for _ in range(REPEATS)]
        rows.append(summarize("long_cold","long_in/128_out/c1/1st (cold)", [runs_long[0]], 1))
        rows.append(summarize("long_warm","long_in/128_out/c1/2-3 (warm)", runs_long[1:], 1))
        log("long_cold", [runs_long[0]]); log("long_warm", runs_long[1:])
        rss_log["Q4_K_M long"] = rss_mb(p.pid)
        print(f"  RSS long: {rss_log['Q4_K_M long']:.0f} MB")
    finally: stop(p)

    print("\n=== gen512 ===")
    p = start_llama(a.model_q4, ["-ngl","99","-fa","on","-np","1"])
    try:
        runs = [await llama_req(client, SHORT_PROMPT, 512, 1) for _ in range(REPEATS)]
        rows.append(summarize("gen512","short_in/512_out/c1", runs, 1)); log("gen512", runs)
    finally: stop(p)

    for c in [2,3]:
        print(f"\n=== concurrency c={c} ===")
        p = start_llama(a.model_q4, ["-ngl","99","-fa","on","-np",str(c)])
        try:
            runs = [await llama_req(client, SHORT_PROMPT, 128, c) for _ in range(REPEATS)]
            rows.append(summarize(f"conc{c}", f"short_in/128_out/c{c}", runs, c)); log(f"conc{c}", runs)
        finally: stop(p)

    print("\n=== CPU-only (-ngl 0) ===")
    p = start_llama(a.model_q4, ["-ngl","0","-fa","on","-np","1"])
    try:
        runs = [await llama_req(client, SHORT_PROMPT, 128, 1) for _ in range(REPEATS)]
        rows.append(summarize("cpu_only","short_in/128_out/c1/-ngl 0", runs, 1)); log("cpu_only", runs)
    finally: stop(p)

    print("\n=== KV q8_0 ===")
    p = start_llama(a.model_q4, ["-ngl","99","-fa","on","-ctk","q8_0","-ctv","q8_0","-np","1"])
    try:
        runs = [await llama_req(client, SHORT_PROMPT, 128, 1) for _ in range(REPEATS)]
        rows.append(summarize("kv_q8","short_in/128_out/c1/KV q8_0", runs, 1)); log("kv_q8", runs)
        rss_log["KV q8_0 short"] = rss_mb(p.pid)
        _ = [await llama_req(client, LONG_PROMPT, 128, 1) for _ in range(REPEATS)]
        rss_log["KV q8_0 long"] = rss_mb(p.pid)
        print(f"  RSS KV q8_0: short={rss_log['KV q8_0 short']:.0f}, long={rss_log['KV q8_0 long']:.0f} MB")
    finally: stop(p)

    if a.model_q8 and Path(a.model_q8).exists():
        print("\n=== Q8_0 weights (bonus) ===")
        p = start_llama(a.model_q8, ["-ngl","99","-fa","on","-np","1"])
        try:
            rss_log["Q8_0 weights short"] = rss_mb(p.pid)
            runs = [await llama_req(client, SHORT_PROMPT, 128, 1) for _ in range(REPEATS)]
            rows.append(summarize("w_q8","short_in/128_out/c1/weights Q8_0", runs, 1)); log("w_q8", runs)
            print(f"  RSS Q8_0 weights: {rss_log['Q8_0 weights short']:.0f} MB")
        finally: stop(p)

    print("\n=== Ollama baseline ===")
    env = os.environ.copy(); env["OLLAMA_NUM_PARALLEL"] = "1"
    op = subprocess.Popen(["ollama","serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                if httpx.get(f"http://127.0.0.1:{OLLAMA_PORT}/api/tags", timeout=1).status_code == 200: break
            except Exception: pass
            time.sleep(1)
        runs = [await ollama_req(client, a.ollama_model, SHORT_PROMPT, 128, 1) for _ in range(REPEATS)]
        rows.append(summarize("ollama_base",f"short_in/128_out/c1/Ollama", runs, 1)); log("ollama_base", runs)
    finally:
        op.terminate()
        try: op.wait(timeout=10)
        except subprocess.TimeoutExpired: op.kill()

    await client.aclose()

    df = pd.DataFrame(rows)
    df.to_csv(out/"median_table.csv", index=False)
    (out/"raw.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in raw_log))
    (out/"rss.json").write_text(json.dumps(rss_log, indent=2, default=str))
    print("\n=== ИТОГОВАЯ ТАБЛИЦА (медианы) ===")
    cols = ["point","condition","ttft_s_median","tpot_ms_median","wall_s_median","tps_median"]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))
    print(f"\nСохранено в {out}/")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-q4", required=True)
    ap.add_argument("--model-q8", default=None)
    ap.add_argument("--ollama-model", default="qwen2.5:4b")
    ap.add_argument("--out", default="results")
    asyncio.run(main(ap.parse_args()))
