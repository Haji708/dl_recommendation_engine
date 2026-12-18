"""Deployment numbers for the paper: request latency, memory and size of the served models.

    python scripts/latency.py                # from team_04/, after `make serve-export`
    python scripts/latency.py --url http://127.0.0.1:8000 --tag docker --docker-image team04-recommender
                                             # a running server, e.g. the container (make docker-latency)

By default it starts the API itself (uvicorn, one worker, CPU) once per FAISS index type
(flat; hnsw too if the two-tower is exported) and, for each served model, sends N sequential
requests for real customers after a warm-up. A cold-start scenario sends unknown customer_ids.

Writes runs/serving/latency[_TAG].json and report/tables/serving_latency[_TAG].{md,tex}.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]  # team_04/
opener = build_opener(ProxyHandler({}))  # local server: never go through a proxy


def get(url: str) -> dict:
    with opener.open(url, timeout=30) as res:
        return json.load(res)


def pct(values: list[float], q: int) -> float:
    return round(statistics.quantiles(values, n=100)[q - 1], 3)


def bench(base: str, customers: list[str], model: str | None, n: int, warmup: int) -> dict:
    def call(i):
        params = {"customer_id": customers[i % len(customers)], "k": 12}
        if model:
            params["model"] = model
        t0 = time.perf_counter()
        body = get(f"{base}/recommend?{urlencode(params)}")
        return (time.perf_counter() - t0) * 1000, body["took_ms"], body["served_by"]

    for i in range(warmup):  # first requests are slow (imports, caches): not counted
        call(i)
    t0 = time.perf_counter()
    rows = [call(i) for i in range(n)]
    wall = time.perf_counter() - t0
    total, server = [r[0] for r in rows], [r[1] for r in rows]
    return {
        "requests": n,
        "served_by": sorted({r[2] for r in rows}),
        "p50_ms": pct(total, 50),
        "p95_ms": pct(total, 95),
        "p99_ms": pct(total, 99),
        "mean_ms": round(statistics.mean(total), 3),
        "server_p50_ms": pct(server, 50),
        "server_p95_ms": pct(server, 95),
        "requests_per_s": round(n / wall, 1),
    }


def run_server(base: str, n: int, warmup: int) -> dict:
    health = get(f"{base}/health")
    if health["status"] != "ok":
        raise SystemExit(f"server has no artifacts ({health['status']}): run `make serve-export`")
    customers = get(f"{base}/customers/sample")["customer_ids"]
    strangers = [secrets.token_hex(32) for _ in range(len(customers))]

    results = []
    for model in health["models"]:
        print(f"  {model} ...", flush=True)
        results.append({"scenario": "known customers", "model": model, **bench(base, customers, model, n, warmup)})
    print("  cold start ...", flush=True)
    results.append({"scenario": "unknown customers", "model": health["default_model"],
                    **bench(base, strangers, None, n, warmup)})

    after = get(f"{base}/health")
    files = [f for part in health["manifest"].values() if isinstance(part, dict) for f in part.get("files", {}).values()]
    tt = health["manifest"].get("two_tower")
    return {
        "index": health["index"],
        "models": health["models"],
        "startup_seconds": health["startup_seconds"],
        "rss_after_load_mb": health["peak_rss_mb"],
        "rss_peak_mb": after["peak_rss_mb"],
        "artifacts_mb": round(sum(f["mb"] for f in files), 1),
        "two_tower": None if tt is None else {k: tt.get(k) for k in (
            "checkpoint_mb", "checkpoint_epoch", "n_parameters", "weights_fp32_mb", "dim", "n_users")},
        "results": results,
    }


def spawn(index: str, port: int) -> subprocess.Popen:
    env = {**os.environ, "RECSYS_INDEX": index}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.main:app", "--port", str(port),
                             "--log-level", "warning"], cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            get(f"{base}/health")
            return proc
        except OSError:
            if proc.poll() is not None:
                raise SystemExit("the API did not start; see the error above")
            time.sleep(0.5)
    proc.terminate()
    raise SystemExit("the API did not answer within 60 s")


def write_tables(report: dict, suffix: str = "") -> None:
    lines = ["| Index | Requests for | Model (served by) | p50 ms | p95 ms | p99 ms | Server p95 ms | Req/s |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    tex = []
    for s in report["servers"]:
        for r in s["results"]:
            served = "/".join(r["served_by"])
            model = r["model"] if served == r["model"] else f"{r['model']} ({served})"
            idx = s["index"] or "-"
            lines.append(f"| {idx} | {r['scenario']} | {model} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
                         f"{r['p99_ms']:.2f} | {r['server_p95_ms']:.2f} | {r['requests_per_s']:.0f} |")
            tex.append(f"{idx} & {r['scenario']} & {model.replace('_', '-')} & {r['p50_ms']:.2f} & "
                       f"{r['p95_ms']:.2f} & {r['p99_ms']:.2f} & {r['server_p95_ms']:.2f} \\\\")
    lines.append("")
    for s in report["servers"]:
        lines.append(f"Index {s['index'] or '-'}: artifacts {s['artifacts_mb']} MB, peak RSS {s['rss_peak_mb']} MB, "
                     f"startup {s['startup_seconds']} s.")
    m = report["machine"]
    if report.get("docker_image"):
        d = report["docker_image"]
        lines.append(f"Docker image {d['name']}: {d['size_mb']} MB ("
                     + ", ".join(f"{name} {mb} MB" for name, mb in d["layers_mb"].items()) + ").")
    lines.append(f"\nMachine: {m['platform']}, {m['cpu']}, {m['cpus']} CPUs, Python {m['python']}; "
                 f"{report['requests_per_scenario']} sequential requests per row after {report['warmup']} warm-up, k = 12.")

    out = ROOT / "report" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"serving_latency{suffix}.md").write_text("# Serving latency\n\n" + "\n".join(lines) + "\n")
    (out / f"serving_latency{suffix}.tex").write_text(
        "% generated by scripts/latency.py\n"
        "\\begin{tabular}{lllrrrr}\n\\toprule\n"
        "Index & Requests for & Model & p50 & p95 & p99 & Server p95 \\\\\n"
        " & & & \\multicolumn{4}{c}{ms} \\\\\n\\midrule\n" + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n")


def docker_image_size(image: str) -> dict:
    """Size of an image as the sum of its layers, with the biggest parts named, in MB.

    `docker image inspect .Size` is not used: with the containerd image store it also counts the
    compressed copy of every layer, which is neither the size on a server nor the download.
    """
    def mb(text: str) -> float:  # docker prints sizes like 201MB, 43.8MB, 12.3kB, 0B (SI units)
        unit = next(u for u in ("kB", "MB", "GB", "B") if text.endswith(u))
        return float(text[:-len(unit)]) * {"B": 1e-6, "kB": 1e-3, "MB": 1.0, "GB": 1e3}[unit]

    history = subprocess.run(["docker", "history", "--no-trunc", "--format", "{{.Size}}\t{{.CreatedBy}}", image],
                             capture_output=True, text=True, check=True).stdout
    sizes = [(mb(size.strip()), cmd) for size, cmd in (line.split("\t", 1) for line in history.splitlines())]
    parts = {"artifacts": "COPY artifacts/serving", "python packages": "pip install", "code": "COPY src/"}
    layers = {name: round(sum(s for s, cmd in sizes if key in cmd), 1) for name, key in parts.items()}
    total = sum(s for s, _ in sizes)
    layers["python base image"] = round(total - sum(layers.values()), 1)
    return {"name": image, "size_mb": round(total, 1), "layers_mb": layers}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="benchmark a running server instead of starting one")
    ap.add_argument("--index", choices=["flat", "hnsw"], nargs="*", help="index types to start (default: all)")
    ap.add_argument("-n", type=int, default=1000, help="requests per scenario")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--tag", default="", help="suffix of the output files, e.g. docker")
    ap.add_argument("--docker-image", help="also record the size of this Docker image")
    args = ap.parse_args()

    servers = []
    if args.url:
        servers.append(run_server(args.url.rstrip("/"), args.n, args.warmup))
    else:
        serving_dir = Path(os.environ.get("RECSYS_SERVING_DIR", ROOT / "artifacts" / "serving"))
        has_tt = (serving_dir / "tt_item_emb.npy").exists()
        for index in args.index or (["flat", "hnsw"] if has_tt else ["flat"]):
            print(f"[latency] starting the API with RECSYS_INDEX={index}", flush=True)
            proc = spawn(index, args.port)
            try:
                servers.append(run_server(f"http://127.0.0.1:{args.port}", args.n, args.warmup))
            finally:
                proc.terminate()
                proc.wait()

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    report = {
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": commit.stdout.strip() or None,
        "machine": {"platform": platform.platform(terse=True), "cpu": platform.processor() or platform.machine(),
                    "cpus": os.cpu_count(), "python": platform.python_version()},
        "requests_per_scenario": args.n,
        "warmup": args.warmup,
        "servers": servers,
    }
    if args.docker_image:
        report["docker_image"] = docker_image_size(args.docker_image)
    suffix = f"_{args.tag}" if args.tag else ""
    out = ROOT / "runs" / "serving" / f"latency{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    write_tables(report, suffix)
    print((ROOT / "report" / "tables" / f"serving_latency{suffix}.md").read_text())
    print("Written:", out)


if __name__ == "__main__":
    main()
