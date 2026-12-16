"""/recommend sorğusunun cavab vaxtını ölçür. Server işləyərkən: python3 scripts/latency.py"""
import json
import statistics
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

URL = "http://127.0.0.1:8000/recommend?user_id={}"
N = 1000
WARMUP = 50

opener = build_opener(ProxyHandler({}))  # lokal server, proxy lazım deyil


def call(i):
    start = time.perf_counter()
    with opener.open(URL.format(i), timeout=10) as res:
        body = json.load(res)
    return (time.perf_counter() - start) * 1000, body["model"]


for i in range(WARMUP):  # ilk sorğular yavaş olur, onları saymırıq
    call(i)

results = [call(i) for i in range(N)]
times = [t for t, _ in results]
cuts = statistics.quantiles(times, n=100)
report = {
    "model": results[0][1],
    "requests": N,
    "p50_ms": round(cuts[49], 2),
    "p95_ms": round(cuts[94], 2),
    "mean_ms": round(statistics.mean(times), 2),
}
print(json.dumps(report, indent=2))

out = Path(__file__).resolve().parents[1] / "runs" / "latency.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(report, indent=2) + "\n")
print("Yazıldı:", out)
