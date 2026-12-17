# Serving latency

| Index | Requests for | Model (served by) | p50 ms | p95 ms | p99 ms | Server p95 ms | Req/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| - | known customers | recent | 0.88 | 1.11 | 1.59 | 0.01 | 1085 |
| - | known customers | popular | 0.87 | 1.01 | 1.39 | 0.01 | 1118 |
| - | unknown customers | recent (popular) | 0.81 | 0.99 | 1.47 | 0.01 | 1186 |

Index -: artifacts 72.5 MB, peak RSS 158.1 MB, startup 0.04 s.
Docker image team04-recommender: 484.5 MB.

Machine: macOS-26.5, arm, 10 CPUs, Python 3.13.15; 1000 sequential requests per row after 50 warm-up, k = 12.
