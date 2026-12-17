# Serving latency

| Index | Requests for | Model (served by) | p50 ms | p95 ms | p99 ms | Server p95 ms | Req/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| - | known customers | recent | 0.48 | 0.53 | 0.58 | 0.01 | 2030 |
| - | known customers | popular | 0.48 | 0.52 | 0.59 | 0.01 | 2045 |
| - | unknown customers | recent (popular) | 0.44 | 0.47 | 0.50 | 0.01 | 2215 |

Index -: artifacts 72.5 MB, peak RSS 171.3 MB, startup 0.02 s.

Machine: macOS-26.5, arm, 10 CPUs, Python 3.13.15; 1000 sequential requests per row after 50 warm-up, k = 12.
