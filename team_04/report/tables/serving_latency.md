# Serving latency

| Index | Requests for | Model (served by) | p50 ms | p95 ms | p99 ms | Server p95 ms | Req/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| flat | known customers | two_tower | 0.96 | 1.13 | 1.41 | 0.50 | 1013 |
| flat | known customers | recent | 0.49 | 0.54 | 0.59 | 0.01 | 2012 |
| flat | known customers | popular | 0.49 | 0.51 | 0.54 | 0.01 | 2060 |
| flat | unknown customers | two_tower (popular) | 0.44 | 0.47 | 0.50 | 0.01 | 2224 |
| hnsw | known customers | two_tower | 0.67 | 0.73 | 0.80 | 0.20 | 1479 |
| hnsw | known customers | recent | 0.49 | 0.52 | 0.56 | 0.01 | 2017 |
| hnsw | known customers | popular | 0.49 | 0.52 | 0.55 | 0.01 | 2030 |
| hnsw | unknown customers | two_tower (popular) | 0.44 | 0.47 | 0.49 | 0.01 | 2226 |

Index flat: artifacts 191.3 MB, peak RSS 332.0 MB, startup 0.14 s.
Index hnsw: artifacts 191.3 MB, peak RSS 365.1 MB, startup 0.63 s.

Machine: macOS-26.5, arm, 10 CPUs, Python 3.13.15; 1000 sequential requests per row after 50 warm-up, k = 12.
