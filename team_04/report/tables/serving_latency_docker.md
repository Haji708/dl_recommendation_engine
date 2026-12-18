# Serving latency

| Index | Requests for | Model (served by) | p50 ms | p95 ms | p99 ms | Server p95 ms | Req/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| flat | known customers | two_tower | 1.86 | 2.19 | 2.76 | 0.99 | 525 |
| flat | known customers | recent | 0.87 | 1.06 | 1.49 | 0.01 | 1110 |
| flat | known customers | popular | 0.90 | 1.14 | 1.57 | 0.01 | 1068 |
| flat | unknown customers | two_tower (popular) | 0.83 | 0.96 | 1.40 | 0.01 | 1176 |

Index flat: artifacts 191.3 MB, peak RSS 315.9 MB, startup 0.15 s.
Docker image team04-recommender: 484.9 MB (artifacts 201.0 MB, python packages 125.0 MB, code 0.0 MB, python base image 158.9 MB).

Machine: macOS-26.5, arm, 10 CPUs, Python 3.13.15; 1000 sequential requests per row after 50 warm-up, k = 12.
