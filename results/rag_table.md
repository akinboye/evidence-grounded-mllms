| Policy | Accuracy | Retrieval rate | Latency (s/question) |
|---|---|---|---|
| never retrieve | 0.200 | 0.00 | 0.99 |
| always retrieve | 0.260 | 1.00 | 1.23 |
| retrieve if confidence < 0.5 | 0.227 | 0.46 | 1.10 |
| retrieve if confidence < 0.7 | 0.247 | 0.69 | 1.15 |
| retrieve if confidence < 0.9 | 0.267 | 0.85 | 1.19 |

n = 150; recall@3 = 0.480; retrieval helped 16, hurt 7; RAG accuracy when the right article was retrieved 0.4305555555555556, when it was not 0.10256410256410256; entity identification 0.640
