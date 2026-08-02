### nfcorpus

Medical information retrieval, 3.6k documents. 3633 documents, 323 judged queries.

| Strategy | nDCG@10 | Recall@50 | MRR@10 | P@5 | s/query | API key |
|:---|:---|:---|:---|:---|:---|:---|
| `hybrid-rrf` | 0.3566 <sub>[0.320, 0.393]</sub> | 0.2630 <sub>[0.235, 0.292]</sub> | 0.5645 <sub>[0.516, 0.610]</sub> | 0.3337 <sub>[0.298, 0.368]</sub> | 0.018 | no |
| `dense+rerank` | 0.3500 <sub>[0.316, 0.386]</sub> | 0.2591 <sub>[0.231, 0.289]</sub> | 0.5734 <sub>[0.524, 0.621]</sub> | 0.3251 <sub>[0.290, 0.361]</sub> | 1.144 | no |
| `dense` | 0.3371 <sub>[0.302, 0.370]</sub> | 0.2591 <sub>[0.231, 0.289]</sub> | 0.5299 <sub>[0.481, 0.574]</sub> | 0.3238 <sub>[0.286, 0.360]</sub> | 0.027 | no |
| `bm25` | 0.3210 <sub>[0.288, 0.355]</sub> | 0.2179 <sub>[0.190, 0.247]</sub> | 0.5284 <sub>[0.479, 0.576]</sub> | 0.3003 <sub>[0.267, 0.336]</sub> | 0.000 | no |

<details>
<summary>Pairwise significance (nDCG@10, paired permutation test)</summary>

| | `bm25` | `dense` | `dense+rerank` | `hybrid-rrf` |
|:---|:---|:---|:---|:---|
| `bm25` | - | 0.139 | **0.003** | **0.000** |
| `dense` | 0.139 | - | 0.053 | **0.006** |
| `dense+rerank` | **0.003** | 0.053 | - | 0.376 |
| `hybrid-rrf` | **0.000** | **0.006** | 0.376 | - |

</details>

<details>
<summary>nDCG@10 by query type (bucketed by the rarest term in the query)</summary>

| Strategy | rare-term (n=213) | mixed (n=104) | common-words (n=6) |
|:---|:---|:---|:---|
| `bm25` | 0.2710 | 0.4175 | 0.4229 |
| `dense` | 0.2801 | 0.4431 | 0.5218 |
| `dense+rerank` | 0.2869 | 0.4672 | 0.5572 |
| `hybrid-rrf` | 0.3036 | 0.4537 | 0.5565 |

</details>

### scifact

Scientific claim verification, 5k abstracts. 5183 documents, 300 judged queries.

| Strategy | nDCG@10 | Recall@50 | MRR@10 | P@5 | s/query | API key |
|:---|:---|:---|:---|:---|:---|:---|
| `hybrid-rrf` | 0.7289 <sub>[0.686, 0.771]</sub> | 0.9500 <sub>[0.925, 0.973]</sub> | 0.6938 <sub>[0.648, 0.737]</sub> | 0.1740 <sub>[0.163, 0.186]</sub> | 0.035 | no |
| `dense` | 0.7200 <sub>[0.677, 0.763]</sub> | 0.9283 <sub>[0.898, 0.955]</sub> | 0.6845 <sub>[0.636, 0.729]</sub> | 0.1700 <sub>[0.157, 0.183]</sub> | 0.135 | no |
| `dense+rerank` | 0.6995 <sub>[0.658, 0.743]</sub> | 0.9283 <sub>[0.898, 0.955]</sub> | 0.6655 <sub>[0.620, 0.713]</sub> | 0.1660 <sub>[0.153, 0.179]</sub> | 1.301 | no |
| `bm25` | 0.6863 <sub>[0.643, 0.731]</sub> | 0.8852 <sub>[0.850, 0.921]</sub> | 0.6492 <sub>[0.603, 0.698]</sub> | 0.1587 <sub>[0.147, 0.170]</sub> | 0.001 | no |

<details>
<summary>Pairwise significance (nDCG@10, paired permutation test)</summary>

| | `bm25` | `dense` | `dense+rerank` | `hybrid-rrf` |
|:---|:---|:---|:---|:---|
| `bm25` | - | **0.048** | 0.394 | **0.000** |
| `dense` | **0.048** | - | 0.128 | 0.468 |
| `dense+rerank` | 0.394 | 0.128 | - | **0.034** |
| `hybrid-rrf` | **0.000** | 0.468 | **0.034** | - |

</details>

<details>
<summary>nDCG@10 by query type (bucketed by the rarest term in the query)</summary>

| Strategy | rare-term (n=251) | mixed (n=49) |
|:---|:---|:---|
| `bm25` | 0.7133 | 0.5481 |
| `dense` | 0.7295 | 0.6712 |
| `dense+rerank` | 0.7235 | 0.5764 |
| `hybrid-rrf` | 0.7439 | 0.6518 |

</details>

Embeddings: `BAAI/bge-small-en-v1.5`, reranker: `cross-encoder/ms-marco-MiniLM-L6-v2`, top-k: 50, seed: 42. Intervals are 95% percentile bootstrap over 1000 resamples of the query set.