# locomo: ablation (week4-locomo-mistral)

- Answer model: `mistral/mistral-small-2603`; judge: `mistral/mistral-small-2603`; dream model: `mistral/mistral-small-2603`; embeddings: `ollama/nomic-embed-text`
- Conversations: conv-26, conv-30; subset: `{'conversations': 2, 'questions_per_conversation': 30, 'seed': 0}`
- Repeats per setup: 3; dream every 3 sessions; full context capped at 100000 characters
- Prompts: answer_v1 `8c27bfe97154`, judge_v1 `aec2c7d9c6ad`

Accuracy is the mean over repeats ± the sample standard deviation between them; the 95% interval bootstraps over questions. Tokens and latency are per question (latency counts uncached answers only, and includes retrieval). Ingest cost is per session: LLM tokens spent writing memory (tool agent, dreaming or Mem0) and wall-clock seconds, including embedding.

| Setup | Accuracy % | 95% CI | multi_hop | open_domain | single_hop | temporal | Tokens in | Latency s | Ingest tokens/session | Ingest s/session |
|---|---|---|---|---|---|---|---|---|---|---|
| **Floor** (none) | 16.7 ± 1.7 | 8–26 | 0.0 | 33.3 | 28.6 | 5.9 | 107 | 0.4 | – | – |
| **Ceiling** (full) | 69.4 ± 1.0 | 58–80 | 63.9 | 66.7 | 82.1 | 52.9 | 15,206 | 2.5 | 0 | 0 |
| **E** (episodic) | 62.2 ± 2.5 | 49–73 | 58.3 | 55.6 | 72.6 | 49.0 | 721 | 2.3 | 0 | 0 |
| **D-tools** (tools) | 69.4 ± 1.0 | 59–79 | 52.8 | 44.4 | 66.7 | 90.2 | 874 | 0.5 | 7,913 | 5 |
| **D-dream** (dream) | 57.8 ± 1.9 | 47–68 | 41.7 | 55.6 | 44.0 | 92.2 | 2,019 | 0.5 | 3,014 | 3 |
| **D-both** (both) | 66.1 ± 4.2 | 56–76 | 38.9 | 55.6 | 64.3 | 90.2 | 911 | 0.7 | 12,477 | 10 |
| **Remfold** (remfold) | 77.2 ± 3.9 | 67–86 | 55.6 | 44.4 | 79.8 | 94.1 | 1,531 | 0.7 | 12,477 | 10 |
| **Mem0** (mem0) | 68.3 ± 4.4 | 59–78 | 52.8 | 88.9 | 73.8 | 66.7 | 543 | 0.6 | 23,969 | 7 |

- Questions scored per repeat: 60.
