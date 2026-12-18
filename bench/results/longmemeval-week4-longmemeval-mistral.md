# longmemeval: ablation (week4-longmemeval-mistral)

- Answer model: `mistral/mistral-small-2603`; judge: `mistral/mistral-small-2603`; dream model: `mistral/mistral-small-2603`; embeddings: `ollama/nomic-embed-text`
- Conversations: e47becba, 7161e7e2, 8a2466db, 0a995998, 6a1eabeb, gpt4_59149c77, 118b2229, c4f10528, 06878be2, 6d550036, 6aeb4375, gpt4_f49edff3, 51a45a95, 89527b6b, 75832dbd, gpt4_59c863d7, 830ce83f, 71017276, 58bf7951, e9327a54, 0edc2aef, b5ef892d, 852ce960, b46e15ed, 1e043500, 4c36ccef, 35a27287, e831120c, 945e3d21, gpt4_fa19884c; subset: `{'conversations': 30, 'questions_per_conversation': None, 'seed': 0}`
- Repeats per setup: 1, 3; dream every 3 sessions; full context capped at 300000 characters
- Prompts: answer_lme_v1 `18f68665ad18`, judge_lme_default_v1 `f68bd40ad42a`, judge_lme_preference_v1 `f1a21028b429`, judge_lme_temporal_v1 `8836c3cf6c0e`, judge_lme_update_v1 `77d54648ddb9`

Accuracy is the mean over repeats ± the sample standard deviation between them; the 95% interval bootstraps over questions. Tokens and latency are per question (latency counts uncached answers only, and includes retrieval). Ingest cost is per session: LLM tokens spent writing memory (tool agent, dreaming or Mem0) and wall-clock seconds, including embedding.

| Setup | Accuracy % | 95% CI | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning | Tokens in | Latency s | Ingest tokens/session | Ingest s/session |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Floor** (none) | 0.0 ± 0.0 | 0–0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 175 | 0.6 | – | – |
| **Ceiling** (full) | 43.3 | 27–60 | 80.0 | 0.0 | 60.0 | 20.0 | 60.0 | 40.0 | 64,257 | 49.8 | 0 | 0 |
| **E** (episodic) | 64.4 ± 1.9 | 48–80 | 66.7 | 6.7 | 100.0 | 40.0 | 100.0 | 73.3 | 4,908 | 1.1 | 0 | 0 |

- Questions scored per repeat: 30.
