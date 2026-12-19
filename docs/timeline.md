# Timeline

One line per turning point. Details: decision logs in [log/](log/), measured results in [findings/](findings/) (section numbers §N are the same as in the former single `findings.md`).

## Phase 0 — Literature, proposal and pilot pipeline (2026-10-14 to 11-20)

- **10-14** Literature search (RL4F, LAMP, AI-Slop to AI-Polish, format bias) and proposal draft v0.1: an RL feedback policy for Chinese expression ([literature/](literature/), [plans/proposal-draft.md](plans/proposal-draft.md)).
- **10-18** Formal course proposal written and compiled ([../proposal/proposal.tex](../proposal/proposal.tex)).
- **10-27 – 10-30** Proposal updated; PPO prototype and offline human-review workflow specified ([plans/framework-requirements-concept.md](plans/framework-requirements-concept.md)); exploratory GPT vs GLM long-form essay comparisons ([../examples/](../examples/)).
- **11-10 – 11-12** Pre-2020 corpus pipeline and project scaffold: THUCNews sampler ([../archive/fetch_thucnews.py](../archive/fetch_thucnews.py)), three-genre unordered-points task design ([plans/materials-plan.md](plans/materials-plan.md)), multi-corpus sampler across People's Daily, Zhihu-KOL and THUCNews ([../archive/fetch_corpus.py](../archive/fetch_corpus.py)), GLM revision check, and `workbench` package setup ([../workbench/overlap.py](../workbench/overlap.py)).
- **11-16 – 11-17** Fact-checking module ([../workbench/facts.py](../workbench/facts.py)) and batch runner ([../archive/pilot_batch.py](../archive/pilot_batch.py)) built; 60-text curated pilot corpus (`pilot.jsonl`) finalised and initial pilot batches generated.

## Phase 1 — Feedback model and human labels (11-21 to 12-03) · [findings 1](findings/01-feedback-model-and-judges.md)

- **11-21** Early pilot DB outputs wiped for a clean rebuild starting from one essay (20429).
- **11-22 – 11-23** End-to-end workbench pipeline ([../archive/pipeline.py](../archive/pipeline.py)) and Claude-judge pass test adopted (reading pass, facts, counts ±25 % of the original).
- **11-27** Prompted Qwen3-4B baseline: 7/20 accepted by the user. Proxy reward chosen for RL; LLM judges near chance on essays (§2–4).
- **12-01** Teacher v2; pairwise reward (revision vs its own draft) decided; heavy tasks replaced by light fact-only tasks (§5–8).
- **12-02** Opus as pairwise judge tried (self-preference exposed); no Opus from then on (cost, §9–10).
- **12-03** Human-vs-AI classifier as reward latches onto layout on raw text and corpus provenance after normalisation (§11).

## Phase 2 — Detectors and probes inside Qwen (12-04 to 12-07) · [findings 2](findings/02-detectors-and-probes.md) · [log](log/2026-12-04_to_12-07.md)

- **12-04** All user T/F labels discarded as inconsistent. News dropped: essays and Zhihu only. Activation probe and SAE features (§12–13).
- **12-05** Paraphrase control and edit test (§14–15): edits move a draft 1–3 % toward human. Claude reads ~2 % samples from now on.
- **12-06** Style reward check; prompting DeepSeek fails to move its style (§16–17). **Switch to the direct writer: Qwen3-4B rewrites the draft itself** (leaves the proposal's feedback-model design). Style may be rewarded; DeepSeek may check facts.
- **12-07** SFT v2/v3, fact retention (§18–21). Controlled-detector plan, then **detector line closed** (§22–23, Goodhart). GPU box lost overnight.

## Phase 3 — Finding a writer and a judge (12-08 to 12-11) · [findings 3](findings/03-direct-writer-sft.md) · logs [12-08 to 12-10](log/2026-12-08_to_12-10.md), [12-11](log/2026-12-11.md)

- **12-08/09** New box. Filtered SFT round 1 worse than v1; n-gram ban at decoding.
- **12-10** Round 2 stopped as a Goodhart result (micro-substitution). Redraft, de-habit and list writers fail or edit lightly. **Sol (gpt-6.2-sol via Codex) chosen as judge** (20/20 human vs draft). Content-fixed smell probe and its location in the network.
- **12-11** Data reduced to `data/tuples.jsonl` (3,317 tuples) and normalised. Round 0 with Sol. Rule: errors are not human evidence. **Gemini becomes the teacher**; SFT data built (402 kept). First working student (run2), DPO rounds 1–2.

## Phase 4 — SFT student s4r7m6 (12-12 to 12-13 morning) · [log](log/2026-12-12_to_12-13.md)

- **12-12** SFT3 beats DPO. Gemini told to write ≥ 0.9 × draft; ≥ 0.9 targets teach copying (run4); 8B no better than 4B. Gemini API key added.
- **12-13 00:00–09:00** Copy masking (MASKCOPY) and decoding bans. Bans raise Sol by adding errors, so masking is kept. **s4r7m6 (936 pairs, MASKCOPY 6) = the SFT student** (Sol 5.73).

## Phase 5 — Reliable Sol checks, reward debugging and clean SFT (12-13 to 12-15) · [findings 4](findings/04-rl-and-sol.md) · [log](log/2026-12-13_to_12-15.md)

- **12-13 day** Error counts (~23 errors / 1k fresh tokens on 4B vs 5.7 on Gemini), DPO fix pairs, sentence rerank. User: RL is the core. Online DPO line.
- **12-14** GRPO lines A–E. Subscription Sol runs out; reward bug in line C; naive guards pay for copying in line D (§24). **Sol checks made reliable**: side-by-side rotated passes (§25). Copy-neutral line F still drifts toward copying (§26).
- **12-15 morning** Line G (§27) stops on meaning. **Sol intermittently skips reasoning at medium effort** (§28), so 0-reasoning answers are rejected and retried. Teacher-guided GRPO line H: human-likeness up, meaning down (§29).
- **12-15 afternoon** Old SFT targets audited under reasoned Sol (§30); user's 44 sentence marks clear Sol's line-level complaints; prompt v5 rejected. **Clean SFT set `clean1`** (547 train / 22 val targets).
- **12-15 evening/night** `C1` (clean data, `s4r7m6` recipe) stays draft-anchored (§31). **`C2` (LR 3e-4, epoch 4)** breaks draft anchoring ($c = 0.32$, §32) and becomes the RL starting point. Prompt and frontier baselines scored on `eval30` (§33). **Line K started** from `C2`.

## Phase 6 — Line K, variants, external checks and final report (12-16 to 12-19) · [findings 4](findings/04-rl-and-sol.md) · [log](log/2026-12-16.md)

- **12-16** **Line K completes 10 GRPO rounds** (§34): beats `s4r7m6` in all 10 rounds (`15.1 %` vs `5.8 %` final usable rate). Error audit confirms real fresh-text slips (§36); GRPO ranking variants (§35), self-proofreading (§38), 14-step repair pilot (§39), word-span penalty (§40), and self-adjusting weights **line L** (§41) leave the `~0.5` grammar/word gap unchanged. Out-of-genre checks on fiction and news (§42); blind Sonnet judge (§37). Combined `C2 + K-r10` adapter uploaded to Hugging Face.
- **12-17** Blind single-text peer-reader check returned (`lhy`, `6/10` human on both `K-r10` and `s4r7m6`; §43). Literature bibliography finalised ([../report/references.bib](../report/references.bib)).
- **12-18** Live code refactored into the `humanize/` package ([code-map.md](code-map.md)). Within-round ranking reliability (`0.92–0.96`) and matched-copy regression (`-0.49` raw `gw` gap → `-0.17` copy-adjusted; §44).
- **12-19** GitHub repository and Hugging Face `K-r10` adapter made public; final report audited and compiled ([../report/report.tex](../report/report.tex)).
