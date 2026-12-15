# Timeline

One line per turning point. Details: decision logs in [log/](log/), measured results in [findings/](findings/) (section numbers §N are the same as in the former single `findings.md`).

## Phase 0 — Topic and proposal (2026-10-14 to 11-11)

- **10-14** Literature search and proposal draft v0.1: an RL feedback policy for Chinese expression ([literature/](literature/), [plans/proposal-draft.md](plans/proposal-draft.md)).
- **10-30** Requirements concept for a PPO prototype with human review ([plans/framework-requirements-concept.md](plans/framework-requirements-concept.md)).
- **11-11** Materials plan: essays, Zhihu and news; human text → writing task → DeepSeek draft ([plans/materials-plan.md](plans/materials-plan.md)).

## Phase 1 — Feedback model and human labels (11-21 to 12-03) · [findings 1](findings/01-feedback-model-and-judges.md)

- **11-21** All generated data wiped; rebuild from one essay (20429).
- **11-22** Claude-judge pass test adopted (reading pass, facts, counts ±25 % of the original).
- **11-27** Prompted Qwen3-4B baseline: 7/20 accepted by the user. Proxy reward chosen for RL; LLM judges near chance on essays.
- **12-01** Teacher v2; pairwise reward (revision vs its own draft) decided; heavy tasks rejected.
- **12-02** Opus as pairwise judge tried; no Opus from then on (cost).
- **12-03** Human-vs-AI classifier as reward (§11).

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

## Phase 5 — RL on the student (12-13 to 12-15) · [findings 4](findings/04-rl-and-sol.md) · [log](log/2026-12-13_to_12-15.md)

- **12-13 day** Error counts, DPO fix pairs, sentence rerank. User: RL is the core. Online DPO line.
- **12-14** GRPO lines A–E. Subscription Sol runs out; reward bug in line C; GRPO lowers Sol (§24). **Sol checks made reliable**: side-by-side rotated passes (§25). Line F (§26).
- **12-15 morning** Line G (§27) stops on meaning. **The API relay sometimes drops Sol's reasoning** (§28), so only reasoned answers count; API only. Teacher-guided GRPO line H: human-likeness up, meaning down, stop rule fires twice (§29).
- **12-15 afternoon** The SFT targets had been chosen by unreasoned Sol (§30). The user's marks: Sol's sentence complaints are not the user's faults; prompt v5 rejected. **Clean SFT set clean1** (569 targets).
- **12-15 evening** C1 (clean data): not better than s4r7m6 (§31). Students edit the draft rather than rewrite it. C2 (stronger SFT, same data) started.
