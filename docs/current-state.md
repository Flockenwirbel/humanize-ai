# Current state (2026-12-16)

What holds now. Where an older document says otherwise, this page wins; the history is in [timeline.md](timeline.md) and [log/](log/).

## Goal

Make the Qwen3-4B direct writer usable through RL. It rewrites a DeepSeek draft (副刊散文 or 知乎回答) so that it reads as written by a person.

**Usable** (per rewrite): all of

- single-text Sol ≥ 7, the mean of 2 reasoned passes;
- meaning kept: ≥ 50 % of the side-by-side check passes say 传达=是;
- length ≥ 0.85 × the draft.

## Pipeline

- **Data:** `data/tuples.jsonl`, 3,317 human text → task → DeepSeek draft tuples, normalised (no markdown, no line breaks). Essays and Zhihu only. Eval: the 30 drafts in `eval30.json` (from the eval40 set).
- **Code (refactor 12-18):** the `humanize/` package (judge, train, writer, rl, eval, repair, datasets) plus the box shell jobs in `scripts/` (`lib.sh`, `rl/loop_*.sh`, `score_eval30.sh`); old experiment scripts are in `archive/`. Old → new names: [code-map.md](code-map.md).
- **Student prompt:** `PROMPT` in `humanize/prompts.py`, the same in training and generation (`humanize/writer/gen.py`), thinking off.
- **SFT student:** s4r7m6, 936 Gemini targets, LoRA r32, LR 1e-4, 3 epochs, MASKCOPY 6.
- **Clean SFT data:** `data/sft_gemini/clean1`, 569 targets (reasoned Sol mean of 2 ≥ 7, gist kept, ≥ 0.85 × draft).
- **RL:** GRPO with side-by-side Sol scores (`humanize/rl/listwise.py`). Teacher-guided line H was the last one; it stopped on meaning loss.

## Judge

- **Sol** = gpt-6.2-sol through the Codex subscription on the Mac (user, 12-16: the API relay kept failing), medium effort. Answers without reasoning are rejected and retried (`humanize/judge/call.py`).
- **Single-text prompt:** v1 (`humanize/judge/single.py`; AUC 0.96 human vs draft). v5 was tested and rejected.
- **Side-by-side check:** rotated passes for human-likeness, meaning and grammar/word (`humanize/judge/side.py`); a model comparison uses 8 + 8 passes.
- Sol detects human vs AI text well. It is not the user's taste: it scores the shape of the whole text, and the user cleared 41 of the 44 sentences it complained about.

## Where it stands

- RL lines D–H all trade meaning for human-likeness and stop on the meaning rule.
- C1 (clean data, s4r7m6 recipe) is not better than s4r7m6. Both students edit the draft instead of rewriting it: on their own training drafts they keep 0.46 of the draft's 4-grams vs the targets' 0.30, and reach 0.76 × draft vs the targets' 0.93.
- C2 (same clean data, LR 3e-4, 6 epochs) rewrites instead of editing but makes many more errors; epoch 4 vs s4r7m6: usable 11 vs 12, meaning and grammar/word clearly lower (findings §32). **s4r7m6 stays the start.**
- The user's frame (12-15): accept the 4B's limit and get the best out of it; RL should aim at keeping meaning and avoiding errors.
- **Line K (12-16, findings §34):** GRPO from C2 ep4, 10 rounds: usable 15–20 / 120 vs s4r7m6 6–13, more human, still more grammar/word mistakes. Best kept models: rl_k8, rl_k10.
- **Proposal arms (findings §33):** draft, Humanizer-zh, untrained 4B, and every rewriter given the inferred taste score at draft level; Opus with only "humanize it" is best (8/30 usable, almost no errors).
- **Now (12-16):** the student's mistakes are real and minimal repair keeps the human style (§36); repair-training pilot running (`docs/plans/repair-preference-plan.md`). GRPO ranking variants not adopted (§35).

## Rules in force

- **Models:** no Opus calls or subagents unless the user asks. DeepSeek is a writer only; it may also check facts. Gemini (API key in `.env`, or the subscription CLI above its quota floor) writes teacher rewrites.
- **Spending:** the relay key is free to use; log usage and check quality. State call counts first; pilots ≤ 10; stop on 403.
- **GPU boxes:** paratera 1 and paratera2. One persistent SSH connection, no login loops, no `pkill -f` over ssh. Deleting on a box needs the user's approval.
- **Reading:** Claude reads ~2 % of each batch for clear-cut failures only, and shows full paragraphs as examples. Errors and roughness are never evidence of human writing.
- **Process:** pre-register the decision rule before a run; report when a job finishes or fails; stop a run as soon as the answer is clear.

## Superseded (do not follow)

- The proposal's feedback model + DeepSeek as fixed generator (replaced 12-06 by the direct writer).
- User T/F labels and comparisons before 12-04 (discarded). News register (dropped 12-04).
- Forbid-only reward (12-05, reversed 12-06). Detectors, probes and classifiers as reward (closed 12-07).
- Sol through the Codex subscription (12-10 to 12-14; API only since 12-15). The ¥5 relay cap (lifted 12-14).
- Old Sol scores taken without reasoning, including the selection of the old SFT targets.
