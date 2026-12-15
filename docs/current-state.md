# Current state (2026-12-15)

What holds now. Where an older document says otherwise, this page wins; the history is in [timeline.md](timeline.md) and [log/](log/).

## Goal

Make the Qwen3-4B direct writer usable through RL. It rewrites a DeepSeek draft (副刊散文 or 知乎回答) so that it reads as written by a person.

**Usable** (per rewrite): all of

- single-text Sol ≥ 7, the mean of 2 reasoned passes;
- meaning kept: ≥ 50 % of the side-by-side check passes say 传达=是;
- length ≥ 0.85 × the draft.

## Pipeline

- **Data:** `data/tuples.jsonl`, 3,317 human text → task → DeepSeek draft tuples, normalised (no markdown, no line breaks). Essays and Zhihu only. Eval: the 30 drafts in `eval30.json` (from the eval40 set).
- **Student prompt:** `PROMPT` in `scripts/sft_train.py`, the same in training and generation (`writer_gen.py`), thinking off.
- **SFT student:** s4r7m6, 936 Gemini targets, LoRA r32, LR 1e-4, 3 epochs, MASKCOPY 6.
- **Clean SFT data:** `data/sft_gemini/clean1`, 569 targets (reasoned Sol mean of 2 ≥ 7, gist kept, ≥ 0.85 × draft).
- **RL:** GRPO with side-by-side Sol scores (`scripts/rl_list.py`). Teacher-guided line H was the last one; it stopped on meaning loss.

## Judge

- **Sol** = gpt-6.2-sol through the API relay only, medium effort. Answers without reasoning are rejected and retried (`scripts/sol_call.py`).
- **Single-text prompt:** v1 (`scripts/codex_absolute.py`; AUC 0.96 human vs draft). v5 was tested and rejected.
- **Side-by-side check:** rotated passes for human-likeness, meaning and grammar/word (`scripts/sol_list.py`); a model comparison uses 8 + 8 passes.
- Sol detects human vs AI text well. It is not the user's taste: it scores the shape of the whole text, and the user cleared 41 of the 44 sentences it complained about.

## Where it stands

- RL lines D–H all trade meaning for human-likeness and stop on the meaning rule.
- C1 (clean data, s4r7m6 recipe) is not better than s4r7m6. Both students edit the draft instead of rewriting it: on their own training drafts they keep 0.46 of the draft's 4-grams vs the targets' 0.30, and reach 0.76 × draft vs the targets' 0.93.
- **Running:** C2, the same clean data with stronger training (LR 3e-4, 6 epochs); eval at epochs 2, 4 and 6. It replaces s4r7m6 only if single-text Sol is higher with the 95 % range above 0, meaning is not lower, and the share ≥ 0.85 × draft is not lower.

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
