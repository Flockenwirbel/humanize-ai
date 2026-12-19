# Current state (2026-12-19)

Final state of the project. For the chronological history, see [timeline.md](timeline.md), [log/](log/) and [findings/](findings/); for the final paper, see [../report/report.pdf](../report/report.pdf) ([../report/report.tex](../report/report.tex)).

## Goal

Train a Qwen3-4B direct writer with RL to revise DeepSeek Chinese drafts (副刊散文 and 知乎回答) into human-reading prose while preserving meaning.

**Usable** (per rewrite): all of

- single-text Sol ≥ 7, the mean of 2 reasoned passes;
- meaning kept: ≥ 50 % of the side-by-side check passes say 传达=是;
- length ≥ 0.85 × the draft.

## Pipeline & Releases

- **Data:** `data/tuples.jsonl`, 3,317 human text → unordered task points → DeepSeek draft tuples, normalised to plain prose (no Markdown, no line breaks). Essays (321) and Zhihu (2,996), predating 2020. Held-out test set: 30 drafts (`eval30.json`: 10 essays, 20 Zhihu, 4 rewrites/draft at $T = 0.7$).
- **Code:** the `humanize/` package (`judge`, `train`, `writer`, `rl`, `eval`, `repair`, `datasets`) plus shell jobs in `scripts/` (`lib.sh`, `rl/loop_*.sh`, `score_eval30.sh`); retired experiment scripts live in `archive/` ([code-map.md](code-map.md)).
- **Student prompt:** `PROMPT` in `humanize/prompts.py`, identical in training and generation (`humanize/writer/gen.py`), thinking disabled.
- **SFT baseline (`s4r7m6`):** Qwen3-4B, rank-32 LoRA, 936 Gemini teacher targets, LR `1e-4`, 3 epochs, `MASKCOPY=6` ($c = 0.42$ on `eval30`).
- **RL initialisation (`C2`):** 547 verified usable teacher targets (`data/sft_gemini/clean1`), LR `3e-4`, epoch 4 of 6 ($c = 0.32$ on `eval30`, breaking draft anchoring).
- **GRPO (`line K`, 10 rounds):** fresh rank-16 LoRA on merged `C2`, 300 drafts × 6 samples/round ($T = 0.8$), reward $2h - 3(10 - g) - 10(1 - m) - 10\max(0, 0.85 - \ell) - 10c$ (`humanize/rl/listwise.py`).
- **Released model:** combined `C2 + K-r10` LoRA adapter (`rank 48`), public at `https://huggingface.co/Flockenwirbel/humanize-qwen3-4b-k10`.

## Judge

- **Sol** = `gpt-6.2-sol` at medium reasoning effort; responses with 0 reasoning tokens are rejected and retried (`humanize/judge/call.py`).
- **Single-text prompt:** v1 (`humanize/judge/single.py`; AUC 0.96 human vs draft, 1.00 on neat human texts).
- **Side-by-side check:** rotated candidate orders for human-likeness ($h$), grammar/word accuracy ($g$), and meaning kept ($m$) (`humanize/judge/side.py`, within-draft agreement 0.96–0.98 on 6-pass rotation; 0.92–0.96 split-half reliability across all 10 training rounds). Every evaluation rescores frozen `s4r7m6` alongside the policy in the same run (`8 + 8` passes).

## Summary of Results

- **Line K vs SFT (§34, §44):** `line K` beats rescored `s4r7m6` on usable rate in all 10 rounds (+1.7 to +10.4 pp; 95 % per-draft bootstrap > 0 in 5 rounds, ≥ 0 in 6), reaching **15.1 % (18/119) vs 5.8 % (6/103)** in `K-r10` ([+0.9, +17.8] pp). Side-by-side human-likeness rises (up to +0.75 in round 8) with ~0.5 points lower grammar/word score ($7.59$ vs $8.09$ in round 10); within-draft matched-copy regression attributes $-0.32$ of the $-0.49$ raw `gw` gap to `K-r10` copying 5.4 pp less of the draft (copy-adjusted gap $-0.17$ [$-0.42$, $+0.07$]).
- **Prompt & frontier baselines (§33):** unrevised drafts (0/30), `Humanizer-zh` (1/29), untrained Qwen3-4B (3/114), and taste-document prompting across DeepSeek/Opus/Gemini/GPT (1/29–1/30) stay near zero; unconstrained `"humanize it"` reaches 8/30 under Sol only on Opus (Gemini 2/30, GPT 1/30).
- **Variants (§24–32, §35–41):** detectors/probes failed via layout, provenance, content loss, and noise (§11–23); unpenalised or slope-neutral guards drifted to draft copying (`D`, `F`); ranking variants, word-span penalties, self-proofreading, a 14-step repair pilot, and 4× adaptive error/meaning weights (`line L`) did not close the ~0.5 `gw` gap.
- **Out-of-genre & external checks (§37, §42–43):** gains do not transfer cleanly to unseen fiction (3/20 vs 1/20 usable, lower side-by-side human/meaning) or news (single-text prompt skips reasoning); blind Sonnet (Opus family) prefers `s4r7m6` (4.60 vs 5.13), and a blind peer reader (`lhy`, $n = 20$) rates both `K-r10` and `s4r7m6` human at 6/10, rejecting fluency/logic slips rather than AI templates.

## Superseded (historical record only)

- The proposal's feedback model + DeepSeek as fixed generator (replaced 12-06 by the direct writer).
- User T/F labels and comparisons before 12-04 (discarded as inconsistent). News register in training/main eval (dropped 12-04).
- Detectors, activation probes, and classifiers as training rewards (closed 12-07).
- Unreasoned Sol responses and old SFT target filtering without reasoning enforcement (replaced 12-15).
