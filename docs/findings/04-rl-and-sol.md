# Findings 4: GRPO, Sol reliability and clean SFT data (§24–31, 2026-12-14 to 12-15)

Continues [03-direct-writer-sft.md](03-direct-writer-sft.md). Results from 2026-12-08 to 12-13 are recorded in the decision logs ([../log/](../log/)). Section numbers are kept from the original single log.

## 24. Why GRPO lowered Sol (2026-12-14; line D, fixed reward; scripts/grpo_diag.py; data/rl/D/diag_r1.jsonl, r2/eval)

Setup: SFT student s4r7m6, GRPO 300 drafts × 6 samples, reward = Sol − 3 if meaning lost (every sample) − length floor − 0.5 × (errors − median); LoRA r16, LR 1e-5, β 0.04, 75 steps. Test = 30 drafts × 4 samples, Sol scored twice (subscription).

- **Result.** Round-1 model vs SFT student: Sol 5.26 vs 5.67, Sol ≥ 7 24 % vs 36 %, usable 5.0 % vs 6.7 %, meaning kept 82 % vs 73 %, errors 5.12 vs 5.42. Noise from the data itself (split-half of the 4 samples per draft): sd of the test mean ≈ 0.1; bootstrap over drafts, Sol change −0.45 (95 % −0.72 … −0.18) → real. Usable (±4 of 120) cannot be resolved at this size.
- **The update follows the reward's order.** Log-prob change of each training sample under the round-1 model vs the SFT student, by advantage: < −1 +0.44, −1…−0.3 +0.81, −0.3…0.3 +1.08, 0.3…1 +1.27, > 1 +1.65 (corr 0.29). No bug in the training step.
- **Every bucket rose, but by very little.** Mean +1.06 nats per text is ≈ 0.001 nats per token. Sharpening was checked directly and **ruled out** (scripts/grpo_sharp.py, data/rl/D/sharp_r1.jsonl): on the same test texts the round-1 model and the SFT student differ by 0.002–0.004 nats/token in log-prob and 0.008 in entropy. The round-1 model's outputs are more predictable (−0.55 vs −0.61 nats/token under the SFT model) only because they copy more: at equal copy share they are equally predictable (copy ≥ 50 %: −0.450 vs −0.453; 35–50 %: −0.580 vs −0.602).
- **The reward pays for copying the draft.** Within a draft's 6 samples, advantage vs share of the draft's 4-grams kept: mean corr +0.23 (log-prob change vs copy share 0.36). The meaning penalty and the error count both favour staying close. On the test: copy share 42 % → 47 %, meaning kept 73 % → 82 %.
- **Copying alone does not explain the drop.** At equal copy level Sol fell too: copy ≥ 50 % 6.00 → 5.31, < 50 % 5.65 → 5.23. Bins hold 22–98 texts, so these per-bin gaps are within ≈ 2 sd; the copying shift is the one confirmed mechanism.
- **Which part of the reward pays for copying** (most-copying third minus least-copying third of each draft's samples, in reward points): errors +0.67, meaning penalty +0.38, Sol +0.18, length −0.09. The error count already counts only real mistakes (changes and cuts are excluded in its prompt); the student simply makes more real mistakes when it departs from the draft, and loses the gist more often. Pooled within-draft slope: +10 % copy share = +0.85 reward.
- **Root cause: the reward function.** Each guard is sensible on its own, but together they pay the student for staying close to the AI draft, i.e. for not doing the task.
- **Fix (DECOPY=1 in rl_round.py rows):** subtract the pooled within-draft slope of reward on copy share, so copying neither pays nor costs. On the round-1 data: within-draft corr(advantage, copy) +0.23 → 0.00; every other preference unchanged (usable +0.59 → +0.61, clean usable +1.23 → +1.22, Sol ≥ 8 meaning kept +0.78 → +0.77, Sol ≤ 5 meaning lost −1.26 → −1.19; corr(advantage, Sol) 0.369 → 0.371).
- **Rejected alternative: a learned classifier as reward.** A fixed classifier cannot tell whether the meaning is kept (user, 2026-12-14); the reward needs a judge that reads.
- **Lesson.** Check what the reward pays for _within a group_ against the cheapest behaviour available to the policy (here: copying the input), before training.
- **Fix test (2026-12-14 15:08; round 1 retrained from the SFT student on the same scored samples with DECOPY=1 → rl_dc1; test scored on the API vs the SFT student on the API):** copy share SFT 41.7 %, old r1 47.3 %, fixed r1 44.2 %. Sol 5.58 vs 5.77: −0.19 (95 % −0.47 … +0.10; old reward −0.41/−0.45, CI excluding 0). Sol ≥ 7 31.7 % vs 40 %, usable 6.7 % vs 8.3 % (2 texts), meaning kept 84 % vs 79 %, errors 5.73 vs 5.28, length 0.82 vs 0.81, copies 0. Reading: removing the copy incentive removed most of the copying and the significant Sol drop; one round (KL 0.0007) did not yet improve anything.
- _*The error counter is unreliable (2026-12-14 19:2x; 20 E-r2 test texts re-judged on the API, data/rl/E/recnt*, resol_ on the box).** Error count, same texts: 4.05 at 17:5x vs 6.70 at 19:2x, per-text corr 0.33 → it drifts over time and is mostly noise per text. Sol on the same texts: 6.18 (mean of two passes at 17:5x) vs 5.90 now, corr 0.74 (pass1 vs pass2 0.80) → stable. Consequences: the E-r2 "errors −1.48 (real)" result is retracted (counter drift; E-r3 then read 6.16); error means from evals scored at different times are not comparable; in training the error term (0.5 × count) is mostly noise and was the largest payer for copying. Usable (Sol + meaning + length) does not use the count.

## 25. Making every Sol check reliable (2026-12-14 evening; user: "go rounds until everything regarding Sol is NEVER noisy again"; scripts/sol_list.py, sol_rel.py; data/rl/E/rel)

Measure = what GRPO uses: two independent runs on the same 10 drafts × 6 student samples (round-4 samples); agreement on the within-draft ranking (corr of deviations from the draft mean) and share of sample pairs ordered the same / reversed.

- **Old checks (one call per sample):** human-likeness 0.26 (pairs reversed 17 %, tied 46 %), meaning 0.54, error count 0.57 (and drifting: same texts 4.05 → 6.70 over 1.5 h). The v1 Sol reference also told Sol explicitly that typos and 语病 are not evidence either way, so the human-likeness score ignored errors by design.
- **Side by side (all 6 samples of a draft in one call), 1 pass:** human-likeness 0.53, meaning 0.89, clean-reading 0.87. Human-likeness has a strong position bias (first-listed +1.2–1.7 points); the meaning/clean call has none.
- **Side by side, 6-pass rotation (each sample once in every position, scores averaged):** human-likeness **0.96** (3 % pairs reversed, mean drift 0.01), meaning (share of passes "传达") **0.97** (0 % reversed), clean-reading (1–10, counts only real reader-stopping problems) **0.98**. Cost 12 calls per draft (old: 18), each call longer.
- Validity: clean-reading vs the old error count (mean of 2 counts) −0.56; human-likeness vs clean 0.17, vs meaning −0.04 → three distinct signals.
- **Model comparison, side by side (10 test drafts; 4 SFT + 4 round-2 rewrites per draft in one call; 8-pass rotation; two independent runs, 320 calls):** round-2 minus SFT, human-likeness +0.08 / +0.15, clean −0.12 / −0.09, meaning −0.02 / −0.02; per-draft human-likeness difference agrees across runs at 0.98. Same calls score both models, so drift cancels. Scale note: 8-pass averages compress toward the middle; only 1–2 of 80 rewrites reach a mean of ≥ 7, so "usable = Sol ≥ 7" needs a definition on this scale.
- **Evidence for the reward and the usable definition (2026-12-14 ~21:00).** Within-draft spread on the 10 retest drafts: human-likeness sd 1.19, clean 1.14, 3 × meaning share 1.11; within-draft corr human~clean 0.11, human~meaning −0.06, clean~meaning 0.53. Copy link (within-draft corr with copy share): human −0.23, clean +0.20, meaning −0.03; reward human + clean − 3 × (1 − meaning) → −0.08 (no copy incentive). Anchor test (10 test drafts; human original + AI draft + 4 SFT rewrites side by side, 6-pass rotation, 120 calls): human-likeness original 9.02, draft 2.18 (original above draft 10/10), rewrites 5.24 (45 % of the way from draft to original, max 73 %); **clean: original 6.37, rewrites 7.30, draft 9.85** — the clean score rates real human roughness (e.g. "断续但不间断", 句式杂糅) below the rewrites, and AI polish highest. Usable counts (meaning kept ≥ half the passes, length ≥ 0.85): past 50 % of the draft→original way 2/40, past 60 % 1/40, past 70 % 0/40; meaning + length alone 14/40.
- **Error score narrowed to grammar and word errors only (user 2026-12-14: "what we need to correct is ERROR, say grammatical or word failures"; sol_list.py LIST_PROMPT=check question 2: 病句 + 错别字/多字漏字/用错词或成语/生造词; meaning, consistency, facts vs draft, wording quality, colloquial style excluded).** Two independent 6-pass rotations: within-draft agreement 0.97 (single pass 0.86); meaning in the same call 0.95. Against the old error count (mean of 2): −0.65. Anchors (10 test drafts): human original 6.97, SFT rewrites 8.10, AI draft 9.68. Sol's reasons for the originals list real grammar/word errors (e.g. "还有一些做得不是特别好，可以进步的空间" 句式杂糅; "速冻比" wrong word; "不能太把……太当回事" extra 太). Within-draft spread: human 1.19, grammar/word 0.84, 3 × meaning 1.14; copy link: grammar/word +0.35 (copying the clean draft avoids errors), human −0.23; human + grammar/word − 3 × (1 − meaning) → −0.04 (no copy incentive).
- **Error-injection test (user: "human-likeness don't mean word errors"; data/rl/E/rel/inj_in.json, 10 drafts × 3 rewrites + a copy of each with 3 inserted character errors — doubled word, dropped character, doubled character; side by side, 6-pass rotation, 120 calls):** human-likeness clean 5.80 → with errors 5.80 (identical in 30/30 pairs); grammar/word score 7.70 → 6.05 (lower in 30/30). Human-likeness gives no credit for errors; the grammar/word score catches them every time.

## 26. Line F round 1: the copy incentive returns at full scale (2026-12-14 21:4x)

On all 300 round-1 drafts (SFT's own samples, side-by-side scores) the reward human + grammar/word − 3 × (1 − meaning) − length paid for copying: within-draft corr(advantage, copy share) +0.20. By part (most- minus least-copying third of each draft): grammar/word +0.58, 3 × meaning +0.56, human +0.00, length −0.09. The 10-draft estimate (−0.04, §25) did not hold — human-likeness offset copying there but not on 300 drafts. Run paused after round-1 training; copy-neutral correction (DECOPY, now default in rl_list.py rows; slope 8.23) → corr −0.01, other preferences unchanged (usable-like +1.23 → +1.19, human ≤ 4 −0.79 → −0.81, grammar/word ≤ 6 −0.82 → −0.73, meaning lost −0.75 → −0.67). Round 1 retrained from the SFT student on the same scores (no new Sol calls).

- **Copying rises without being paid (line F rounds 1–3, 2026-12-14 23:5x).** Reward copy-neutral in every round (within-draft corr(advantage, copy) −0.007 / −0.025 / −0.004; top- and bottom-advantage thirds copy equally). Yet copy share of the policy's own samples 0.371 (SFT) → 0.371 (after r1) → 0.420 (after r2), and on the test vs SFT +2.3 pt (r1) → +6.2 pt (r2, 95 % +4.3…+8.1). Side by side vs SFT after r2: human −0.25 (−0.56…+0.05), grammar/word +0.11 (−0.13…+0.36), meaning +0.05 (−0.02…+0.13). Removing the linear copy slope from the advantages does not stop the drift: pushing toward samples that keep the meaning and have fewer errors moves the model toward the draft's wording anyway. Run stopped before round 4.
- **4-pass check reliability (measured from the two 6-pass runs g51/g52, first 4 passes each, 10 drafts):** grammar/word within-draft 0.95 (6-pass 0.97; pairs reversed 6 %), meaning 0.92 (6-pass 0.95; reversed 2 %).

## 27. Line G (reward D20 = 2 × human + grammar/word − 3 × (1 − meaning) − 20 × copy share − length), overnight 2026-12-15

- **G-r1** (= D20 test model; 2 independent evals): human +0.29 / +0.30 (95 % −0.06…+0.67), meaning +5.5 / +1 pt, grammar/word +0.12 / −0.15, copy −1.6 / −2.6 pt (real); usable 12 vs SFT 11.
- **G-r2** (01:57): **human +0.64 (+0.29…+0.98) — the first real human-likeness gain of any RL model**; but **meaning −7.3 pt (−14.2…−0.4)** and **grammar/word −0.28 (−0.51…−0.03)**, copy −7.0 pt (−8.6…−5.5); single-text Sol 5.68, usable 13 vs SFT 13. Stop rule "meaning lower" fired; line stopped before round 4 (round 3 trained, not evaluated). Policy rewrites with meaning lost in ≥ 75 % of passes: 19/120 (SFT 13).
- **What the trade looks like** (data/rl/G/example_meaning_lost_r2.md, full draft + rewrite + Sol's reason): a looser, more personal rewrite (human 8.0) that keeps the material but drops the draft's through-line (tree survival ↔ the legend of finding water ↔ the mother protecting her child) and ends flat ("也想再记几个名字"); plus real errors ("才到吐木秀克吐木秀克" doubled, 句式杂糅).
- Reading: with human-likeness doubled and the copy penalty, the reward bought human-likeness partly with meaning and errors. In D20 the meaning term was the weakest part (within-draft corr with the reward 0.18; meaning loss advantage −0.20).

## 28. The API relay intermittently drops Sol's reasoning (2026-12-15)

- Usage log (box + Mac, every call since 12-14): with reasoning_effort medium on every request, the share of single-text calls answered with **0 reasoning tokens** swings by hour from 3–7 % (12-14 02:00, 12-15 10:00) to 78–88 % (12-14 15:00, 22:00–01:00); side-by-side calls 5–44 %. The reported model is always gpt-6.2-sol (no fingerprint).
- Controlled probe (scripts/api_probe.py, 20 SFT eval rewrites × 5 repeats, 100/100 answered): 21 answers without reasoning, mean score 6.00 vs 5.59 with reasoning; on the 11 texts that got both, **no-reasoning answers score +0.42 higher**; within-text sd 0.97.
- Consequence: single-text Sol depends on the hour's no-reasoning share. The SFT baseline 5.77 (scored 12-14 afternoon, 50–78 % no-reasoning hours) vs 5.40 re-scored 12-15 11:00 (Mac, 12 %) is this, not the student. Any comparison whose two sides were scored at different times is biased; side-by-side comparisons are less exposed (both models in the same call).
- **Correction (same day): not a relay fault — the model itself often skips reasoning at medium effort, on both paths.** Subscription (codex CLI, --json usage): 43 of 60 answers had 0 reasoning tokens; minimal CODEX_HOME (data/codex_min: model + medium + 1-line instructions + link to the login; input 21k → 9.7k tokens) 20 of 60. Fix in scripts/sol_call.py for both paths: an answer with 0 reasoning tokens is rejected and the call retried (MAX_NOREASON 8); usage logged (data/sol_api_usage.jsonl, data/sol_codex_usage.jsonl, field "rejected").
- Reasoned-only, same-time re-score (API, 552 answers, 72 rejected): SFT 5.12, H-r1 4.65, H-r1 − SFT −0.48 (−0.79…−0.18) → H-r1's drop is real.
- Path identity at medium (user: "always medium; subscription and API must be identical"): 20 texts — full codex 6.06 vs API reasoned 5.47 (corr 0.80); codex_min 5.80 vs 5.54 (corr 0.63; codex pass-pass 0.75). 60-text test running.

## 29. Teacher-guided GRPO from the SFT student, round 1 (2026-12-15, line H restart)

- Test (eval30 × 4, SFT scored in the same run, reasoned answers only): **usable 13 vs SFT 9**; single-text Sol 5.11 vs 4.94; side-by-side **human +0.58 (+0.21…+0.98)**, **meaning −10.3 pt (−19.3…−1.5)**, **grammar/word −0.60 (−0.80…−0.39)**, copy −8.7 pt (−10.3…−7.1), length 0.85 vs 0.81. Meaning lost (< 50 % of passes) 28/120 vs SFT 16; stop rule "meaning lower" fired.
- Same trade as G-r2 (no teacher): looser, less copied, more human-reading text that drops the draft's point and adds errors. Example data/rl/H/example_r1_vs_sft.md: the rewrite (human 7.0) keeps the facts but drops the anger at the "不转不是中国人" coercion and ends flat on "安安静静躺在那儿"; errors 从我上初中一直跟着他到上班, 跑得好些年, 他们两个人愣了两秒，居然一个回我.
- The teacher's own text is clean (gw 9.43, meaning 99.9 %); the student takes its freedom (less copying) without its precision — consistent with the 12-13 measurement that the student's errors scale with freshly written text (~24 per 1k fresh tokens).
- **Why it fails (user: "figure out why it fails"; existing data, no calls):**
  1. Not the reward: among the student's own r1 samples, advantage tracked meaning +0.58, grammar/word +0.52, human +0.39, copy −0.21 (within draft); meaning-lost samples mean adv −0.97 (32/323 positive).
  2. Not the ending: draft coverage by fifth is flat-shaped for SFT (.28 .36 .38 .41 .28), model (.26 .30 .31 .34 .23) and teacher (.28 .32 .35 .37 .26).
  3. Errors: 2/3 of the gw drop is predicted by less copying (SFT slope +0.46 gw per +10 pt copy); meaning is not (SFT meaning flat across copy bins 0.85–0.97; model 0.69–0.78 in every bin).
  4. **The student learned "move away from the draft", not the teacher's text:** samples before vs after round 1 (drafts with a teacher rewrite, 1,800 each): copied from draft 37.0 % → 27.4 %, new wording shared with the teacher 7.0 % → 5.0 %. Teacher rows carried 57 % of the positive advantage mass (468 vs 346); the P1 round with the same weights and no teacher rows moved copy only −0.7 pt.
     → Likelihood steps on 300 different teacher texts share one common direction (less draft copying); the specific wording does not transfer. The freer text the student then writes is its own: errors at its usual rate and the point dropped. Same signature as SFT on teacher pairs (12-13: the student's LoRA is a copy-avoidance machine; class-A errors are it replacing correct draft words).

## 30. Targeted edits fail; the SFT targets were chosen by the faulty judge (2026-12-15)

- Probe (20 training drafts, API Sol, reasoned answers only; data/edit_probe): Gemini edits only the AI-tell lines, body verbatim → single-text Sol 3.80, side human 3.54, gw 9.62, meaning 1.00, copy 0.78, usable 0/20. Teacher full rewrite → 4.78, 5.90, 9.31, 0.95, copy 0.33, usable 3/20. SFT student (2 samples/draft) → 5.67, 5.73, 7.58, 0.69, copy 0.38, usable 5/39. → keeping the body keeps the AI style; the within-student "rewording buys nothing" holds only inside its narrow copy range.
- **The teacher rewrites were kept as SFT targets at single-text Sol ≥ 7 via the codex path (12-11/12), which answers without reasoning most of the time (§28); re-scored with reasoning they average 4.78, below the student, usable 3/20.** Re-scoring all 942 kept targets (×2) running.
- **Full re-score of the 987 kept SFT targets (×2, reasoned only; 34 unanswered per pass): mean 5.57; ≥ 7 only 303 (31 %) — essays 45/220 (20 %), Zhihu 258/767 (34 %); pass agreement 0.70.** The student (5.12 on its eval rewrites, same judge) sits just below its data. ~69 % of the SFT targets were admitted by the unreasoned-answer inflation.
- **User marks on 44 sentences reasoned Sol named in its complaints about low-scored (≤ 5) Gemini SFT targets (workbench "Sol 批评的句子", data/sol_flagged/set1.json; 2026-12-15): fine 41, fault 2, neutral 1.** Faults: one advice-style closing line (投保告知, target Sol 3.0) and one closing feeling line (围栏边那半分钟, 3.5). All 6 categories (closing/theme, explaining for the reader, aphorism-like summary, neat contrast, supplied feeling, staged turn/verdict) were fine to the user. A user-supplied human essay (normalised, private references removed) got Sol 8/7/7/8: Sol notes the same closing echo there but discounts it.
- **Sol prompt v5 = v1 minus every AI item the user cleared in the 44 marks (data/sol_v5, reasoned API, 2 passes, 121 texts).** v1: random human 7.37 (≥7 21/30), DeepSeek drafts 3.42 (0/30), AUC 0.96; neat human 8.17 (13/15) vs drafts AUC 1.00; held-out Gemini lows 5.07 (3/30 ≥7); user's essay 9. v5: human 7.57 (23/30), drafts 4.80 (5/30), AUC 0.88; neat 8.47 (15/15), AUC 0.98; Gemini 6.38 (16/30); user's essay 9. → v5 lifts Gemini (+1.3) and DeepSeek drafts (+1.4) alike: a threshold shift that weakens the detector, not a correction. Reasoned v1 passes neat human texts (13/15; 7/15 on 12-14 with unreasoned answers allowed).

## 31. Clean-data SFT (C1, 2026-12-15)

- 4B, s4r7m6 recipe, 547 clean pairs (reasoned Sol 2-pass ≥ 7, gist, length ≥ 0.85). eval30 × 4 vs s4r7m6 same run (bootstrap over drafts): single-text Sol 5.85 vs 5.64, +0.21 (95 % −0.05…+0.47); ≥ 7 39 % vs 36 %; side human +0.29 (−0.09…+0.66); meaning −4.9 pts (−13…+3); gw −0.13 (−0.40…+0.16); copy +0.3 pt; length 0.79 vs 0.81, ≥ 0.85 28 % vs 40 % (−0.225…−0.008); usable 5 vs 9 (−10…+2 pts). **Pre-registered rule: not better (Sol range includes 0).** 33 C1 outputs pass Sol ≥ 7 and meaning but are < 0.85 × draft.
- Both students write short even on their own training drafts (C1 ep3 0.76 × draft vs targets 0.93; s4r7m6 0.81) and keep more of the draft's 4-grams than their targets (0.46 vs 0.30; output–target 0.26). Thinking mode on: the trained students skip the reasoning block (1/240), lengths unchanged.

## 32. Stronger SFT on clean data (C2, 2026-12-15)

- Same 547 pairs, LR 3e-4, 6 epochs: train loss 0.15, held-out loss 1.66 (step 100) → 2.62 (end). On eval30 the draft anchoring breaks: 4-gram share with draft ep2 0.43 / ep4 0.30 / ep6 0.28 (C1 0.42), length 0.78 / 0.85 / 0.90; no memorised training text leaks in.
- Reading 3 full ep6 rewrites: real restructuring in the student's own words, but 4–6 clear errors per text incl. meaning flips (温宿: 园子里的树没有生命; legend declared a later invention). Same pattern as RD2 on 12-10 (same recipe): less copying bought with damage.
- **ep4 vs s4r7m6 (eval30 × 4, same run): usable 11 vs 12; single-text Sol 5.65 vs 5.66; human +0.17 (−0.33…+0.67); meaning −8.9 pt (−17.9…−0.3); grammar/word −0.84 (−1.15…−0.55); copy −10 pt; length 0.87. Stop rule "meaning lower". s4r7m6 stays the start.**

## 33. Proposal arms on eval30 (2026-12-15, reasoned single-text Sol × 2 + side by side 8+8, s4r7m6 scored in the same run)

- **Unrevised draft** (30): single-text Sol 3.38, ≥ 7 0/30, usable 0; side-by-side human 2.51 vs s4r7m6 6.27, gw 9.63, meaning 1.00 (trivially).
- **Humanizer-zh prompting** (deepseek-flash + SKILL.md @ f4518a8, 29 of 30 returned): keeps 98–99 % of the draft; Sol 3.69, ≥ 7 1/29, usable 1/29; side human 2.51 (= draft), gw 9.79.
- **Untrained Qwen3-4B, our prompt** (114 scored): median draft 4-gram share 0.96, 93/120 ≥ 0.9, 3 identical; Sol 3.66, usable 3/114, side human 2.88.
- s4r7m6 usable in these runs: 8/120, 10/120 (12/120 in the C2 ep4 run) — run-to-run spread of the SFT reference.
- **Contrast group (user, 12-15): original → {Opus subagent, GPT = gpt-6.2-sol, Gemini = gemini-4-hydrogen} → Sol, each with (a) inferred taste v4 + rewrite instruction, (b) only "请把这篇文章改得像人写的。"; DeepSeek + taste v4 too. One rewrite per draft (30).**

  | arm                                             | usable   | Sol      | side human | gw       | meaning  | len  |
  | ----------------------------------------------- | -------- | -------- | ---------- | -------- | -------- | ---- |
  | DeepSeek + taste                                | 1/29     | 3.59     | 2.58       | 9.74     | 1.00     | 0.99 |
  | Opus + taste                                    | 1/30     | 3.88     | 2.66       | 9.78     | 1.00     | 1.01 |
  | Gemini + taste                                  | 1/30     | 3.95     | 2.71       | 9.72     | 1.00     | 1.05 |
  | GPT + taste                                     | 1/30     | 3.92     | 3.37       | 9.72     | 0.99     | 1.05 |
  | **Opus + "humanize it"**                        | **8/30** | **5.95** | **5.70**   | **9.75** | **0.96** | 0.86 |
  | Gemini + "humanize it" (preface/notes stripped) | 2/30     | 4.03     | 3.30       | 9.40     | 1.00     | 1.11 |
  | GPT + "humanize it"                             | 1/30     | 4.13     | 3.64       | 9.81     | 0.85     | 1.05 |

  The taste document makes every rewriter timid (barely edits, draft-level scores). With the plain prompt only Opus rewrites; it is the only arm, student or not, that is human-like with almost no errors. Unstripped Gemini plain (21/30 with a preface and change notes) scored 1.62. GPT is the judge's own model family.

## 34. Line K: GRPO from C2 ep4, 10 rounds (2026-12-15/16)

Eval30, 4 rewrites per draft, s4r7m6 rescored in every run. Rounds 3–10 used both boxes (paratera2 wrote half of each round's samples). Sol hit the relay key's usage cap twice (22:38 and 05:46); rounds 2 and 9–10 were rescored after the cap was raised.

|       | usable | Sol  | side human | gw   | meaning | len  | s4r7m6 usable (same run) |
| ----- | ------ | ---- | ---------- | ---- | ------- | ---- | ------------------------ |
| K-r1  | 13/120 | 5.85 | 5.57       | 7.07 | 0.75    | 0.86 | 11                       |
| K-r2  | 17/120 | 5.83 | 5.66       | 7.40 | 0.78    | 0.85 | 12                       |
| K-r3  | 17/120 | 5.90 | 5.46       | 7.43 | 0.83    | 0.86 | 13                       |
| K-r4  | 18/120 | 5.58 | 5.73       | 7.18 | 0.79    | 0.84 | 7                        |
| K-r5  | 20/120 | 5.51 | 5.59       | 7.30 | 0.80    | 0.86 | 6                        |
| K-r6  | 18/119 | 5.53 | 5.76       | 7.39 | 0.77    | 0.84 | 7                        |
| K-r7  | 16/120 | 5.67 | 5.50       | 7.54 | 0.83    | 0.83 | 6                        |
| K-r8  | 19/120 | 5.67 | 5.84       | 7.52 | 0.82    | 0.84 | 6                        |
| K-r9  | 15/120 | 5.61 | 5.62       | 7.64 | 0.80    | 0.86 | 10                       |
| K-r10 | 18/119 | 5.80 | 5.70       | 7.59 | 0.83    | 0.84 | 6                        |

Plateau at 15–20 usable from round 2 on, vs s4r7m6 6–13. K reads more human than s4r7m6 (up to +0.75, round 8) but keeps more grammar/word mistakes (gap −1.1 → about −0.5) and slightly less meaning. Sol's absolute level drifted down during the night (s4r7m6 Sol 5.8 → 4.7–5.0); compare within a row. No fatal gate fired. Kept: rl_k8 (restored from paratera2 after the loop's cleanup deleted it on paratera 1), rl_k9, rl_k10.

## 35. GRPO ranking variants, one round from K-r8 on the round-9 data (2026-12-16)

Same start (rl_k8), same 1,800 scored samples (round 9), same settings; only the within-group comparison differs (`ADV_MODE` in `rl_list.py rows`). Rebuilding the weighted-sum signal reproduced the original rows_k9 byte for byte. Agreement of the new signals with the weighted sum: per-score 0.87 (187 sign flips), "gives nothing up" (Pareto dominance on human / gw / meaning + rules) 0.60 (412 flips).

| one round from K-r8            | usable | Sol  | side human | gw   | meaning | len  |
| ------------------------------ | ------ | ---- | ---------- | ---- | ------- | ---- |
| weighted sum (= K-r9, control) | 10/105 | 5.20 | 5.60       | 7.63 | 0.80    | 0.86 |
| per-score ranking              | 17/120 | 5.55 | 5.62       | 7.44 | 0.80    | 0.86 |
| "gives nothing up"             | 19/119 | 5.66 | 5.67       | 7.30 | 0.75    | 0.86 |

s4r7m6 in the same runs: 2–4/120. Both variants raise usable through higher Sol, but grammar/word gets worse and "gives nothing up" loses meaning — the opposite of their purpose. The control lost 15 items to relay answers without reasoning. One round each; not adopted.

## 36. The student's mistakes are real, and minimal repair keeps the human style (2026-12-16)

- 5 human-reading, error-heavy K-r10 eval rewrites (side human 6.6–7.3, gw 5.3–6.8). A second model (Sonnet subagent) checked each mistake Sol attributed to them: 19 real, 2 acceptable, 0 false alarms, 6 more real ones Sol missed (mixed sentence patterns, wrong collocations, a reversed fact). The trade-off is a capability limit, not a judge artifact.
- Minimal repair of those 5 (only the real mistakes, 0.4–1.7 % of characters): gw 6.17 → 8.30, side human 7.21 → 7.42, single-text Sol 5.75 → 6.30, Sol ≥ 7 1/4 → 3/5; usable 0 → 1/5 (the rest fail length 0.82–0.84).
- Repairer choice: DeepSeek on the same 5 changed 1.5–5.4 % of characters, inserted a clause the author never wrote, and failed 1 of 5 → Sonnet subagents repair.
- Pilot pool: 100 K round-10 training rewrites (gw ≤ 7.5, side human ≥ 6, meaning ≥ 0.5, one per draft), repaired by 10 Sonnet subagents. Gates: 28 pass with length ≥ 0.85 (the rewrites are short: median 0.80 → 0.81 after repair); 62 pass with changed ≤ 5 % and not shorter (absolute length gate off for the pilot). Two arms from K-r10 (merged, = reference): preference training (repaired > original, BETA 0.1, ALPHA 1.0) and imitation of the repaired texts. Scoring pending.

## 37. Examiner checks: significance under Sol, and an independent blind judge (2026-12-16)

- **Under Sol (`scripts/usable_ci.py`, per-draft bootstrap, policy vs s4r7m6 in the same run):** K ahead in 10 of 10 runs (sign test p = 0.001); per-run gap +1.7 to +10.4 pt, 95 % range excludes 0 in 6 of 10; final K-r10 15.1 % vs 5.8 % [+0.9, +17.8].
- **Independent blind judge (6 Sonnet subagents, never used in training or reward; 30 drafts × 4 versions, sample 0 only, labels shuffled per draft, key in `data/arms/blind/key.json`):**

  | version            | human-like (1–10) | clear mistakes / text | mean rank | ranked first |
  | ------------------ | ----------------- | --------------------- | --------- | ------------ |
  | Opus "humanize it" | 6.57              | 0.30                  | 1.57      | 19           |
  | s4r7m6 (SFT)       | 5.13              | 2.77                  | 2.37      | 9            |
  | K-r10 (GRPO)       | 4.60              | 3.60                  | 2.80      | 1            |
  | draft              | 4.03              | 0.57                  | 3.27      | 1            |

  K-r10 above s4r7m6 on 11/30 drafts. The judges agree on the ends (Opus best, draft least human, students add mistakes) and disagree on GRPO vs SFT: the RL gain measured by Sol does not transfer to this judge. One sample per draft and one pass; firmer check (all 4 samples, reshuffled second pass) proposed.

## 38. The student proofreading its own rewrites (2026-12-16)

K-r10 given each of its 120 eval rewrites plus the draft, asked to fix only grammar/word mistakes and dropped facts (TEMP 0.3, `proof_prompt.txt`). It changed all 120 substantially. vs the unproofread rewrites (control, 100 scored after relay no-reasoning drops): gw 7.63 → 7.56, meaning 0.83 → 0.73, length 0.83 → 0.78, side human 5.70 → 6.17, Sol 4.94 → 5.93, usable 8/100 → 12/119. A second rewrite pass, not a repair: the 4B cannot hold "change only the errors". Not adopted.

- **12-16, user reading the first blind group (zhihu/230280932):** the user found only the draft clearly bad, judged both students and Opus fine, could tell Opus (strong model) from the two small models, and read K-r10 as better than s4r7m6 (s4r7m6 shorter). Sonnet had ranked K-r10 last there. Sonnet and Opus are one model family; the Sonnet judge favours Opus-style writing, so its "RL below SFT" verdict is not independent evidence.

## 39. Repair-training pilot result (2026-12-16)

From K-r10 (merged, = reference), 62 repair pairs (findings §36). Preference: BETA 0.1, ALPHA 1.0, LR 5e-6, 2 epochs = 14 steps, final margin 0.18, pair accuracy 0.875. Imitation: LR 5e-5, 2 epochs.

| from K-r10                     | usable | Sol  | side human | gw   | meaning | len  |
| ------------------------------ | ------ | ---- | ---------- | ---- | ------- | ---- |
| K-r10 untouched (control, §38) | 8/100  | 4.94 | 5.70       | 7.63 | 0.83    | 0.83 |
| + preference on repairs        | 13/118 | 5.11 | 5.74       | 7.52 | 0.83    | 0.84 |
| + imitation of repairs         | 14/120 | 5.78 | 5.78       | 7.54 | 0.79    | 0.82 |

s4r7m6 same runs: 5/120, gw 8.0–8.1. Mistakes unchanged; usable within K's 15–20 band. The pilot barely moved the model (14 steps, margin 0.18): too little training to test the idea, not a negative result for it.

- **12-16, user:** "Opus with 'humanize it' does no better when read to me." Opus's lead (§33, §37) holds under Sol and Sonnet only; in the user's reading it is not better than the students. Do not present Opus as better.

## 40. Word-level penalty (#5) result (2026-12-16)

Spans from round 9's Sol check reasons (no new calls), tokens in them adv − 1 (1.9 % of tokens), from K-r8 on round-9 rows. Same scoring run: span 15/120 usable, gw 7.80, meaning 0.84, side human 5.57, len 0.84; control K-r9 (same rows, no spans) 17/120, gw 7.92, meaning 0.83, human 5.39, len 0.86; s4r7m6 10/120, gw 8.30–8.31 in both. No gain on mistakes; not adopted.

## 41. Line L, self-adjusting weights: result (2026-12-16)

From K-r8, 4 rounds; EW/MW ×1.5 per round toward s4r7m6's gw 8.1 / meaning 0.86 (EW 3 → 4.5 → 6.75 → 10.1 → 12 cap; MW 10 → 15 → 22.5 → 33.8 → 40 cap). Same-run evals (L-r3, L-r4 scored via the Codex subscription; earlier rounds via the relay, so compare gaps, not raw values):

| model | usable | SFT same run | gw L / SFT (gap)   | meaning L / SFT | side human L / SFT |
| ----- | ------ | ------------ | ------------------ | --------------- | ------------------ |
| K-r8  | 7/120  | 3            | 7.38 / 8.07 (0.69) | 0.81 / 0.84     | 5.64 / 5.22        |
| L-r1  | 13/120 | 4            | 7.48 / 8.10 (0.62) | 0.81 / 0.84     | 5.71 / 5.24        |
| L-r2  | 15/120 | 5            | 7.80 / 8.24 (0.44) | 0.86 / 0.86     | 4.93 / 4.78        |
| L-r3  | 15/113 | 9            | 7.74 / 8.46 (0.72) | 0.88 / 0.87     | 5.18 / 4.89        |
| L-r4  | 13/115 | 8            | 7.91 / 8.40 (0.49) | 0.87 / 0.88     | 5.58 / 5.35        |

Pre-set rule (promising = gw keeps rising past L-r2, meaning ≈ 0.86, usable within K's 15–20): meaning reaches SFT's level; the gw gap does not keep closing (≈ 0.5, as K-r10); usable at L-r4 below K's range. Not promising; line K stays the main result. Third approach (after §35 rankings and §40 word-level penalty) to leave the mistake gap at ≈ 0.5.

## 42. Out-of-genre test: news and fiction (2026-12-16)

User: "Can you test it on other genres?" 5 THUCNews articles (星座, 彩票, 时尚, 房产, 游戏) + 5 modern-novel excerpts (寒夜, 骆驼祥子, 边城, 棋王, 半生缘; 「」→“”, 著→着), from Hugging Face. Tasks + drafts as data/tuples.jsonl (workbench TASK points + DRAFT, deepseek-flash; 20 calls). K-r10 and s4r7m6 × 4 samples (genre names 新闻 / 小说 added to the prompt via scripts/genre_gen.py). Scored via the Codex subscription (scripts/genre_score.py; data/genre/). 1,250 calls (estimate was ~360): the single-text prompt answered news texts without reasoning almost every time; 20 news items (all human, all drafts, some rewrites) left unscored.

| genre   | version | usable | Sol single | side human | gw   | meaning | len  |
| ------- | ------- | ------ | ---------- | ---------- | ---- | ------- | ---- |
| fiction | human   | —      | 9.83 (3/5) |            |      |         |      |
| fiction | draft   | —      | 4.00       |            |      |         |      |
| fiction | K-r10   | 3/20   | 4.80       | 4.83       | 8.64 | 0.64    | 0.88 |
| fiction | s4r7m6  | 1/20   | 4.55       | 6.08       | 8.87 | 0.85    | 0.90 |
| news    | K-r10   | 0/16   | 3.94       | 5.36       | 8.48 | 0.99    | 0.75 |
| news    | s4r7m6  | 0/8    | 3.75       | 4.53       | 8.61 | 1.00    | 0.82 |

Fiction: K-r10 ahead on usable (3/20 vs 1/20) and single-text Sol (4.80 vs 4.55), behind side by side (4.83 vs 6.08); its lower meaning (0.64) is reorganisation, which the gist gate accepts (user 12-16: fair in fiction). News: K-r10 cuts to 0.75 × draft. Sol separates human from draft in fiction (9.8 vs 4.0) but its single-text prompt does not engage with news. 5 drafts per genre: direction only.

- **12-16, user:** Sol's judge fails on news because news is a highly organised genre: its reference criteria (tidy structure, summary openings, even coverage) are news conventions, so "reads human" does not apply there (consistent with dropping news on 12-04). Read the news rows as a judge–genre mismatch, not a student result; the human news articles got no score, so the mismatch itself is not measured. Only the fiction rows count as an out-of-genre result.

## 43. Blind single-text read, 20 test rewrites (2026-12-16, pending)

10 K-r10 + 10 SFT rewrites from the final K-r10 eval, one per test draft (seed 1216; 14 Zhihu / 6 essay), shown alone, no draft, no label. Key with Sol scores: data/arms/read/key.json (Sol single ≥ 7: K-r10 5/10, SFT 2/9; usable K-r10 2/10, SFT 1/10). Peer-reader pack: data/arms/read/pack/盲读.html; results merged with scripts/read_pack.py merge. No reader results yet.

- **Peer reader lhy (2026-12-17, 29 min, data/arms/read/results/lhy.json):** reads human K-r10 6/10, SFT 6/10 (Sol single ≥ 7: 5/10, 2/9; usable 2/10, 1/10). Agreement with Sol ≥ 7: 10/19; mean Sol of texts lhy passed 5.58 vs rejected 5.71. lhy's 8 "not human" notes are about fluency and logic (awkward connectives, odd causal links, an abrupt sentence, a long run-on, an off-track opening), not AI style.

## 44. Within-round spread and matched-copy grammar/word check on line K (2026-12-18, existing logs, 0 calls)

Two checks on whether the ~0.5 grammar/word gap and the round 2–10 plateau in line K come from unanchored relative training rewards (within-group spread shrinking or late-round ranking noise) or from the anti-copy constraint (`COPYW=10`, `DECOPY=0` in K):

- **Within-draft spread and ranking reliability do not decay across K-r1..r10** (`boxes/paratera1_2026-12-16/hz/data/rl/K/r1..r10`, 1,658–1,705 gated-in samples per round at $T=0.8$):
  - Pooled within-draft sd: `human` 1.28 (r1) → 1.30 (r10) (range 1.28–1.33); `gw` 0.98 → 0.95 (range 0.95–0.99, `< 1 %` of drafts with range ≤ 0.5, mean group max `gw` 8.39–8.58); `meaning` 0.35 → 0.34; pooled reward denominator `sd` (`listwise.py:165`) 5.22 → 5.20 (range 4.97–5.22). Token-level $k_3$ KL to C2 ep4 (`K/status.txt`) stays small: 0.0016 (r2) → 0.0041 (r10) nats/token (`|ratio − 1|` 0.025–0.027 per round).
  - Split-half within-draft ranking correlation from `pass/` (even vs odd rotations, Spearman-Brown full-rotation reliability in brackets): `human` 0.87 (0.93) in r1 → 0.88 (0.94) in r10; `gw` 0.90 (0.95) in r1 → 0.91 (0.96) in r10. `/sd` does not amplify late-round noise.
  - Even with `COPYW=10`, `3 × gw + 10 × meaning` paid more for copying (within-draft `gw` slope +0.52 to +0.62 per +10 pt copy) than `-10 × copy` subtracted, leaving within-draft `corr(adv, copy)` at +0.11 to +0.20; K's test copy share drifted from 0.316 (C2 ep4) up to 0.362 (K-r10, vs s4r7m6 0.417, gap −5.4 pt) until balanced by `2 × human`, `COPYW=10`, and KL to C2. In line L (r1–r4 trained at `EW` 4.5 / 6.75 / 10.125 / 12 and `MW` 15 / 22.5 / 33.75 / 40, `L/weights.txt`), `corr(adv, human)` collapsed from +0.35 to −0.04 (r4) while `corr(adv, copy)` rose to +0.26 (recomputed 12-19); r4 training samples copy 0.346, L-r4 test rewrites 0.389 (s4r7m6 0.417).
- **Matched-copy check on `eval30`** (same-run anchored side-by-side scores, K vs s4r7m6; conditioned on draft to avoid cross-draft difficulty confounding; 2,000-rep per-draft bootstrap 95 % ranges):
  - **K-r10 (`final_r10/eval`):** raw copy 0.362 vs 0.417 (−5.4 pt), raw `gw` gap −0.49 [−0.76, −0.23], raw `human` +0.43. Within-draft fixed-effect regression (`gw ~ draft + policy + copy`, slope +0.59 `gw` per +10 pt copy) puts −0.32 of the −0.49 gap on the lower copy share, leaving a copy-adjusted gap of **−0.17 [−0.42, +0.07]**. On within-draft matched-copy pairs (`|Δcopy| ≤ 4 pt`, 146 pairs across 28/30 drafts, mean Δcopy −0.3 pt), the draft-mean `gw` gap is **−0.10 [−0.37, +0.17]** (pair mean −0.14) while `human` stays +0.15 (+0.22 pair mean) above s4r7m6.
  - **Trajectory at matched copy:** C2 ep4 raw −0.84 → copy-adj −0.12 [−0.44, +0.16] (matched-pair −0.39 [−0.77, −0.02]); K-r1 raw −1.11 → copy-adj −0.62 [−0.95, −0.31]; K-r8 raw −0.61 → copy-adj −0.20 [−0.47, +0.07] (`human` +0.75); K-r10 raw −0.49 → copy-adj −0.17 [−0.42, +0.07]. Pooled across K-r5..r10 (720 vs 720 texts, raw copy −6.7 pt, raw `gw` −0.60): slope +0.60 / 10 pt accounts for −0.40, leaving −0.20 (856 matched pairs: −0.20, `human` +0.17).
  - **Decision:** K-r10 is nearly as clean as s4r7m6 at equal copy share (95 % range includes 0); most of the ~0.5 `gw` gap is the price of rewriting 5–7 pt more of the draft under the anti-copy rules, so no anchored-reward GRPO line is started.
