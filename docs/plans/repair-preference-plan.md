# Next training step: learn from repaired own mistakes (draft for discussion, 2026-12-16)

Status: proposal for review. Nothing here has been adopted by the user yet.

## Where we are (measured)

- Line K (GRPO from C2 ep4, 10 rounds) plateaued: usable 15–20 / 120 on eval30 vs s4r7m6 6–13 in the same runs. K reads more human (+0.3 to +0.75 side by side) but makes more grammar/word mistakes (7.5–7.6 vs 8.1) and keeps slightly less meaning (0.80–0.83 vs 0.86). Final K-r10: usable 18/119.
- The mistakes are real. On 5 error-heavy, human-reading K-r10 rewrites, a second model checked every mistake Sol attributed to them: 19 real, 2 acceptable, 0 false alarms, 6 more real ones Sol missed (mixed sentence patterns, wrong collocations, a reversed fact).
- Minimal repair works on those 5. Fixing only the real mistakes (0.4–1.7 % of characters changed) took grammar/word 6.17 → 8.30, side-by-side human 7.21 → 7.42, single-text Sol 5.75 → 6.30, Sol ≥ 7 1/4 → 3/5. Usable 0 → 1/5; the rest fail the length rule (0.82–0.84 < 0.85).
- Pending at the time of writing: GRPO ranking variants (per-score ranking; "better only if it gives nothing up") and the student proofreading its own rewrites, each vs a same-run control.

## Proposal: repair-preference training

1. **Pool.** The training-draft rewrites already scored in K rounds 9 and 10 (policies K-r8, K-r9): rewrites with grammar/word ≤ 7.5, side-by-side human ≥ 6, meaning ≥ 0.5. Measured: about 280 + 273 rewrites over about 190 drafts per round. No new generation and no new Sol calls for the pool.
2. **Repair.** For each, a strong model fixes only real grammar/word mistakes and restores facts the rewrite dropped or reversed; everything else character-identical (the same instruction as the 5-item test). Gate: reject a repair that changes more than ~5 % of characters or makes the text shorter.
3. **Train.** DPO (`dpo_train.py`): chosen = repaired, rejected = the student's original, same prompt (draft). Start from K-r10 (BASE_ADAPTER = C2 ep4, INIT_ADAPTER = rl_k10). Because chosen and rejected differ only at the repaired spans, the preference gradient concentrates on exactly those words — the word-level credit we wanted from "mark the mistakes", with no extra machinery.
4. **Evaluate.** The usual eval30 scoring (side by side 8+8, single text × 2) vs K-r10's own rewrites scored in the same run. Success = more usable than K-r10 with human side-by-side not lower.

## Open questions for review

1. **Who repairs ~550 texts?** Options: Sonnet subagents (the 5-item test used Sonnet; quality known, slow), DeepSeek (allowed as a fixed-generator reviser; cheap; quality unknown on this), Gemini API (added prefaces/notes when asked to humanize; may obey a strict format better for repair). Proposed: pilot DeepSeek on the same 5 items and compare to the Sonnet repairs before choosing.
2. **DPO vs plain fine-tuning on the repaired texts.** DPO uses the contrast; plain fine-tuning only imitates. DPO's reference: with INIT_ADAPTER the reference is the C2 model, not K-r10 — is that a problem?
3. **Length.** Repairs don't fix the 0.84 length habit, which alone blocks usable on the test items. Add length to this step (e.g. prefer pairs where the repaired text is ≥ 0.85, or restore dropped sentences), or leave it to a following GRPO round?
4. **Overfitting to the repairer's taste.** The repairer could slip in its own style. The 5 % change gate should limit this; is it enough?
5. **After DPO.** Resume GRPO from the DPO model (with the winning ranking if one wins), or stop?
6. **Meaning.** Restore dropped facts in the same repair, or keep repairs to grammar/word only so the two effects can be told apart?

## Revised after two subagent reviews (method, skeptic), 2026-12-16

Changes taken:

- **Reference = K-r10, not C2.** With C2 as reference the DPO margin at step 0 already contains K's whole RL shift. Done by loading the combined C2+rl_k10 model as BASE_ADAPTER and training a fresh LoRA (dpo_train.py's reference = base with the adapter off).
- **Keep the imitation term on the repaired text** (ALPHA > 0). Near-identical pairs otherwise tend to push both texts down.
- **Length in the same repair.** The repair also restores sentences the rewrite dropped, and a pair is kept only if the repaired text is ≥ 0.85 × draft and not shorter than the original; changed share ≤ 5 %. Grammar/word fixes and fact/sentence restoration are logged separately.
- **≤ 2 pairs per draft**, so a few drafts don't dominate.
- **Two arms instead of reasoning about Q2:** DPO on (repaired > original), and plain fine-tuning on the repaired texts. Both start from K-r10 and are scored with K-r10 in the same run. Comparing them also shows whether the contrast matters or any extra training from K-r10 does the job.
- **Small first:** pilot ~100 pairs, train, score; repair the full ~550 only if the pilot arm beats K-r10 on usable with human side-by-side not lower (the project's own bar; no extra thresholds).
- **Read, not only count:** after the pilot, show full paragraphs of a few repaired pairs and of the trained model's eval rewrites, to catch new kinds of mistakes or the repairer's style creeping in.

Not taken: a shuffled-pair control arm (the plain fine-tuning arm already separates "contrast" from "more training"); fixed thresholds on grammar/word or length deltas (the usable rule already covers them).

Revised steps:

1. Repairer pilot: DeepSeek on the same 5 items as the Sonnet repairs; compare changed spans and Sol grammar/word. Choose DeepSeek if it matches, otherwise Sonnet subagents.
2. Repair ~100 pool items (≤ 2 per draft) with the length restoration; apply the gates.
3. Train both arms from K-r10 (reference K-r10).
4. Score K-r10, DPO arm, fine-tuning arm on eval30 in one run; read examples.
5. If an arm wins: repair the full pool, retrain that arm, then resume GRPO from it (with the winning ranking variant, if one wins).

## Cost

Repair: ~550 calls (model per Q1). Training: one DPO run (~30–40 min on one 4090). Eval: one eval30 scoring (+ the K-r10 control in the same run).
