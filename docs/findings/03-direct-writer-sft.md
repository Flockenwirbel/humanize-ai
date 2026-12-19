# Findings 3: the direct writer, SFT and fact checks (§18–23, 2026-12-06 to 12-07)

Continues [02-detectors-and-probes.md](02-detectors-and-probes.md). Section numbers are kept from the original single log.

## 18. Direct writer, SFT warm-up (2026-12-06; scripts/sft_data.py, sft_train.py, writer_gen.py; box 4090)

Data: DeepSeek paraphrase of a human text → the human original. Pool 2,656 non-test human texts minus the 40 eval sources; 2,242 paraphrased (≈400 refused/failed twice); kept 1,999 (essay 253, zhihu 1,746) after length 0.75–1.25 and ≤1 target number missing from the input. LoRA r32 all-linear, lr 1e-4, 2 epochs, ~40 min. Val loss 1.84 → 1.055 (flat after epoch 1).

Eval on the 40 oracle drafts, 4 samples each, style reward of §16 (vs draft = mean gain; best = best of 4; sd = spread over samples):

| arm                          | essay vs draft | zhihu vs draft | best of 4 essay / zhihu | sd essay / zhihu | length |
| ---------------------------- | -------------- | -------------- | ----------------------- | ---------------- | ------ |
| Qwen3-4B untuned             | −0.6           | +0.2           | −0.5 / +0.9             | 0.1 / 0.5        | 1.01   |
| SFT epoch 1                  | +1.2           | +5.7           | +2.3 / +7.8             | 0.7 / 1.5        | 0.99   |
| SFT epoch 2                  | +1.3           | +5.7           | +2.3 / +7.2             | 0.8 / 1.2        | 0.99   |
| (best DeepSeek prompt, EXFS) | +1.7           | +2.3           |                         |                  | 1.00   |

- All samples valid (length, stop). Zhihu gain is 2.5× the best DeepSeek prompt; essays are no better (253 pairs).
- Read: the SFT writer edits lightly — same structure and sentences, fewer function words, comma run-ons, 、→， ("运球，传球"). It learned surface differences only, since paraphrase and original share structure. Part of the gain may be the probe liking loose punctuation.
- RFT round 1 (best of 4 from SFT ep2 on 600 train drafts, 514 pairs kept, one more epoch): zhihu +5.2, essay ≈ same; train loss 0.15, val 1.055 → 1.22. It reinforced copying; dropped.

## 19. SFT v2: add draft → human-original pairs (2026-12-06; data/sft/train_v2.jsonl 3,339 = 1,900 paraphrase pairs + 1,498 draft pairs; val_v2 59 draft pairs)

Draft pairs: train-split DeepSeek drafts → the human text they were written from; kept if length 0.75–1.25 and ≤1 original number missing from the draft (essay 175, zhihu 1,323). Same LoRA setup, 2 epochs, ~75 min. Val loss (draft pairs) 3.60 → 2.73 at step 400, flat after.

New gates in the eval (scratchpad evalw.py): finish = stop; 10-gram duplication ≤ human p99 per register (essay 0.015, zhihu 0.09; human p95 0.004 / 0.026).

| arm        | valid essay / zhihu | essay vs draft | zhihu vs draft | best of 4 essay / zhihu | invented numbers essay / zhihu |
| ---------- | ------------------- | -------------- | -------------- | ----------------------- | ------------------------------ |
| SFT v1 ep2 | 99% / 100%          | +1.3           | +5.7           | +2.3 / +7.2             | 0.01 / 0.12                    |
| SFT v2 ep1 | 42% / 30%           | +2.6           | +17.4          | +3.4 / +23.7            | 0.00 / 0.33                    |
| SFT v2 ep2 | 25% / 31%           | +5.3           | +25.3          | +8.0 / +27.7            | 0.00 / 0.16                    |

- v2 learned to rewrite rather than edit; valid zhihu outputs of ep2 sit near the human level (+9.9 absolute vs human 14.4).
- Failure: ~⅓ of outputs loop until the token limit ("哑了的歌手，就像哑了的炮管…" ×N); many shorter ones repeat a sentence frame 3–4 times ("那是一种…", "因为有了爱…"). The probe does not penalise repetition: without the duplication gate ep2 shows essay +12.2 / zhihu +25.5.
- Read (median valid essay, ep2): structure compressed and reordered, list-like sentences, invented personal facts ("那是他家乡", "我曾在霞浦工作过"), repeated frames at the end. Fact invention beyond numbers is not measured.
- Repetition penalty sweep on v2 ep2 (vLLM repetition_penalty, 4 samples × 40): 1.05 → valid 40/55%, essay +20.1, zhihu +29.4; 1.10 → 46/51%, +28.2 / +34.5; 1.20 → 24/26%, +34.6 / +39.4; invented numbers rise to 0.7–1.6. Scores exceed the human originals (essay 11.6, zhihu 14.4): the reward is being gamed. Read (median R1.10 essay, 槐花): the draft's concrete details are gone (旧自行车, 竹竿绑镰刀, 掌心的花汁), replaced by invented generic material (紫云英、黄花苜蓿, 西府海棠, "秋收必不会差") in 成语-heavy prose (清香四溢, 沁人心脾) that a reader would call AI-like. Dropped: without a content-retention measure, higher style score here means more information loss.

## 20. Fact retention check (2026-12-07; scripts/fact_check.py, DeepSeek as fact checker per user 2026-12-06; data/facts/)

Per draft DeepSeek lists 5–10 main points and ≤15 most specific details (two levels, user 2026-12-06); per rewrite it marks each kept / changed / missing and lists invented facts or events (added comments and feelings don't count). 40 drafts × 2 samples × 6 arms, 478 checks. DeepSeek returns intermittent HTTP 400/502; retries with back-off fix it.

| arm                        | main kept essay / zhihu | details kept | invented per text | all main points kept |
| -------------------------- | ----------------------- | ------------ | ----------------- | -------------------- |
| SFT v1 ep2                 | 100 / 100%              | 99 / 100%    | 0.00 / 0.05       | 97 / 95%             |
| SFT v2 ep1                 | 49 / 40%                | 44 / 34%     | 3.6 / 3.5         | 26 / 5%              |
| SFT v2 ep2                 | 42 / 32%                | 31 / 26%     | 4.6 / 3.3         | 18 / 2%              |
| v2 ep2 + rep. penalty 1.05 | 36 / 47%                | 22 / 38%     | 6.6 / 2.9         | 0 / 2%               |
| v2 ep2 + rep. penalty 1.10 | 31 / 36%                | 14 / 26%     | 9.6 / 5.1         | 0 / 0%               |
| v2 ep2 + rep. penalty 1.20 | 8 / 16%                 | 1 / 12%      | 12.0 / 8.9        | 0 / 0%               |

- v2's style gain is bought with content: it drops about half the main points and invents 3–5 facts per text. Cause: draft → original pairs, whose target has details the input lacks. v2 dropped.
- Style reward and fact retention move in opposite directions across these arms; any further optimisation needs the fact check as a gate.

## 21. SFT v3: sentence-by-sentence DeepSeek rewrites → human original (2026-12-07; scripts/bold_data.py)

1,266 DeepSeek rewrites of human texts (all 266 essays + 1,000 zhihu); fact check (one call per pair) kept 1,261 (99.7% of items kept, 0.03 invented per pair); + 1,900 paraphrase pairs → 3,095 train. Val loss 1.61 → 0.85. vLLM hung at CUDA-graph capture this morning; EAGER=1 (enforce_eager) fixes it.

| arm        | valid   | essay vs draft | zhihu vs draft | main kept essay / zhihu | invented    |
| ---------- | ------- | -------------- | -------------- | ----------------------- | ----------- |
| SFT v1 ep2 | 99–100% | +1.3           | +5.7           | 100 / 100%              | 0.00 / 0.05 |
| SFT v3 ep1 | 100%    | +1.1           | +5.0           | 99 / 99%                | 0.00 / 0.03 |
| SFT v3 ep2 | 100%    | +0.9           | +4.9           | 100 / 99%               | 0.00 / 0.03 |

- v3 = v1: the "bold" rewrites were not bold (char overlap with the original 0.72 vs 0.67 for the paraphrases). DeepSeek stays close to the text it rewrites, so content-fixed pairs teach light edits only.
- User's read (2026-12-07, data/facts/examples_v1_v2_v3.md, 4 drafts): v1 and v3 are both clearly AI; v2 loses many points and details and so has no clear idea to convey. Revised later the same day: v1 and v3 are more natural than v2, with some faults; "我说记得。怎么会不记得。" and "蒸菜要趁热吃，凉了发黏。" are good lines; the parallelisms and the closing triple read natural.
- Filtering draft → original pairs by content (scripts/pair_filter.py, 100 random pairs, DeepSeek): the original contains 64–68% of the draft's main points and adds 6–9 facts per pair; at the loosest setting (≤2 main points lost, ≤3 facts added) 5/100 pass, essays 0/13. Draft pairs cannot be filtered into content-matched pairs; dropped.
- List writer probe (scripts/list_writer.py; 329 pairs fact list of a human text → the text, 2 epochs; eval epoch 1 on the 40 drafts' fact lists, 4 samples): length 0.63 / 0.71 of the draft (median essay / zhihu); main points kept 88 / 90%, details 62 / 71%, invented 2.6 / 1.3, all main points kept in 30 / 38%; style vs draft (repetition gate, no length gate) +4.2 / +9.3. Loses less than v2 (32–42% main kept), more than v1 (100%). Small data (329 pairs); epoch 2 not evaluated.
- Ledger so far: content-fixed pairs → facts kept, style +1/+5; draft → original pairs → style +5/+25, facts lost. The gap between the two is the problem to solve.

## 22. Inside Qwen: what writes the probe's human/DeepSeek difference (2026-12-07; scripts/attrib.py, heads.py, perturb.py, ppl_probe.py; data/probe/attrib.json, heads.json, perturb.json, ppl.json)

Content-matched pairs: DeepSeek paraphrase vs its own human original (data/sft/train.jsonl), 200 pairs (40 for heads/perturbation).

- Every probe layer separates the pairs (layers 6–36: 99.5–100%). The information exists by layer 6.
- Exact decomposition of the layer-24 score (sum check error ≤ 0.007): embedding ≈ 0; layers 0–16 add little; layers 17–23 write most of the gap, attention more than MLP (L22 attn 1.74, L23 MLP 1.82, L19 attn 0.99 of a gap of 8.24). Single heads: L22H31 +0.90 (11% of the gap, same sign in 97% of pairs); L19H4/5/6, L22H13/14, L17H18 +0.2–0.5 each; L19H7 and L22H12 push against (−0.63, −0.47) consistently. Positive and negative parts sum to +53 / −45: the net gap is a small difference of large opposing contributions.
- The top heads are long-range: 45% of attention to the first token (sink), mean distance 200–300 tokens, ~3% inside the clause. L22H31 writes about +0.9 at every human token, punctuation and words alike, and about 0 at every DeepSeek token: a document-level state broadcast to all positions, not a reaction to particular words. Largest human-side positions sit in noisy text (typos, "的的", "是很好的是很好的", garbled characters).
- Causal test (40 pairs, 5 edits per ~1000 chars): doubling, swapping or replacing random characters moves a DeepSeek text +1.3–1.4 (12–13% of the gap) toward human; shuffling sentences +4.9 (45%). Human texts move by the same amounts. The axis is partly regular → irregular, and it explains why degraded text (v2, scrambled) scores human. Head changes under errors are small (≈0.1 each); the effect is spread.
- Qwen's own surprise is not the explanation: human text has higher NLL in 92.5% of pairs (3.67 vs 3.43), but NLL explains 5% of the probe score across texts and 9% of the pair differences; the probe separates 100%.
- Visible style edits (scripts/style_edits.py, data/probe/style_edits.json; 150 DeepSeek drafts, gap to their human originals essay 32.2, zhihu 39.4): deleting every clause with one of the 7 该改 habits (0.7 / 1.4 per 1000 chars) closes 0.9 / 1.5% of the gap, +0.30–0.35 per deleted clause vs +0.19 for deleting a random clause (habit-specific part ≈ +0.1–0.16 per habit); joining short sentences 0.1–0.2%; —— → ，1.2%; ： → ，1.0–2.2%; 5 random typos 4.5–4.8%. All visible habits together move a draft a few percent of the gap.
- Decomposition so far: content accounts for most of the draft → human gap (same-content pairs: gap 8–11 vs 32–39 for drafts; §14 said 70–80%); in same-content pairs, irregularity is a measurable part; the habits the user sees are a small part. Still unexplained: the rest of the same-content gap in clean text.

## 23. What we learnt, 2026-12-04 – 12-07: Goodhart's law in this project

Goodhart's law: when a measure becomes a target, it stops being a good measure. Here it happened mechanically, and we can say which features carried it.

- **The measure.** A linear probe on Qwen3-4B states separates human from DeepSeek text almost perfectly (99.5–100% on same-content pairs, every layer 6–36). As a _measure_ of provenance it is excellent.
- **The target.** Used as the writer's reward (RFT / SFT v2), it was satisfied by the cheapest features it reads, not by what a reader calls style:
  - content loss: v2 (SFT on draft → original pairs, scored by the probe, not trained on it) kept 32–42% of main points and scored +5.3 / +25.3 over the draft, below the human originals; decoded with repetition penalty 1.20 it scored above them while keeping 8–16% (§19–20);
  - irregularity: 5 typos per ~1,000 chars move a text 12–13% of the human/DeepSeek gap, a sentence shuffle 30–45% (§22);
  - corpus imitation: writers trained on human targets copy the old corpus's surface; every detector, with or without Qwen (n-gram too), reads that as human, by 0.6–5.7 pair margins (detector-plan step 0).
    The habits the user actually sees are a few percent of the signal (§22).
- **Why.** The labels were "belongs to the human corpus", not "reads human". Corpus membership includes content, era, noise and surface statistics, so a perfect detector of it is a bad reward for style. Optimising a single direction without an upper bound pays for overshooting ("more human than human").
- **What the probes did teach.** Detection is easy and early (layer 6), so accuracy explains nothing; the signal is a document-level state spread over all tokens (long-range heads L17–23, L22H31 11% of the gap), not a list of AI words; interventions (same-content pairs, injected noise, edits by type) explained more than attribution; no single SAE feature isolates AI style (47 → 7 → 0 through checks 1–3).
- **Lessons kept.**
  1. Check any reward against the reader _before_ optimising it; a high detector score is not evidence of style.
  2. Pair a style reward with hard guards on what it can trade away: the fact check (main points), length, repetition.
  3. Prefer bounded targets (inside a human range) over maximising a direction.
  4. Whole-text human reading and line marking were unstable as references; stable references are fact retention and counts of explicit, defined properties.
- **Still open (running).** Whether a bounded "vector space" target survives Goodhart: typicality in a style subspace (checks 1–5, check 3 decides) and steering along the same-content direction with no optimisation (scripts/typicality.py, steer_gen.py).
