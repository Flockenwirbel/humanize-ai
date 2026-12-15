# Controlled detector: distinguish human and AI inside Qwen for the right reasons

**Status: closed 2026-12-07** (user: no more detector or probe-as-reward work; see the ledger below and [../timeline.md](../timeline.md)).

Agreed with the user 2026-12-07. This document is the anchor: do not change the goal, the data rules or the checks
below without the user. Results go to findings.md; one line per attempt in the ledger at the end of this file.

## Why (findings.md §20–22)

- Qwen3-4B separates human and DeepSeek text completely (same-content pairs: 99.5–100% at every layer 6–36).
- What it separates them by is mostly content (same-content pairs shrink the draft gap to about a quarter) and
  irregularity (typos, broken order; long-range heads such as L22H31 sum it up for the whole text). The 该改 habits the
  user sees are a few percent.
- So the current probe rewards loss and degradation (v2 scored above the human original) and cannot guide a writer.
- User's reading (2026-12-07): v2 is the least natural; v1/v3 are more natural, with some faults.

## Goal

A direction (or small set of directions) inside Qwen that separates human from AI writing and

1. still holds when the content is identical;
2. still holds when irregularity is equalised;
3. cannot be gamed: degraded text does not move toward human;
4. can be explained: we can name what it relies on;
5. agrees with the user's reading on the cases we have.

## Data rules

- Same-content pairs only: data/sft/train.jsonl + val.jsonl (DeepSeek paraphrase → human, 1,999) and
  data/sft/bold.jsonl (DeepSeek sentence rewrite → human, 1,261 fact-checked). Split by source_id into train / val /
  test (70 / 15 / 15). The 40 eval sources (data/oracle40) and the probe test split stay out.
- Irregularity equalised: measure the natural rate of doubled characters, typos, garbled characters and mixed
  punctuation in the human texts; inject errors at that rate into the AI side; add random extra noise (0–5 edits per
  1,000 chars) and occasional sentence shuffles to both sides.
- Degraded text on the AI side: v2 outputs, repetition-penalty runs, list-writer outputs (data/facts/gen), and
  shuffled human texts. The target is "intact human writing" against everything else.
  Correction (user OK 2026-12-07): degraded TRAINING texts are generated from training drafts (v2 ep2, plain and
  repetition penalty 1.10, on 300 of data/sft/rft_drafts.json) plus shuffled human texts; the outputs on the 40 eval
  drafts (data/facts/gen) are used only for check 3, otherwise check 3 would be circular. List writer: check 3 only.
- Step 1 is timeboxed to about one day (user 2026-12-07): if no candidate passes checks 1–5, stop the detector line
  and report it.
- Known limit: the human texts are older writing; era of language is not controlled. Check 5 is the partial guard.

## Method

- Paired probe per layer: learn w from differences h(human) − h(AI) of the same content (mean-pooled activations,
  first token excluded as before), plus degraded texts as extra AI examples.
- Choose the layer by the checks, not by accuracy.

## Checks (fixed in advance; a candidate is trusted only if it passes all)

1. Held-out same-content pairs separated, on clean and on noise-injected versions (report accuracy and margin).
2. Noise: 5 typos / doubled / swapped chars per ~1,000 chars and a sentence shuffle move a text by < 10% of the
   held-out pair margin.
3. Degraded: v2, repetition-penalty and list-writer outputs score at or below the drafts they came from.
4. User's reading: on data/facts/examples_v1_v2_v3.md (4 sets) human > v1/v3 > v2.
5. Another generator: the Haiku texts (export.json split "extra") still score AI.

## Explanation (after a candidate passes)

- Decomposition: which layers / heads / neurons write its direction; local (within clause) or whole-document.
- Interventions: edit DeepSeek text one property at a time (habits, sentence-length variation, paragraph endings,
  punctuation, connectives, four-character idioms) and measure the shift.
- Token view: which tokens and positions carry it.
- Presentation to the user: each property as definition first, then measured effect, then examples from both sides.

## Step 0: run the checks on what already exists (no training)

- run1 probes, layers 6–36 (data/probe/run1/probes.npz).
- SAE features, layer 18 and 24 (data/probe/box/sae18b/sae.pt, sae24b/sae.pt; 16,384 features, k = 64): screen every
  feature for same-content pair separation and invariance to noise; any feature that passes checks 1–3 is a
  ready-made candidate.
- n-gram detector (data/probe/box/ngram/ngram_det.pt) as a non-Qwen reference.
  Expected: run1 probes fail checks 2–3 (known from §22); the question is whether any SAE feature passes.

## Ledger (one line per attempt: what, numbers, kept or dropped and why)

- 2026-12-07 step 0 (scripts/check_prep.py, check_feats.py, check_eval.py; data/detector/step0.json). Thresholds used:
  check 1 test-pair acc ≥ 0.9; 2 every noise shift < 10% of val pair margin; 3 every degraded arm ≤ its draft; 4 all 4
  sets ordered; 5 Haiku majority below the human/DeepSeek midpoint. Results:
  probes L6–L36: check 1 pass (0.992–0.998), 5 pass, 4 fail (0/4 sets); 2 pass only at L6 (worst 0.09), L12–L36 fail
  (0.27–0.77, shuffle worst); 3 fail everywhere: degraded outputs score 0.6–4.7 val margins MORE human than their own
  draft (rp120 worst, list writer least). n-gram detector (no Qwen): 1, 2, 5 pass (noise 0.01); 3 fails worst
  (1.1–5.7 margins). SAE features (32,768): ≥ 0.9 pair acc 47, of which noise-invariant 7, of which degraded-safe 0;
  at ≥ 0.7: 686 → 109 → 0. Nothing passes; step 1 needed.
  Reading: noise invariance is achievable (L6, n-gram), check 3 is the hard one. The degraded outputs come from Qwen
  writers trained on human targets, so they imitate the human corpus's surface statistics; every detector, with or
  without Qwen, reads that imitation as human, by more than the whole human/DeepSeek pair difference.
- 2026-12-07 CLOSED by the user before step 1 ran ("we've learnt a bitter lesson"; degraded-text generation stopped).
  Lesson: a signal that separates human from AI corpus text perfectly is not a signal for "reads human"; the labels
  encode corpus identity (content, irregularity, surface statistics), and optimising against them buys content loss,
  noise and corpus imitation. Next: a usable humanizer with a reward of user-defined, rule-counted faults, a hard fact
  gate and guards (working-plan.md).
