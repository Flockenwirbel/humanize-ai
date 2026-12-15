# Findings 2: detectors, probes and prompting DeepSeek (§12–17, 2026-12-04 to 12-06)

Continues [01-feedback-model-and-judges.md](01-feedback-model-and-judges.md). Section numbers are kept from the original single log.

## 12. Activation probe, human vs DeepSeek (2026-12-04; user labels discarded, no label-based tests)

scripts/probe_export.py + probe.py; matched pairs, layout stripped (markdown, line breaks, short title lines), source split; train essay 230 / zhihu 2394 pairs, test 57 / 598; Haiku essays 195 unseen.

- Surface baseline (length, sentence length, punctuation rates): test AUC essay 0.942, zhihu 0.983, Haiku 0.833.
- Logistic probe on mean-pooled Qwen3-4B states, layers 6–36: test AUC 0.9997–1.000 both registers, matched-pair acc 1.000, Haiku 0.985–1.000; essay-only probe → zhihu ≥ 0.996 and back. Difference of means: 0.90–0.995. Saturated: no layer is preferred.
- Clause scores at layer 6 (run1/clauses.jsonl): DeepSeek-ward = terse demonstrative clauses ("这话传得很广", "数字摆在那儿", "先把话说直：", "X 在那儿"); human-ward = emotive / sloppy / internet speech ("然鹅。。。。", "好监介哦", "哈哈哈", "如此的", "的的"). Mean text score human +16.3, DeepSeek −14.8, Haiku −5.8.
- Layer 24 clause tails (5%), k-means k=12 per side on clause states minus text mean (run1/patterns_L24.json). Tail rate per 100 clauses — DeepSeek-ward: DeepSeek 5.0, Haiku 1.0, human 0.0; human-ward: human 5.0, DeepSeek 0.01. DeepSeek groups: terse verdicts ("它只是慢"), "这话听着X", "X这件事/这东西，", "这几组数字放在一起，", "不是X，", "这段话我读了几遍", "别把X当Y", "钱不多，", staged action beats ("风一吹，"). Human groups: platitudes ("意义非凡的感人故事"), nominal formal phrasing, slang/exclamations, stock connectives ("值得注意的是", "更重要的是"), "随着/在…的时代", four-character scenery idioms, hedges ("很多人可能难以相信"), long run-on clauses. The prompt (draft v5, id 14) asks for nothing about tone, so the terse voice is DeepSeek-flash's own. Human side: stock phrases and connectives used clumsily (stacked 的, odd collocations, redundant hedges: "获得更好的睡眠质量的作用", "但是事实上也是如此的"), 2010s web speech, and slips — era and register confounds. These are not the same as AI clichés: DeepSeek produces them at 0.01 per 100 clauses.
- What the line is (scripts/probe_explain.py, run1/explain.json):
  - T1 tokens: per-token score about ±15 for every token type (punctuation, function words, connectives, content) at layers 12 and 24; each type's share of the gap ≈ its share of tokens (content 0.65, punct 0.16, function 0.16). The label is carried by every position, not by particular words.
  - T3 scrambling (essay 57+57, zhihu 150+150): AUC stays 0.9996–1.000 after shuffling sentences, clauses, and tokens within clauses. The gap shrinks (layer 24 essay: 23.6 → 13.7 for in-clause token shuffle) and every text moves human-ward (DeepSeek −12.2 → +12.4): scrambled text scores as more human.
  - T2 logit lens, layers 30/36: human-ward next tokens 但是他, 而对于, 就能够, 了大量的, 非常的, 不断的, 或者是, 良好的, 较为, 对其进行, ！！; DeepSeek-ward mostly code/English fragments plus ——, 当成, 清楚, 一半, 没了, 不仅, 仿佛.
  - T6 directions (cosine, standardized, layer 24): essay-only vs zhihu-only 0.65; pooled vs zhihu-only 0.97 (zhihu is 90% of training); essay-only vs human-vs-Haiku 0.84; essay mean difference human−DeepSeek vs human−Haiku 0.91.

## 13. SAE features at layer 18 (scripts/sae.py, 2026-12-04; box probe/sae18, local data/probe/sae18/features.json)

TopK SAE, 16,384 features, k 64, 8,000 steps × 4,096 tokens on 3.0 M train-text tokens (all essays + Zhihu sample). On test + Haiku texts: FVU 0.031; probe score on reconstructed states r = 0.993 with the original, AUC 1.0; 157 features never fire.

- The probe gap is spread over many features: top 10 by contribution 11%, top 50 22%, top 200 38%, top 1000 62%.
- DeepSeek-skewed (Haiku usually in between): "这句话我记了很久" (f8785), "我站在…，忽然觉得/想起" (f2282), "风从…吹过来" (f9585), "裤脚就湿了" (f1787), "像谁随手撒了一把" (f9319), "上面写着" (f13082), "不是X，是Y" (f11381, f10968), "X不是A，而是B" (f4778), "别X，" advice (f249), sentence-initial 当然/偏偏/可惜/多半 (f7747), performed casualness 嘛/这东西/你懂的 (f10484), aphoristic metaphor 退半步/缝隙 (f13027).
- Human-skewed: mostly Zhihu-corpus genre: photo-post captions (f13589, largest gap feature), emoji (f2515), (狗头)/(雾) (f15001), ！！！！ (f8526), ad copy 量身定制/安全无忧 (f8367), technical/product notes (f13506, f6075), formal-ish connectives 来看/势必/也就 (f15222); essays: People's Daily lyrical stock (无穷无尽的乐趣, f77; Haiku also high).
- Artifact: f298 fires on human Zhihu text with no punctuation between joined lines — probe_export.norm() joins lines with "", so list-like answers become run-ons. Normalization created a human-side cue.

## 14. Paraphrase control (2026-12-05; data/edit/paraphrase.jsonl, scored with layer-24 probe, n-gram detector, layer-18 habit set)

DeepSeek paraphrased 155 human test originals, content kept. Mean difference from the human original (paraphrase / own task draft):

| register      | probe24      | n-gram       | habit         | mass          | regex per 1k | short-clause share | connectives per 100 clauses |
| ------------- | ------------ | ------------ | ------------- | ------------- | ------------ | ------------------ | --------------------------- |
| essay (n 55)  | −4.7 / −24.1 | −3.3 / −18.8 | 0.001 / 0.007 | 0.005 / 0.059 | +0.6 / +2.1  | −0.04 / +0.09      | −0.4 / −1.9                 |
| zhihu (n 100) | −9.0 / −28.8 | −5.4 / −21.5 | 0.001 / 0.005 | 0.005 / 0.033 | +1.1 / +3.4  | −0.02 / +0.09      | −3.6 / −6.3                 |

- With content fixed, DeepSeek's wording moves 20% (essay) and 31% (zhihu) of the draft's distance along the probe; n-gram 17% / 25%; habit mass 8% / 15%. Most of the human-vs-draft gap comes from what the draft says and how a task-written text is built, not from wording.
- The wording signal is still consistent: the paraphrase scores more DeepSeek than its own original in 96% (essay) and 99% (zhihu) of pairs on the probe, 95% / 100% on n-grams. Across texts it separates less: AUC human vs paraphrase 0.81 / 0.93 (probe), 0.74 / 0.90 (n-gram), against 1.0 for drafts.
- Paraphrases do not add short clauses (−2 to −4 points); drafts do (+9). Connectives drop in both, more in drafts.
- Claude's read of 3 paraphrases: facts kept in all; one swapped 先说结论 for 先把结论放在前面, a named habit (f10643).

## 15. Edit test (2026-12-05; scripts/edit_test.py, 156 drafts × 5 arms, 780 rewrites; data/edit/analysis.txt)

Each arm rewrites ~3 sentences per draft (flagged by the habit set, or random length-matched for rnd). Mean change from the draft, with 95% CI; the full draft-to-human gap is −24 (essay) / −29 (zhihu) on probe24 and −19 / −21 on n-gram.

|                         | probe24 essay       | probe24 zhihu      | n-gram essay        | n-gram zhihu       | regex/1k essay | regex/1k zhihu       |
| ----------------------- | ------------------- | ------------------ | ------------------- | ------------------ | -------------- | -------------------- |
| a1 generic              | +0.32               | +0.39              | +0.46               | +0.53              | −0.21          | −0.24                |
| a2 named habits         | +0.41               | +0.83              | +0.55               | +0.89              | −0.20          | −0.36                |
| rnd random sentences    | +0.21               | +0.14              | +0.30               | +0.34              | −0.02          | −0.08                |
| c named + human example | +0.45               | +0.83              | +0.59               | +0.86              | −0.18          | −0.37                |
| a2 − a1                 | +0.09 [−0.05, 0.23] | +0.43 [0.24, 0.63] | +0.09 [−0.03, 0.20] | +0.36 [0.27, 0.46] |                | −0.12 [−0.23, −0.01] |

- Every arm moves the draft 1–3% of the way to the human side on the probe and n-gram detector. Named habits beat generic rewriting on Zhihu, not clearly on essays. A human example adds nothing over naming. The a2 repeat differs from a2 by less than 0.05.
- Rewriting any sentence moves the scores a little (rnd), so part of each arm's effect is generic paraphrase.
- No damage: facts kept 98–100%, length within 1%, short-clause share −0.5 points, connectives unchanged, perplexity up 0.01–0.03.
- Pipeline bug: the sentence splitter cuts inside quotes; in 14 of 780 rewrites the splice duplicated text (none in edit-1).
- Claude's calls on the 16 distinct a2 pairs in 第 3 组: draft 9, revision 5, equal 2. Pair 272 is a clear-cut failure: the revision repeats the previous sentence and breaks a later reference. Recorded before the user's labels (data/edit/review_ledger.md).

## 16. Style reward check (2026-12-06; scripts/reward.py, box RTX 4090; data/reward/)

Reward = layer-24 probe text score with human-ward clauses of the user's 4 无所谓 groups left out, capped at the human test median (essay 11.0, zhihu 14.6), plus a count of repeated 该改 habits (7 regexes). Clusters re-anchored on the saved group examples (random-init k-means did not reproduce on the 4090; anchored overlap 0.87–1.0).

| set (n essay/zhihu)                          | style essay    | style zhihu    |
| -------------------------------------------- | -------------- | -------------- |
| human originals, test (56/598)               | 11.2           | 14.3           |
| DeepSeek paraphrase of the original (55/100) | 6.1            | 4.1            |
| DeepSeek drafts, test (56/598)               | −12.7          | −15.2          |
| edit arms a1/a2/rnd/c                        | −12.2 to −12.5 | −14.7 to −15.4 |
| oracle H / F / FB / B (3/3 each)             | −12.2 to −12.9 | −12.6 to −15.3 |
| oracle RB bold rewrite (3/3)                 | −14.6          | −15.8          |
| oracle FS fact sheet (2/3)                   | −11.0          | −10.5          |

- Order holds: human > paraphrase > every rewrite of a draft. No rewrite of a draft reaches 0, let alone the cap.
- DeepSeek output keeps the style of its input: paraphrasing a human text stays human-ward (+4 to +6); rewriting a draft stays at the draft level. FS moves +2 to +5 of a ~26-point gap; RB moves nothing (n = 6).
- Noise exclusion drops 16–20% of human clauses and ~3% of DeepSeek clauses; it lowers the human mean by only ~0.4.
- Habit repeats (after tightening the 钱不多 regex, which hit 不知不觉/默默不语): 1% of human texts, 26% of drafts, 0 of the oracle rewrites.

## 17. Can prompting move DeepSeek off its style? (2026-12-06; data/oracle40, 40 drafts 20 essay / 20 zhihu, data/reward/scored40*.json)

Style reward of §16; rewrites outside ±25% of draft length are invalid (RB 9/320, FS 6/40, EX 6/40, RH 1/40, EXFS 0/40). Short broken outputs (5–7 chars) scored +5 to +8: without the length gate the reward is gamed by truncation.

| arm                                | essay | zhihu | vs draft essay / zhihu |
| ---------------------------------- | ----- | ----- | ---------------------- |
| human original                     | 11.6  | 14.4  | +23.4 / +30.3          |
| draft                              | −11.8 | −15.9 | 0                      |
| RB bold rewrite                    | −13.6 | −17.3 | −1.8 / −1.3            |
| RB best of 8 by reward             | −12.0 | −15.3 | −0.2 / +0.7            |
| RH bold + rhythm rule              | −10.5 | −13.9 | +1.3 / +1.9            |
| FS fact sheet, no draft            | −10.6 | −13.9 | +1.2 / +1.8            |
| EX 2 human examples + draft        | −11.0 | −16.9 | +0.6 / −1.1            |
| EXFS 2 human examples + fact sheet | −10.1 | −13.7 | +1.7 / +2.3            |

- No prompt moves a rewrite more than ~2 points of a 23–30-point gap; none reaches 0. Human examples add little.
- Spread between 8 samples of the same prompt: sd 1.3 per draft. This is the signal a GRPO group would see.
- Contrast: a DeepSeek paraphrase of a human text scores +4 to +6 (§16). DeepSeek's output follows the text it rewrites, not the instructions or examples around it.
