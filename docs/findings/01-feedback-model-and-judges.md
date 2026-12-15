# Findings 1: the feedback model, the user's taste and proxy judges (§1–11, 2026-11-27 to 12-03)

Measured results first, interpretation after, each stated once. This part covers the feedback-model design of the proposal, replaced on 2026-12-06 by the direct writer (see [../timeline.md](../timeline.md)). Continued in [02-detectors-and-probes.md](02-detectors-and-probes.md).
"User" = the single human reviewer; T/F = the user's binary accept/reject of a text, read blind (text only, no task, draft or suggestion).

## 1. Setup in practice

- Fixed generator / writer: DeepSeek-flash (drafts from a task built on a People's Daily, THUCNews or Zhihu source; revisions from a suggestion). DeepSeek is never used as judge or checker.
- Feedback policy: Qwen3-4B, prompted (vLLM, non-thinking template), suggestions in three levels 【段落】【句子】【词语】.
- Reward: the user's T/F (proposal). Deviation (2026-11-27, not yet in proposal.tex): a proxy judge stands in for the user during training; the user judges the test set. Since 2026-11-30 the proxy is Claude Opus reading an inferred description of the user's taste (`data/proxy/inferred_taste_v3.md`).
- Style only: the task's mode/content is not judged.

## 2. The user's verdicts on DeepSeek output

| Date                    | Items                                                        | T               |
| ----------------------- | ------------------------------------------------------------ | --------------- |
| 11-21 – 11-23 (archive) | revisions, Terra as reviser, mostly one essay (20429)        | 4/32            |
| 11-21 – 11-23 (archive) | revisions, DeepSeek revising Claude feedback                 | 11/32           |
| 11-27                   | unrevised drafts: essay / news / zhihu                       | 5/7 / 5/6 / 0/7 |
| 11-27                   | prompted-Qwen revisions: essay / news / zhihu                | 2/7 / 5/6 / 0/7 |
| 11-28                   | unrevised essay drafts (held-out 2–3)                        | 6/20            |
| 11-30 batch 4           | unrevised essay drafts                                       | 0/9             |
| 11-30 batch 5           | unrevised essay drafts / human source essays (controls)      | 4/9 / 5/5       |
| 11-30 teacher check     | unrevised drafts / Opus-teacher revisions of the same drafts | 4/5 / 1/5       |

- Unrevised DeepSeek essay drafts overall: about 19/50 T (≈40%), ranging 0–80% between batches.
- Before 11-27 the user never judged unrevised DeepSeek drafts; early rejections were of revisions after several checker/revision rounds on one policy-heavy essay. The 245 early marks are mostly about compression and broken links (「说「了」很难吗？」「「也」是干什么吃的」「只是在堆砌句子」).
- Zhihu answers were rejected throughout (0/14); news was accepted (10/12).

Interpretation: DeepSeek's plain first drafts of essays sit near the user's line, and always have. What sank early output was the rewriting stacked on top of them.

## 3. Proxy judges

| Judge                                  | Data                                                             | Result                                                  |
| -------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------- |
| Terra, DeepSeek; pass/fail prompt (v1) | 72 user labels                                                   | proxy-T 2/72, acc 0.62 (all-F base rate 0.60)           |
| Terra, DeepSeek; 1–10 score (v2)       | 72 labels                                                        | AUC 0.60 / 0.64; within essays 0.55–0.60                |
| Rule "news = T, else F"                | 72 labels                                                        | acc 0.71 (beats every LLM judge)                        |
| Terra + inferred taste v1              | train / held-out                                                 | AUC 0.91 train (optimistic), held-out essays 0.78 (n=6) |
| Opus subagents + taste v1              | held-out batch 2 (20)                                            | AUC 0.63, 17/20 called T (too lenient)                  |
| Opus + taste v2                        | held-out batch 3 (20)                                            | everything scored 1–3, AUC 0.53 (too strict)            |
| Opus + taste v3                        | batch 4 (10 drafts)                                              | passed 8/10; user rejected all 9 judged                 |
| Opus + taste v3 (revised)              | batch 5 (14, random)                                             | agreement 11/14, AUC 0.91 (drafts only 0.80)            |
| Opus + taste v3                        | 16 older texts                                                   | agreement 11/16, AUC 0.87; F 5/5, T 6/11 (too strict)   |
| Opus + taste v3 after user corrections | 10 of those                                                      | 8/10                                                    |
| Opus + taste v3                        | teacher check (10, chosen where judge said draft F → revision T) | **2/10**: all 8 errors in one direction                 |

- The judge looks good on random items and fails on the items where its rules decide the verdict.
- Rerun 2026-12-01 on all 88 user-judged essays, blind, with a neutral judging prompt (no extra "a few AI smells are enough for F" line):

  | Version                                                              | Agreement | AUC  | Recall on user T / user F | Checked 10 |
  | -------------------------------------------------------------------- | --------- | ---- | ------------------------- | ---------- |
  | v3 (13 KB, many quoted examples)                                     | 70/88     | 0.84 | 24/32 / 46/56             | 6/10       |
  | v3c (v3 + user-confirmed "template voice, not meaning" + flattening) | 68/88     | 0.83 | 23/32 / 45/56             | 6/10       |
  | v4 (5 KB, principles only)                                           | 50/88     | 0.71 | 23/32 / 27/56             | 7/10       |
  | v4b (v4 tightened)                                                   | 58/88     | 0.74 | 21/32 / 37/56             | 7/10       |
  - The short principle-based versions let templates through as "minor faults" and miss compression. The detailed examples carry most of the judge's accuracy, partly because v3 quotes many of these same texts (in-sample).
  - v3 and v3c are within noise of each other: 6 items flipped one way, 4 the other.
  - The same v3 scored 2/10 on the checked items with the old judging prompt and 6/10 with the neutral prompt. The judging prompt alone moves the result about as much as the document does.

- On the teacher check, its F reasons for the four drafts the user accepted were "explaining meaning" (补意义) and "denials of unstated claims". It praised the flattened revisions as 「具体叙事，口语自然」「收束克制」.

## 4. Prompted Qwen3-4B as the starting policy

- Baseline (11-27, 20 sources): revisions T 7/20 (news 5/6, essay 2/7, zhihu 0/7). In this baseline every T revision came from a T draft.
- SFT data build (11-30): 150 fresh essays → 149 drafts → 567 suggestions (temp 0.7; ~5% runaway repetition loops dropped at 2048 tokens) → 567 DeepSeek revisions → judged by the Opus judge.
  - 279 judged T, 160 of them at the threshold.
  - The judge's score distribution is in `data/proxy/sft_judge_v3.jsonl`; the export is in `data/sft/filtered_v1.jsonl`.
- Quality of the suggestions on inspection:
  - Always the same 3+3+3 template with generic complaints (「句子结构略显生硬」「缺乏过渡」).
  - Wrong or self-contradicting advice: it calls 「心里一动」 a coined personification and suggests replacing a sentence with itself.
  - Where the advice changes anything, it flattens vivid wording: 血蚯蚓→血珠, 长个子→成长, 拉扯一番→反复交代.
- Revisions are near-copies: median character similarity to the draft 0.965 (judged T) and 0.96 (judged F). The judge's T/F therefore mostly scores the draft.
- On the 20 trial drafts, the judge passed the unrevised drafts 13/20 and Qwen's revisions of the same drafts 30/72. By the judge's own measure, Qwen's suggestions make drafts worse on average.

Conclusion: filtered SFT from the initial checkpoint (the proposal's plan) has almost no signal here. The reward barely varies with the suggestion.

## 5. Teacher trial (Opus writes suggestions)

- 20 drafts; Opus read the taste document and wrote suggestions in the policy's format; DeepSeek revised.
- The revisions changed more: median similarity 0.88.
- Judge: revision > draft on 12, = on 6, < on 2; T 16/20 vs drafts 13/20.
- User check (5 drafts plus their teacher revisions, blind, mixed): drafts 4/5 T, revisions 1/5 T.
- Two failure points:
  - **The teacher over-cut.** It deleted thoughts and feeling, left stubs (「堤下湖水很平静。」「碣石湾、红海湾。」) and replaced vivid words. User on 双西湖: 「太平淡，原来能够体现出作者的喜爱之情，现在看不出来了」.
  - **The reviser didn't follow it.** Told to delete a summary, DeepSeek wrote a new one (「简陋得让我记到现在」). Told to split a long sentence into plain speech, it produced a label sentence (「母亲更严厉。」).
- On 九月 the user called good five of the sentences the teacher had deleted as "meaning summaries": 「供读的代价，就是这样具体而沉重」, the 「对命运的抗争」 line, and the 「掺着草香」 ending.

### Teacher v2 (2026-12-01)

- Same 20 drafts. Opus wrote the suggestions with the short v4 document and a "leave it alone" instruction: exact fixes, 「整句删去，不要换成别的句子」, never cut feeling.
- Results:
  - 5 of the 20 suggestions were 无 at every level, so the draft was kept unchanged without a DeepSeek call.
  - The rest had 1–3 items.
  - DeepSeek applied them exactly: median similarity 0.994, against 0.88 for teacher v1.
- User pairwise check (15 changed pairs, blind): revision worse 7, same 7, better 1. Opus pairwise judge (v4 rule): better 14, same 1. Exact agreement 2/15.
- **Diagnosis right, repair wrong.** On 8 of the 15 drafts, the user's own marks on the draft side fall on exactly the sentences the teacher targeted: 「不是装饰，是注脚」「不是谁告诉我的……」「不是节目单上的一项」「语气平常……」「草原万物因河水滋养而生机勃勃」「不是停留，」…. Even so, the user rated the revisions worse or the same. On the revision side the user marked:
  - the seams that deletions leave: a bare 「。」 marked on 4 revisions;
  - stubs: 「这诗句刻在这片土地上。」;
  - the teacher's own replacement wording: 「是我在雨天的路上自己感到的」「我宁可不爱大城市，也要爱老家」「过着最朴素的日子」.

  A gap or a stiff patch costs more than the template sentence it removes.

- The pairwise judge counts a removed template as a gain and does not see the seam. It is wrong in the same direction as the v3 judge was yesterday.

### The writing task (2026-12-01)

- Tasks are as long as the source: median 1,460 characters, against 1,390 for the source and 1,180 for the draft. They carry nearly every detail and every turn of the author's thinking. A draft is close to a reconstruction of the human essay.
- Every essay task used the argumentative template (`task` prompt v9, 「论证：……说明……」), because the workbench takes the latest version of the prompt: sft 166/166, held-out 35/35, pilot 17/18. The narrative template (v8, 「经历：」) was never used. The template asks for explanation steps in memoirs, i.e. the condition-2 pattern.
- Light task (`TASK_MODE=light`, prompt kind `task_light`): facts only. It leaves out the author's thinking, the structure and the descriptive detail. For 九月 it is 752 characters and 12 points, against 2,036 and 25.
- On 10 sources, heavy-task drafts vs light-task drafts (same writer, same checker A loop):

  |                                                   | Heavy-task drafts | Light-task drafts |
  | ------------------------------------------------- | ----------------- | ----------------- |
  | Character similarity to the human source (median) | 0.48              | 0.19              |
  | Longest copied run (median)                       | 36 characters     | 30.5 characters   |
  | Length (median)                                   | 1,168             | 1,400             |

  The heavy-task drafts are close to reconstructions of the source essay.

- SFT rebuild (2026-12-01, user: go ahead, no length check): every sft source gets a confirmed light task and a fresh DeepSeek draft (same checker A loop); the heavy tasks are superseded. DB backup before the rebuild: scratchpad `workbench-pre-sft-light.db`. Result: 150/150 drafts, none dropped. Task median 539 characters. Draft length / requested: median 0.99 (p10 0.84, p90 1.12). Character similarity to the source: median 0.17 (sample of 40), against 0.48 for heavy-task drafts.
- A heavy task can make the draft worse as well as better. In 父亲的飞吻 (user: light draft clearly better), the heavy draft follows the task's 论证 outline: the explanation is written twice almost word for word, it ends on a lecture (「儿子对父亲意味着什么？……」), and squeezing 25 points into about 1,000 characters garbles the scenes. The light draft stages the scene itself, with dialect speech and an ending in action.
- 归州端阳 (user: light draft better, but not good). The user marked two lines Claude had called template as good, because they carry feeling: 「归州人过端阳，过的是屈原；龙船划的是他，粽子投的是他，那一嗓子一嗓子喊的，也是他。」 (cultural feeling) and the ending 「都还在。只是……再没有见过三分钱两个的价钱；而那些……也早已散在别处的江边了」 (nostalgic feeling). Parallel phrasing and a wistful ending are not faults in themselves.
- Length is not enforced at the draft step. Checker A checks only the facts; the length pushback exists only in the revision loop. Heavy drafts come out short (median about 85% of the requested length), because many points in a fixed length force summary. Light drafts spread both ways (662 for 800 requested, 1,570 for 1,400). Pairs of very different lengths are not a clean comparison.

## 6. What the user's taste is (user-confirmed refinements)

- Condition "the narrator steps out to explain" targets **a summary in template or non-human voice**: exam-essay abstraction, critic vocabulary, empty stamps, chopped labels, 「不是X，是Y」 aphorisms. It does not target the narrator saying what something means. Earnest, slightly preachy summaries that are true to what the text has shown are human.
- Faults accumulate. One marked fault in a good text can still get T, but a rule is never a permanent exemption ("it does not mean I will never judge it as F").
- Inventing a challenge or a common view to open with is good writing if it is on topic. In argumentative essays, negations that answer common views are normal argument.
- The final judge has no originals, so compression is judged from the text alone.
- **Judge by function and voice, not form.** A single-line paragraph, a simile or an explanation of a gesture is fine when it does work in the story and is said in a person's voice. Confirmed on 父亲的飞吻: 「月亮很白，照得院子里那口石磨像落了霜」 (a real image of that night), 「我一直以为，那不过是努一努嘴。」 (the turn of the story), 「意思是，爹，都妥帖了，你回去吧」 (the misreading the essay hinges on). Expressing a feeling is a function too: a summary or ending that carries the cultural or nostalgic feeling of the piece is good (归州端阳). The same test applies to Claude's comments, the teacher and the judge.
- The taste document should stay short. It should state principles with an example or two, not accumulate details.

## 7. General findings

1. **Rule-based critics are biased toward deletion.**
   - Each automated layer pushed text toward "remove": checker loops and length targets, Terra as reviser, Qwen's suggestions, the inferred-taste judge, the Opus teacher.
   - A critic built from F reasons finds things to cut and does not see what cutting loses. Stacked passes compound the loss.
   - The taste document was built by turning each F reason into a rule; T verdicts were rarely turned into tolerances.
2. **Leaving good text alone is a skill the policy needs.** Most DeepSeek drafts sit near the line, so the best suggestion is often small or empty (无).
3. **The reward must see damage.** An absolute T/F on the revision misses a good draft made worse. Comparing the revision with its own draft catches it.
4. **Binary T/F is noisy at the boundary.** Batch T rates for the same generator ranged from 0% to 80%. Context changes the verdict: reading order, seeing a worse version next to a text, recent discussion of F reasons. The user's own words ("better to some extent but also flawed") are comparative. Pairwise judgement is the candidate fix; it would be a deviation from the proposal.
5. **Validate a judge where its rules decide the verdict.** Random items flattered it (11/14), targeted items exposed it (2/10).
6. **Keep the reviewer's verdicts uncontaminated.** Show the judge's or Claude's opinion only after the user has marked an item.

## 8. Open decisions (as of 2026-12-01; all settled or dropped since)

Superseded: the user's labels were discarded on 2026-12-04, the feedback model was replaced by the direct writer on 2026-12-06, and the reward became Sol-based on 2026-12-14. Kept as the record of what was open then.

- Rewrite taste-document condition 2 around "template voice vs human voice"; add lost feeling/flattening as a fault. Keep the document the same length or shorter.
- Teacher instruction: few edits, never cut feeling or thought, no stubs, 无 when the draft is fine. Re-test on the 10 checked items and on batch 5 before scaling.
- Reward format: **decided 2026-12-01: pairwise, revision vs its own draft (better / same / worse → +1 / 0 / −1).** Absolute T/F is kept only for occasional end-quality checks on the test set. Workbench tab 六 比较 shows both versions blind, with random sides fixed at queue time and marks on either side; queue with `scripts/queue_pairs.py`.
- Measure the user's current bar on about 10 unpaired fresh DeepSeek drafts.
- Task mode: **the user rejects heavy tasks (2026-12-01)**; the heavy-vs-light comparison was stopped after 3 pairs. Still open: the task mode for the SFT rebuild, and whether to add a length check to the draft step first.
- Update proposal.tex for the deviations: proxy judge, teacher-distilled SFT, and pairwise reward if adopted.

## 9. Opus as pairwise judge (2026-12-02)

Blind Opus judge given the task and both texts as the user saw them (no taste document; "which reads more like a complete essay a person wrote"), on 17 user-judged pairs (15 teacher-v2 pairs, plus 楼窗望月 and 篱后听鸟 from teacher v4b, which the user called worse in conversation): exact agreement 1/17. Of the 10 pairs the user called decisively: 1 agree, 7 opposite, 2 tie. The judge never answered "about the same". It preferred the revision in 7 of the 8 pairs the user called worse, and praised the chatty v4b lines and the truncated 篱后听鸟 ending as "更有人味". Opus's side-by-side preference is the same taste that produced the teacher's revisions, so it cannot screen revision candidates for the user. Opus's first read still flags raw drafts as AI (15/15) as the user does; the disagreement is about what counts as better.

Same 17 pairs with the human source essay added as a reference (compare voice, not content): 0 agree, 8 opposite, 2 tie on the 10 decisive pairs. The judge kept its own picture of human prose (plain, understated, no 点题, endings that trail off) even where it noted that the reference is more ornate than both texts. It rewards deleting 警句, 点题 and landing endings; the user preferred the drafts that kept them. The human sources are lyrical and do state their point, so "警句/点题 = AI" is an Opus prior that does not hold for these essays; the teacher's cuts come from the same prior.

Further judge forms on the same pairs (pair 28 since judged "same" by the user in the workbench): single-text blind reads, each side scored 0–10 by a different agent, 1 agree / 5 opposite / 3 tie; damage-first judge (each edit labelled 损伤/修好/中性, any 损伤 → worse) 4 / 3 / 2. Single reads on all 116 user T/F texts: AUC 0.69 (the v3 taste-doc judge scored 0.84 on 88 of them on 2026-12-01); the 5 human originals scored 8–9 and no AI text scored above 7. 13 of the 17 test pairs differ by one to three sentences, too little to rank judges. One pattern holds across them: every teacher-v2 deletion of a line stating the point or the author's thought was judged worse or the same, never better.

## 10. Structural teachers and self-preference (2026-12-02 evening)

User verdicts on 12 new pairs: teacher v4c + blind read-back better 2 / same 5 / worse 0; teacher v4b better 2 / same 2 / worse 1 (v2 was 1 / 7 / 7). These are the first teachers that improve drafts in the user's eyes.

On these 12 pairs every Opus judge prefers the revision: blind side-by-side 12/12, taste-v4 absolute judge with the two sides scored in separate batches 12/12 (drafts 4–7, revisions 7–8, whatever the user said). Opus reads Opus-written replacement text as human (self-preference), so no Opus judge can rank Opus-teacher output. The style classifier (logistic regression on pipeline.style_metrics, trained on human sources vs DeepSeek drafts, no user labels; AI-only T/F AUC 0.66) is noisy on these pairs.

Where the suggestions are not Opus's (Qwen-feedback revisions; draft and revision both T/F-judged by the user, 46 implicit pairs), the taste-v4 absolute judge agrees with the user on 7 of 11 decisive pairs, 0 opposite, 4 ties; taste v3c 6/2/3; Opus first-read 3/3/5; style classifier 7/4.

SFT build, v4c + read-back on the other 135 SFT drafts (2026-12-03, stopped by the user for cost): teacher suggestions 135/135 (Opus 13, then Sonnet 122 over the API; Sonnet ≈20k output tokens per draft). Round-1 DeepSeek revisions 135/135 (method `teacher4c`). Sonnet read-back 69/135 (≈9k output tokens each; 65 AI / 2 human / 2 unparsed), stopped when the Claude key ran out. Round 2 (`teacher4c-rb`) 0/135, DeepSeek key also out of balance. Sonnet teacher output was never judged by the user.

## 11. Human-vs-AI classifier as reward (2026-12-03)

Train: 210 People's Daily essays vs 555 AI (DeepSeek 321 from clf_ai.py, Haiku 5.5 195, workbench drafts); sources tied to user-judged/compared texts and heldout excluded. Test: user T/F AUC (AI-only: 37 T vs 74 F), implicit pairs (11 decisive), explicit pairs (23 decisive).

- char 1-3gram LR: val 1.000; AI-only 0.555; implicit 4/7; explicit 15/8.
- Qwen3-4B LoRA r16, 2 ep, raw text: val 1.000 (loss 0 by step 75); AI-only 0.536; implicit 2/9; explicit 13/10. Shortcut: AI texts and workbench originals carry a `## title` + blank-line paragraphs, corpus texts do not; even the 5 human originals scored as AI. Fixed by norm() in clf_export/clf_train.
- char LR, normalized: val 0.988; AI-only 0.555; implicit 5/6; explicit 15/8.
- Qwen3-4B LoRA, normalized: val 1.000; AI-only 0.567 (best checkpoint 0.585); implicit 5/6; explicit 12/11.
  Human-vs-DeepSeek separation is easy and does not transfer to the user's ranking among AI texts (earlier style_metrics LR: AI-only 0.66, implicit 7/4).
- LLM pairwise judge (scripts/judge_pairs.py, both orders, verdict only if orders agree), 2026-12-04: glm-5.3 implicit 5 agree / 4 opposite / 2 inconsistent, explicit 9 / 10 / 4 — chance. kimi-k3.1-pro: proxy 502 on every call, no result.
- R0 (scripts/r0_train.py, Qwen3-4B LoRA scalar, BT on 1,393 original-vs-DeepSeek-polish paragraph pairs), 2026-12-04: pair acc val 0.993, held-out "vivid" family 0.963; gate metric (para-mean) essay AI-only AUC 0.432, implicit 6/11, explicit 10/23 — Gate 1 fails. Learns "polished copy" perfectly; that does not rank the user's essay labels.
