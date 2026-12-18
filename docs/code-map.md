# Code map (refactor 2026-12-18)

Logs and findings before 12-18 name the old flat `scripts/*.py` files. Live code moved into the `humanize/` package and runs as `python -m humanize.<module>` from the repo root (on the box: `PYTHONPATH=/root/work/hz`). The arguments, env variables and outputs are unchanged. Everything else moved unchanged to `archive/`.

| Old (`scripts/`)                                 | New                                                                                  |
| ------------------------------------------------ | ------------------------------------------------------------------------------------ |
| `sol_call.py`                                    | `humanize/judge/call.py`                                                             |
| `codex_absolute.py`                              | `humanize/judge/single.py`                                                           |
| `codex_meaning.py`                               | `humanize/judge/meaning.py`                                                          |
| `sol_list.py`                                    | `humanize/judge/side.py`                                                             |
| `sol_fix.py`                                     | `humanize/judge/fix.py`                                                              |
| `normalize_tuples.py`                            | `humanize/text.py` (+ `copy_share`, `loops`)                                         |
| `sft_train.py` (`PROMPT`, `REG`)                 | `humanize/train/sft.py`, prompt in `humanize/prompts.py`                             |
| `dpo_train.py` (`--merge`, `--combine`)          | `humanize/train/dpo.py`                                                              |
| `grpo_train.py`                                  | `humanize/train/grpo.py`                                                             |
| `writer_gen.py`, `genre_gen.py`                  | `humanize/writer/gen.py` (news/fiction are in `REG`)                                 |
| `dpo_pairs.py`                                   | `humanize/rl/gate.py`                                                                |
| `rl_list.py`                                     | `humanize/rl/listwise.py`                                                            |
| `rl_round.py`                                    | `humanize/rl/rounds.py`                                                              |
| `build_sft.py`                                   | `humanize/datasets/build_sft.py`                                                     |
| `agy_rewrite.py`                                 | `humanize/datasets/teacher_gemini.py`                                                |
| `codex_rewrite.py`                               | `humanize/datasets/teacher_sol.py`                                                   |
| `genre_probe.py`                                 | `humanize/datasets/genre_probe.py`                                                   |
| `genre_score.py`, `usable_ci.py`                 | `humanize/eval/`                                                                     |
| `rewriter_arms.py`, `humanizer_arm.py`           | `humanize/eval/`                                                                     |
| `repair_pairs.py`, `repair_build.py`             | `humanize/repair/pairs.py`, `humanize/repair/build.py`                               |
| `read_pack.py`, `read_server.py`                 | `humanize/read/pack.py`, `humanize/read/server.py`                                   |
| `rl_loop_k.sh`, `rl_loop_k2.sh`, `rl_loop_l.sh`  | `scripts/rl/loop_k.sh`, `loop_k2.sh`, `loop_l.sh` (shared parts in `scripts/lib.sh`) |
| `sft_c2.sh`                                      | `scripts/sft/c2.sh`                                                                  |
| `sft_c2_score.sh`, `sft_clean_eval.sh` (scoring) | `scripts/score_eval30.sh GEN OUT LABEL [SEED]`                                       |

Shared helpers: `humanize/config.py` (ROOT, MODEL, `.env`), `io.py` (JSONL), `tuples.py` (tuples, eval30), `prompts.py` (REG, student PROMPT), `judge/runner.py` (resumable threaded judge loop), `train/common.py` (encoding, LoRA setup, schedule, response log-probs), `llm.py` (workbench model client).

The box no longer needs copies of the training scripts in `/root/work/rl`: the generated job scripts set `PYTHONPATH=/root/work/hz` and call `python -m humanize...`, so the box mirror must be re-synced before the next run. To rerun an archived script exactly as it was, check out commit `4a8dee0`.
