"""Genre names and the student (Qwen3-4B direct writer) prompt: the same in SFT, DPO, GRPO and generation.

REG covers the two training genres and the two out-of-genre test genres (12-16); every prompt in the project uses these names.
"""

import os

REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答", "news": "新闻", "fiction": "小说"}

PROMPT = (
    "把下面这篇{reg}改写成一篇读起来像真人写的{reg}：保留全部事实、观点和先后经过，篇幅相近。直接输出全文。\n\n{text}"
)
if os.environ.get("TASK") == "list":  # list writer (2026-12-07): input = fact list of the text, not the text
    PROMPT = "根据下面的要点和细节，写一篇{reg}。要点和细节都要写到。直接输出全文。\n\n{text}"
