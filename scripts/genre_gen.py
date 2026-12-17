"""Out-of-genre test (2026-12-16): run writer_gen.py unchanged, with two genre names added to the student prompt's REG
(news -> 新闻, fiction -> 小说, as workbench REGISTER_NAMES / the task prompt name them). Same argv as writer_gen.py.
usage (box, /root/work/rl): N=4 TEMP=0.7 python genre_gen.py rows.json out.json ARM ADAPTER
"""

import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_train  # noqa: E402

sft_train.REG.update({"news": "新闻", "fiction": "小说"})
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "writer_gen.py"), run_name="__main__")
