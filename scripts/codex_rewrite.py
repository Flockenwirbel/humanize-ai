"""Sol (codex) as teacher rewriter under rule (b) + 'restructure and add voice' (2026-12-11 probe).
usage: uv run python scripts/codex_rewrite.py items.json out.jsonl   (items: [{id, register, text, topic, purpose, points}];
env WORKERS 3, CODEX_MODEL). Resumable. Output {id, rewrite}.
"""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from codex_absolute import REFERENCE  # noqa: E402  (module only defines constants when imported with no argv items)

PROMPT = (
    "下面是一个中文{reg}写作任务，和AI按这个任务写出的稿子。请改写这篇稿子，让它读起来像一位真人作者自己写的、没有经过AI润色。\n\n"
    "关于真人文本和AI文本的区别，参考：\n{ref}\n\n"
    "规则：\n"
    "1. 任务要点里的每一条事实和作者的观点都要保留，不得改错。\n"
    "2. 不得新增要点和稿子里都没有的事实、人物、数字、引语或事件。可以加入作者自己的反应、议论和感受。不要为了像真人而故意制造错字、语病、犹豫或改口。\n"
    "3. 稿子里为渲染气氛添加的场景、道具、比喻、金句可以删掉或压缩；不必保留稿子的结构、顺序和首尾呼应，可以重新组织。\n"
    "4. 笔墨要不平均：挑作者最在意的一两处，把那件事完整地讲出来（经过、场面、对话、作者当时顺带想到的事，可以岔开一笔），只用稿子和要点里已有的事实；其余要点简短交代。稿子里替读者归纳判断的整句、对仗句、排比句，换成作者平常说话的口气把意思讲出来，不要原样保留。稿子里作者的每个判断和立场都要保留，语气的强弱和方向也不能改（例如“不敢说特有”不能变成“绝对算一个”）。不要每一部分都按同一个套路展开（如判断、举例、利弊、建议）。"
    "如果稿子是一条条摆论据、或一项项罗列（几个原因、几款产品），也要分轻重：作者最有话说的一两条细讲（经过、原话、作者自己碰到或想到的），其余几条一两句带过甚至只点个名，不要每条都配一句归纳；"
    "结论用口语交代一次就够，结尾不要再把结论总结一遍，可以停在最后一件具体的事上，或者顺嘴再补一句想到的别的话。"
    "不要用反问句或金句收束段落，结尾不要回扣开头。\n"
    "5. 篇幅不少于原稿的九成，最多比原稿多两成。删掉金句、点题句、替读者解释感受的句子，再把次要要点压短，省下的篇幅全部用在那一两处上：多讲事情本身，不靠新增感想、评价或解释来凑篇幅；写完一个细节就停，不要在后面跟一句评价或感想，也不要把说过的意思换个说法再说一遍。结尾的落点和情绪方向要和原稿一致。\n"
    "6. 不要用任何工具。只输出改写后的正文，不要标题，不要任何说明。\n\n"
    "【任务】\n主题：{topic}\n写作目的与口吻：{purpose}\n要点：\n{points}\n\n【稿子】\n{text}"
)
REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答"}

if __name__ == "__main__":
    items = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()

    def one(p):
        if p["id"] in done:
            return
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            last = f.name
        m_arg = ["-m", os.environ["CODEX_MODEL"]] if os.environ.get("CODEX_MODEL") else []
        r = subprocess.run(
            ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", *m_arg, "-o", last, "-"],
            input=PROMPT.format(
                reg=REG[p["register"]], ref=REFERENCE, **{k: p[k] for k in ("topic", "purpose", "points", "text")}
            ),
            capture_output=True,
            text=True,
            timeout=900,
            cwd=tempfile.gettempdir(),
        )
        ans = open(last, encoding="utf-8").read().strip()
        os.unlink(last)
        if len(ans) < 200:
            print("noanswer", p["id"], r.returncode, (r.stderr or ans)[-200:], flush=True)
            return
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": p["id"], "rewrite": ans}, ensure_ascii=False) + "\n")
        print(p["id"], len(p["text"]), "->", len(ans), flush=True)

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 3))) as ex:
        list(ex.map(one, items))
