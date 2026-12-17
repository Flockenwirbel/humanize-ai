"""Sol absolute score of ONE text against a written reference of the taste Sol showed in its pairwise reasons (2026-12-11 probe).
usage: uv run python scripts/codex_absolute.py items.json out.jsonl   (items: [{id, register, text}]; env WORKERS 4, CODEX_MODEL)
Resumable: ids already in out.jsonl are skipped. Output {id, score (1-10), reason}.
"""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sol_call  # noqa: E402

# Condensed from Sol's own reasons in data/round_b calib_a/calib_b/sol_out (human vs DeepSeek draft, rewrite vs draft).
REFERENCE = """真人写的文本常见：偏离主线但具体的细节、名称、数字；作者自己的判断和反应；篇幅和笔墨跟着作者在意的地方走，不平均分配；转折和顺序跟着作者的思路，不一定工整；结尾不一定收束。错字、语病、粗糙处不是判断依据：不要因为有这些就认为是真人，也不要因为没有就认为是AI。
AI写的或AI润色过的文本常见：模板式开场（如“先说结论”、开头先总起全文）；段落或全文用工整的金句、警句收束；首尾呼应、反复点题、把前文意象一一扣回；把素材串成一个完整、齐整的故事；工整的对照和排比；场景结尾补一句抒情；比喻密集、口吻统一设计；把读者自己能感到的东西说破；具体细节被概括掉。"""

PROMPT = (
    "下面是一篇中文{reg}。请判断它读起来像不像真人作者写的、没有经过AI润色的文本。参考标准：\n{ref}\n"
    "这只是参考，请通读全文整体判断，不要只数特征。不要用任何工具，只读文本。\n"
    "先用几句话说明理由（引用原文词句），最后一行只写：评分：N（N 为 1 到 10 的整数，10 = 确定是真人写的，1 = 确定是AI写的或AI润色过的）\n\n"
    "【文本】\n{text}"
)
REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答", "news": "新闻", "fiction": "小说"}  # news/fiction: genre test 12-16
if (
    os.environ.get("SOL_PROMPT") == "v2"
):  # 2026-12-14 user: v1 rewards cutting (its AI tells are all deletable lines) -> judge the writing, not the amount
    REFERENCE += (
        "\n篇幅和内容多少不是判断依据：交代得完整、保留的素材多，不算AI特征；删得少、写得短，也不算真人特征。"
        "只看怎么写：用词、句子的样子、语气、段落怎么组织。上面列的AI特征，要看它是不是真的还以那种写法出现"
        "（比如金句、抒情句是否仍是金句、抒情的写法），而不是看文中有没有那段内容。"
    )

if (
    os.environ.get("SOL_PROMPT") == "v3"
):  # 2026-12-14 user: Sol faulty — neat human essays (summary, circle-back) scored 2-4 under v1
    REFERENCE = """真人写的文本常见：具体的细节、名称、数字；作者自己的判断和反应；用词和句式有个人习惯，口吻前后不完全统一。
AI写的或AI润色过的文本常见：用词平滑、四平八稳，换成谁写都差不多；比喻和抒情句是套用的现成说法，不贴着这件事本身；把读者自己能感到的东西说破；具体细节被概括掉；口吻统一设计、每句都在同一个调子上。
注意：结构工整、总起总结、首尾呼应、点题收束、分条论述、抒情结尾、书面化的正式文风，在真人写的报纸散文、书评和知乎科普里都很常见，本身不是AI特征。不要因为结构齐整或有总结就判为AI，要看具体的语句是不是AI的写法。"""
elif (
    os.environ.get("SOL_PROMPT") == "v4"
):  # 2026-12-14: from Sol's pairwise reasons, 15 neat + 30 i.i.d. human-vs-draft pairs (44/45 correct)
    REFERENCE = """真人写的文本常见：细节具体到“这件事怎么办的、谁做了什么”，而且只属于这个作者和这件事，有时并不服务于主旨；保留不体面、不讨巧的自我位置（失约、窘迫、偏见、对亲人不太好听的看法）；有来路的个人用词（圈内昵称、方言土话、自己的说法），重复和别扭也带着作者的说话惯性；留着知识缺口和没想清楚的地方；判断有时说得过重或跑偏，但听得出是谁在说。
AI写的或AI润色过的文本常见：细节是给场景“配齐质感”或给结论“配图”，写东西看起来怎样，换个人换件事也能用；把摩擦和难堪磨平，人物和叙述者都显得妥帖、体面；全文朝同一个情绪调子走，反复用同一种手法（对偶、金句、抒情句）替读者把感想说圆；判断和金句的确定程度超过前文给出的材料；局部好看的细节放回上下文却接不上，时间、因果或场景有小的错位；口语是设计出来面向读者的（设问、俏皮话），不是熟人之间随口的话。
注意：结构工整、总起总结、首尾呼应、点题收束、分条论述、抒情结尾、书面化正式文风、排比，在真人写的报纸散文、书评和知乎科普里都很常见，单凭这些不能判为AI。要看上面这些具体写法。"""
elif (
    os.environ.get("SOL_PROMPT") == "v5"
):  # 2026-12-15 user's marks on 44 Sol-criticised sentences (41 fine): v1 minus every AI item the user cleared
    REFERENCE = """真人写的文本常见：偏离主线但具体的细节、名称、数字；作者自己的判断和反应；篇幅和笔墨跟着作者在意的地方走，不平均分配；转折和顺序跟着作者的思路，不一定工整；结尾不一定收束。错字、语病、粗糙处不是判断依据：不要因为有这些就认为是真人，也不要因为没有就认为是AI。
AI写的或AI润色过的文本常见：模板式开场（如“先说结论”、开头先总起全文）；比喻密集、口吻统一设计；具体细节被概括掉。
注意：下面这些写法真人也常写，本身不是AI特征，不要据此扣分：段落或全文收束、点题、首尾呼应、扣回前文；替读者归纳或点明一句；警句式、金句式的概括；工整的对照、排比；直接说出感受、场景后补一句情绪；设问、包袱、转折和判断句。"""
elif os.environ.get("SOL_PROMPT") == "v0":  # no reference list
    REFERENCE = "（不提供参考清单，按你自己的判断。）"

if __name__ == "__main__":
    items = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()

    def one(p):
        if p["id"] in done:
            return
        ans, err = sol_call.run(PROMPT.format(reg=REG[p["register"]], ref=REFERENCE, text=p["text"]))
        m = re.findall(r"评分[:：]\s*(\d+)", ans)
        if not m:
            print("noanswer", p["id"], err, flush=True)
            return
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": p["id"], "score": int(m[-1]), "reason": ans}, ensure_ascii=False) + "\n")
        print(p["id"], m[-1], flush=True)

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex:
        list(ex.map(one, items))
