"""Queue revisions for pairwise review against their own draft (workbench tab 六 比较).

    uv run python scripts/queue_pairs.py 673 674 ...            # revision ids
    uv run python scripts/queue_pairs.py --method teacher       # every revision of this feedback method not yet queued

Each pair is (a = the draft, stored as an unrevised revision row, b = the revision); which side b is shown on is
random and fixed. Both rows get hidden = 'pair' (unless already judged or hidden) so they stay out of the T/F queue.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from workbench import app, db, prompts  # noqa: E402


def queue(c, rid, rnd):
    if c.execute("SELECT 1 FROM comparisons WHERE b_id = ?", (rid,)).fetchone():
        return f"{rid}: already queued"
    draft_id, draft = c.execute(
        """SELECT d.id, d.text FROM revisions r JOIN feedback f ON f.id = r.feedback_id
                                   JOIN drafts d ON d.id = f.draft_id WHERE r.id = ?""",
        (rid,),
    ).fetchone()
    fid = c.execute(
        "INSERT INTO feedback (draft_id, method, author, text) VALUES (?, 'reference', 'pair', '')", (draft_id,)
    ).lastrowid
    a = c.execute(
        "INSERT INTO revisions (feedback_id, provider, model, text, hidden) VALUES (?, 'none', 'unrevised', ?, 'pair')",
        (fid, draft),
    ).lastrowid
    c.execute(
        """UPDATE revisions SET hidden = 'pair' WHERE id = ? AND hidden IS NULL
                 AND id NOT IN (SELECT revision_id FROM judgements)""",
        (rid,),
    )
    left = rnd.random() < 0.5
    c.execute("INSERT INTO comparisons (a_id, b_id, b_left) VALUES (?, ?, ?)", (a, rid, int(left)))
    return f"{rid}: draft {draft_id} -> pair (b on {'left' if left else 'right'})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", type=int)
    ap.add_argument("--method", help="queue every revision whose feedback has this method")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    c = app.conn()
    db.init(c, prompts.DEFAULTS)
    ids = list(args.ids)
    if args.method:
        ids += [
            r[0]
            for r in c.execute(
                """SELECT r.id FROM revisions r JOIN feedback f ON f.id = r.feedback_id
                                           WHERE f.method = ? ORDER BY r.id""",
                (args.method,),
            )
        ]
    rnd = random.Random(args.seed)
    for rid in ids:
        print(queue(c, rid, rnd))
    c.commit()


if __name__ == "__main__":
    main()
