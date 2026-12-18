"""Resumable, threaded loop shared by the one-call-per-item judges (single, meaning, fix)."""

from concurrent.futures import ThreadPoolExecutor

from ..io import append_jsonl, done_ids


def run_resumable(items, out, judge, workers, show=None):
    """judge(item) -> (record, err); record None = no usable answer (printed as 'noanswer id err', retried on the next run).
    Records are appended to `out` as they arrive; ids already in `out` are skipped. show(record) -> progress line or None."""
    done = done_ids(out)

    def one(p):
        if p["id"] in done:
            return
        rec, err = judge(p)
        if rec is None:
            print("noanswer", p["id"], err, flush=True)
            return
        append_jsonl(out, rec)
        if show:
            print(show(rec), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, items))
