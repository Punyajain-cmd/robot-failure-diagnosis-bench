"""Score predictions on the public RFD-Bench v2.1 splits.

Usage:
  python score.py --episodes data/jsonl/test_public.jsonl --pred preds.jsonl
preds.jsonl: one JSON object per line, {"id": "...", "answer": "C"}  ("answer" may also be a raw model reply;
the first standalone option letter in it is used).
Prints accuracy per track, per cause, trap-agnostic abstention precision/recall, and always-abstain/majority references.
Scoring on the private test split is not available in this release."""
import argparse, collections, json, re

def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]

def parse_letter(text, letters):
    if text is None: return None
    t = str(text).strip()
    if t in letters: return t
    m = re.search(r"\b([A-H])\b", t)
    return m.group(1) if m and m.group(1) in letters else None

def abstain_letter(row):
    for l, txt in row["options"]:
        if txt.lower().startswith("insufficient evidence"): return l
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episodes", nargs="+", required=True); ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    rows = [r for p in a.episodes for r in load(p)]
    pred = {p["id"]: p.get("answer") for p in load(a.pred)}
    miss = [r["id"] for r in rows if r["id"] not in pred]
    if miss: print(f"WARNING: {len(miss)} rows have no prediction (counted wrong)")
    acc = collections.defaultdict(list); tp = fp = fn = 0
    for r in rows:
        letters = [l for l, _ in r["options"]]
        p = parse_letter(pred.get(r["id"]), letters); ok = p == r["answer"]
        for k in ("all", "track:" + r["track"], "split:" + r["split"], "cause:" + r["cause"]): acc[k].append(ok)
        al = abstain_letter(r)
        if p is not None and p == al: tp += (r["answer"] == al); fp += (r["answer"] != al)
        if r["answer"] == al and p != al: fn += 1
    for k in sorted(acc): print(f"{k:42s} n={len(acc[k]):4d} acc={sum(acc[k])/len(acc[k]):.3f}")
    print(f"abstain precision={tp/max(tp+fp,1):.3f} recall={tp/max(tp+fn,1):.3f}")
    maj = collections.Counter(r["cause"] for r in rows).most_common(1)[0]
    print(f"reference: majority-cause share={maj[1]/len(rows):.3f} ({maj[0]}), uniform chance~{1/7:.3f}")

if __name__ == "__main__": main()
