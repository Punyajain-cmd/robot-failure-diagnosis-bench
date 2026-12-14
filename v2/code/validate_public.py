"""Validate the public RFD-Bench v2.1 release (runs on the public files only).
Usage: python validate_public.py [--root .]   (frames are checked only if the frames/ folder is present)"""
import argparse, collections, json, os, sys

SPLITS = ["train", "validation", "test_public"]
REQ = ["id", "track", "robot", "scenario", "family", "split", "mask", "prompt", "options", "frames", "answer", "cause"]
FORBID = ["/workspace", "/home/", ".secrets"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); a = ap.parse_args()
    d = os.path.join(a.root, "data", "jsonl"); errs = []; rows = []
    for s in SPLITS:
        p = os.path.join(d, s + ".jsonl")
        if not os.path.exists(p): errs.append(f"missing {p}"); continue
        for l in open(p):
            r = json.loads(l); rows.append(r)
            for k in REQ:
                if k not in r: errs.append(f"{r.get('id')} missing {k}")
            if r["answer"] not in [x for x, _ in r["options"]]: errs.append(f"{r['id']} answer not in options")
            if r["split"] != ("validation" if s == "validation" else s) and not (s == "validation" and r["split"] in ("val", "validation")):
                errs.append(f"{r['id']} split field {r['split']} != file {s}")
            if r["split"] == "test_private": errs.append(f"{r['id']} private row in public file")
            t = json.dumps(r)
            for b in FORBID:
                if b in t: errs.append(f"{r['id']} contains forbidden string {b}")
    c = collections.Counter(r["id"] for r in rows); errs += [f"dup id {i}" for i, n in c.items() if n > 1]
    fs = collections.defaultdict(set)
    for r in rows: fs[r["family"]].add(r["split"])
    errs += [f"family {f} in several splits {sorted(s)}" for f, s in fs.items() if len(s) > 1]
    fr = os.path.join(a.root, "frames")
    if os.path.isdir(fr):
        have = set(os.listdir(fr)); ref = {os.path.basename(f) for r in rows for f in r["frames"]}
        errs += [f"missing frame {f}" for f in sorted(ref - have)] + [f"orphan frame {f}" for f in sorted(have - ref)]
    else: print("note: frames/ not present, frame checks skipped")
    print(f"rows={len(rows)} by split/track:", dict(collections.Counter((r['split'], r['track']) for r in rows)))
    print("ERRORS", len(errs)); [print(" ", e) for e in errs[:20]]
    sys.exit(1 if errs else 0)

if __name__ == "__main__": main()
