"""Spawn training calls on the DEPLOYED app so they don't depend on a live client connection."""
import sys, json, modal
fractions = [float(x) for x in sys.argv[1].split(",")]
seeds = [int(x) for x in sys.argv[2].split(",")]
fn = modal.Function.from_name("t5-sizes", "run-training-t4")
calls = []
for m in ("stbr", "spot"):
    for f in fractions:
        for s in seeds:
            c = fn.spawn(m, f, s, 0, 100_000, "t4", "subset")
            calls.append({"method": m, "fraction": f, "seed": s, "call_id": c.object_id})
            print(m, f, s, c.object_id, flush=True)
json.dump(calls, open(f"/workspace/stbr-sizes-logs/calls_{sys.argv[2].replace(',','')}.json", "w"), indent=1)
