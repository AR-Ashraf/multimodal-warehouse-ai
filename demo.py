import argparse,json
from warehouse import triage,fixture_proposer,ReviewStore
from evaluate import CASES,obs
p=argparse.ArgumentParser(description="Warehouse decision-support demo: fixture or optional live mode.")
p.add_argument("--case", type=int, default=0)
p.add_argument("--list",action="store_true")
p.add_argument("--decide",choices=["approve","reject"])
p.add_argument("--live",action="store_true")
p.add_argument("--image")
p.add_argument("--audio")
p.add_argument("--text",default="")
p.add_argument("--roi",type=float,nargs=4,default=[.2,.2,.8,.95])
p.add_argument("--weights",default="yolov8n.pt")
a=p.parse_args()
if a.list:
    for i,c in enumerate(CASES): print(i,c[0])
    raise SystemExit
if a.live:
    if not a.image or not a.audio: p.error("--live requires --image and --audio")
    from adapters import live
    record,ms=live(a.image,a.audio,a.text,a.roi,a.weights)
else:
    name,v,au,t,s,expected=CASES[a.case]
    record,ms=triage(obs(v,au,t,s),fixture_proposer)
    print("FIXTURE MODE (not model inference):",name)
print(json.dumps(record,indent=2)); print(f"Pipeline time: {ms:.3f} ms (excludes live perception/classification)")
if a.decide:
    store=ReviewStore();store.add(record)
    ok=store.decide(record["id"],record["fingerprint"],"supervisor",a.decide)
    print("Review outcome:",ok,store.records[record["id"]]["state"])
