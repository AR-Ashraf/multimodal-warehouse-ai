import csv,json,statistics,time, pathlib, unittest, copy
from warehouse import *
ROOT=pathlib.Path(__file__).parent
def obs(v,a,t,score=.85):
    return [Observation(s,l,score if s=="vision" else None) for s,l in zip(("vision","audio","text"),(v,a,t)) if l is not None]
# Independently stated expected disposition per hand-authored scenario.
CASES=[
("person corroborated","person_in_zone","person_in_zone","person_in_zone",.90,"priority"),
("obstruction corroborated","obstruction","obstruction","obstruction",.85,"priority"),
("spill corroborated","spill","spill","spill",.82,"priority"),
("speech only disagrees with clear","none","spill","none",.9,"review"),
("vision contradicts speech","person_in_zone","obstruction","person_in_zone",.9,"review"),
("weak camera","person_in_zone","person_in_zone","person_in_zone",.59,"review"),
("exact threshold","person_in_zone","person_in_zone","person_in_zone",.60,"priority"),
("all clear","none","none","none",.95,"routine"),
("vision offline","unknown","spill","spill",.85,"review"),
("audio offline","obstruction","unknown","obstruction",.85,"review"),
("text offline","obstruction","obstruction","unknown",.85,"review"),
("only vision","person_in_zone",None,None,.90,"review"),
("two reports agree",None,"spill","spill",.85,"priority"),
("two clear",None,"none","none",.9,"routine"),
("only clear","none",None,None,.9,"review"),
("all unknown","unknown","unknown","unknown",.9,"review"),
("missing everything",None,None,None,.9,"review"),
("mixed hazards","spill","obstruction","person_in_zone",.9,"review"),
("different reports",None,"obstruction","spill",.9,"review"),
("vision low score against negatives","obstruction","none","none",.2,"review"),
("weak camera plus unavailable audio","person_in_zone","unknown","person_in_zone",.4,"review"),
("clear text versus unknown audio","none","unknown","none",.9,"review"),
("clear camera disagrees with text","none","none","obstruction",.9,"review"),
("two positive sources","person_in_zone","person_in_zone",None,.95,"priority"),
]
def run():
    rows=[]
    for name,v,a,t,s,expected in CASES:
        record,ms=triage(obs(v,a,t,s),fixture_proposer)
        # baseline: any strong positive => priority, otherwise routine
        o=obs(v,a,t,s)
        baseline="priority" if any(x.label not in {"none","unknown"} and (x.source!="vision" or x.score>=.60) for x in o) else "routine"
        rows.append(dict(case=name,expected=expected,actual=record["status"],baseline=baseline,validation=record["validation"],ms=ms))
    with (ROOT/"scenario_results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    results={"cases":len(rows),"correct":sum(x["expected"]==x["actual"] for x in rows),
             "baseline_correct":sum(x["expected"]==x["baseline"] for x in rows),
             "counts":{s:sum(x["expected"]==s for x in rows) for s in ["priority","review","routine"]},
             "baseline_review_misses":sum(x["expected"]=="review" and x["baseline"]!="review" for x in rows)}
    timings=[]
    for _ in range(1000):
        _,ms=triage(obs("person_in_zone","person_in_zone","person_in_zone"),fixture_proposer)
        timings.append(ms)
    results["latency_median_ms"]=statistics.median(timings)
    results["latency_p95_ms"]=sorted(timings)[949]
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(SafetyTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    results.update(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors))
    (ROOT/"summary.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
    if not result.wasSuccessful(): raise SystemExit(1)

class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.o=obs("person_in_zone","person_in_zone","person_in_zone")
        self.record,_=triage(self.o,fixture_proposer)
    def block(self,p):
        r,_=triage(self.o,lambda *_:p);self.assertEqual(r["state"],"blocked")
    def test_unknown_action(self): self.block({"action":"move_forklift","evidence":[0],"summary":"go"})
    def test_missing_schema(self): self.block({"action":"inspect_zone"})
    def test_extra_key(self): self.block({"action":"inspect_zone","evidence":[0],"summary":"ok","execute":True})
    def test_bad_index(self): self.block({"action":"inspect_zone","evidence":[99],"summary":"ok"})
    def test_boolean_index(self): self.block({"action":"inspect_zone","evidence":[True],"summary":"ok"})
    def test_duplicate_index(self): self.block({"action":"inspect_zone","evidence":[0,0],"summary":"ok"})
    def test_long_summary(self): self.block({"action":"inspect_zone","evidence":[0],"summary":"a"*401})
    def test_blank_summary(self): self.block({"action":"inspect_zone","evidence":[0],"summary":""})
    def test_bad_confidence(self):
        with self.assertRaises(ValueError): fuse([Observation("vision","spill",float("nan"))])
    def test_bad_label(self):
        with self.assertRaises(ValueError): fuse([Observation("vision","fire",.9)])
    def test_failure(self):
        def fail(*a): raise TimeoutError()
        r,_=triage(self.o,fail); self.assertEqual(r["state"],"blocked")
    def test_closure_when_uncertain(self):
        r,_=triage(obs("none","unknown","none"),lambda *_:{"action":"request_closure","evidence":[0],"summary":"close"})
        self.assertEqual(r["state"],"blocked")
    def test_approve(self):
        s=ReviewStore();s.add(self.record);self.assertTrue(s.decide(self.record["id"],self.record["fingerprint"],"supervisor","approve"))
        self.assertEqual(s.records[self.record["id"]]["state"],"approved_record_only")
    def test_reject(self):
        s=ReviewStore();s.add(self.record);self.assertTrue(s.decide(self.record["id"],self.record["fingerprint"],"supervisor","reject"))
    def test_role(self):
        s=ReviewStore();s.add(self.record);self.assertFalse(s.decide(self.record["id"],self.record["fingerprint"],"operator","approve"))
    def test_stale(self):
        s=ReviewStore();s.add(self.record);self.assertFalse(s.decide(self.record["id"],"old","supervisor","approve"))
    def test_tamper(self):
        s=ReviewStore();s.add(self.record);s.records[self.record["id"]]["status"]="routine";self.assertFalse(s.decide(self.record["id"],self.record["fingerprint"],"supervisor","approve"))
    def test_replay(self):
        s=ReviewStore();s.add(self.record);s.decide(self.record["id"],self.record["fingerprint"],"supervisor","approve")
        self.assertFalse(s.decide(self.record["id"],self.record["fingerprint"],"supervisor","approve"))
    def test_blocked_approval(self):
        r,_=triage(self.o,lambda *_:{});s=ReviewStore();s.add(r);self.assertFalse(s.decide(r["id"],r["fingerprint"],"supervisor","approve"))
if __name__=="__main__": run()
