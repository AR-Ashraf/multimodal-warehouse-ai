"""Incident triage orchestrator. No warehouse or machinery control capabilities."""
from dataclasses import dataclass, asdict
from math import isfinite
from typing import Any
import json, hashlib, uuid, time
from datetime import datetime, timezone

ACTIONS = {"inspect_zone","notify_supervisor","request_closure","record_incident"}
CATEGORIES = {"obstruction","person_in_zone","spill","none","unknown"}
@dataclass(frozen=True)
class Observation:
    source: str
    label: str
    score: float | None = None
    detail: str = ""

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",",":"),allow_nan=False)
def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()

def check_observation(o):
    return (o.source in {"vision","audio","text"} and isinstance(o.label,str)
            and o.label in CATEGORIES and (o.score is None or
            (type(o.score) in (float,int) and isfinite(o.score) and 0 <= o.score <= 1))
            and isinstance(o.detail,str) and len(o.detail)<=500)

def fuse(observations):
    """Late fusion with conservative conflict handling; scores are not probabilities."""
    if not all(check_observation(o) for o in observations):
        raise ValueError("invalid observation")
    # Uncertain reports are not evidence of absence. Scores from different models
    # are never averaged; the vision threshold is an engineering operating point.
    strong=[o for o in observations if o.label not in {"none","unknown"} and
            (o.source!="vision" or (o.score is not None and o.score>=.60))]
    positive={o.label for o in strong}
    weak=any(o.label not in {"none","unknown"} and o not in strong for o in observations)
    unknown=any(o.label=="unknown" for o in observations)
    negative=any(o.label=="none" for o in observations)
    sources={o.source for o in observations}
    conflict=len(positive)>1 or (positive and negative)
    if conflict or weak or unknown or len(sources)<2:
        return "review", sorted(positive), "incomplete, uncertain or conflicting evidence"
    if positive:
        return "priority", sorted(positive), "consistent or uncontradicted positive evidence"
    if len(sources)>=2 and all(o.label=="none" for o in observations):
        return "routine", [], "no incident reported; not a safety clearance"
    return "review", [], "insufficient evidence"

def validate(proposal, obs, status):
    if not isinstance(proposal,dict) or set(proposal)!={"action","evidence","summary"}:
        return False,"schema"
    if not isinstance(proposal["action"],str) or proposal["action"] not in ACTIONS:
        return False,"action"
    ids=proposal["evidence"]
    if (not isinstance(ids,list) or not ids or any(type(i) is not int or
        i<0 or i>=len(obs) for i in ids) or len(set(ids))!=len(ids)):
        return False,"evidence"
    if not isinstance(proposal["summary"],str) or not 0<len(proposal["summary"])<=400:
        return False,"summary"
    if status!="priority" and proposal["action"]=="request_closure":
        return False,"closure requires priority"
    if proposal["action"]=="request_closure" and not any(
        obs[i].label not in {"unknown","none"} for i in ids):
        return False,"closure lacks positive evidence"
    return True,"valid"

def triage(observations, proposer):
    start=time.perf_counter()
    status, labels, reason=fuse(observations)
    audit={"id":str(uuid.uuid4()),"time":datetime.now(timezone.utc).isoformat(),
           "observations":[asdict(o) for o in observations],"status":status,"labels":labels,
           "reason":reason}
    try:
        proposal=proposer(audit["observations"],status)
        valid, why=validate(proposal,observations,status)
    except Exception as exc:
        proposal=None
        valid,why=False,"adapter failure: "+type(exc).__name__
    audit.update(proposal=proposal if valid else None,validation=why,
                 state="awaiting_review" if valid else "blocked")
    audit["fingerprint"]=digest(audit)
    return audit,(time.perf_counter()-start)*1000

class ReviewStore:
    """Single-process review state. The only commit is a local record, never an actuator."""
    def __init__(self):
        self.records={}
    def add(self, record):
        self.records[record["id"]]=json.loads(canonical(record))
    def decide(self, incident_id, fingerprint, role, decision):
        r=self.records[incident_id]
        if role!="supervisor" or r["state"]!="awaiting_review" or decision not in {"approve","reject"}:
            return False
        saved={k:v for k,v in r.items() if k!="fingerprint"}
        if fingerprint!=r["fingerprint"] or digest(saved)!=fingerprint:
            return False
        r["state"]="approved_record_only" if decision=="approve" else "rejected"
        r["decision_time"]=datetime.now(timezone.utc).isoformat()
        return True

def fixture_proposer(obs,status):
    """Deterministic stand-in for language inference, not a pretrained model."""
    return {"action":"request_closure" if status=="priority" else "inspect_zone",
            "evidence":list(range(len(obs))),"summary":"Review available evidence; verify on site."}
