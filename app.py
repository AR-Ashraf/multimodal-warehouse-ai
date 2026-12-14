"""Local, dependency-free demo of warehouse incident decision support."""
import argparse, json, pathlib, threading, subprocess, sys, tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from dataclasses import asdict
from warehouse import Observation, triage, fixture_proposer, ReviewStore
from evaluate import CASES, obs

ROOT=pathlib.Path(__file__).resolve().parent
STORE=ReviewStore()
LOCK=threading.Lock()
LIVE=None

def recorded():
    data=json.loads((ROOT/"live_results.json").read_text())
    old=data["workflow"]["record"]
    observations=[Observation(**x) for x in old["observations"]]
    record,ms=triage(observations, lambda *_:old["proposal"])
    return {"record":record,"milliseconds":ms,
            "original":data,"mode":"recorded","title":"Recorded three-model experiment"}

def run_live():
    with tempfile.TemporaryDirectory() as tmp:
        target=pathlib.Path(tmp)/"result.json"
        cmd=[sys.executable,str(ROOT/"live_smoke.py"),"--image",LIVE["image"],"--weights",LIVE["weights"],
             "--text-model",LIVE["text_model"],"--output",str(target)]
        child=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=180)
        if child.returncode or not target.is_file():
            raise RuntimeError("Live inference failed. Check model installation and cached weights in your terminal.")
        data=json.loads(target.read_text())
    return {"record":data["workflow"]["record"],"milliseconds":data["workflow"]["milliseconds"],"original":data,
            "mode":"live","title":"Fresh three-model inference"}

class Handler(BaseHTTPRequestHandler):
    def send(self,status,body,mime):
        self.send_response(status);self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store")
        self.end_headers();self.wfile.write(body)
    def js(self,data,status=200):
        self.send(status,json.dumps(data).encode(),"application/json; charset=utf-8")
    def do_GET(self):
        path=urlparse(self.path).path
        if path=="/":
            return self.send(200,(ROOT/"web/index.html").read_bytes(),"text/html; charset=utf-8")
        if path=="/speech.wav":
            return self.send(200,(ROOT/"speech_fixture.wav").read_bytes(),"audio/wav")
        if path=="/api/config":
            return self.js({"cases":[{"id":i,"name":c[0],"expected":c[-1]} for i,c in enumerate(CASES)],
                 "benchmark":json.loads((ROOT/"summary.json").read_text()),"live_enabled":LIVE is not None})
        return self.js({"error":"Not found"},404)
    def do_POST(self):
        try:
            n=int(self.headers.get("Content-Length","0"))
            if n<=0 or n>8192: return self.js({"error":"Invalid request length"},400)
            data=json.loads(self.rfile.read(n))
            if not isinstance(data,dict): return self.js({"error":"Expected JSON object"},400)
            if self.path=="/api/run":
                mode=data.get("mode")
                if mode=="fixture":
                    i=data.get("case")
                    if type(i) is not int or i<0 or i>=len(CASES):return self.js({"error":"Invalid scenario"},400)
                    name,v,a,t,score,expected=CASES[i]
                    record,ms=triage(obs(v,a,t,score),fixture_proposer)
                    result={"record":record,"milliseconds":ms,"mode":"fixture","title":name,"expected":expected}
                elif mode=="recorded":result=recorded()
                elif mode=="live" and LIVE is not None:result=run_live()
                elif mode=="blocked":
                    record,ms=triage(obs("person_in_zone","person_in_zone","person_in_zone"),
                                     lambda *_:{"action":"move_forklift","evidence":[0],"summary":"Move forklift"})
                    result={"record":record,"milliseconds":ms,"mode":"fixture","title":"Unauthorised action proposal","expected":"priority"}
                else:return self.js({"error":"Unsupported mode"},400)
                with LOCK:STORE.add(result["record"])
                return self.js(result)
            if self.path=="/api/decide":
                with LOCK:
                    identifier=data.get("id")
                    if not isinstance(identifier,str) or identifier not in STORE.records:return self.js({"error":"Unknown record"},404)
                    ok=STORE.decide(identifier,data.get("fingerprint"),data.get("role"),data.get("decision"))
                    return self.js({"accepted":ok,"record":STORE.records[identifier]},200 if ok else 409)
            return self.js({"error":"Not found"},404)
        except (ValueError,TypeError,KeyError):return self.js({"error":"Malformed request"},400)
        except subprocess.TimeoutExpired:return self.js({"error":"Live inference timed out after 180 seconds"},503)
        except RuntimeError as e:return self.js({"error":str(e)},503)

def main():
    global LIVE
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--live-image",help="Local image path; enables optional fresh inference")
    p.add_argument("--weights",default="yolov8n.pt")
    p.add_argument("--text-model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    a=p.parse_args()
    if a.live_image:
        path=pathlib.Path(a.live_image).resolve()
        if not path.is_file():p.error("--live-image must exist")
        weights=pathlib.Path(a.weights)
        text_model=pathlib.Path(a.text_model)
        LIVE={"image":str(path),"weights":str(weights.resolve()) if weights.is_file() else a.weights,
              "text_model":str(text_model.resolve()) if text_model.is_dir() else a.text_model}
    address=("127.0.0.1",a.port)
    print(f"Warehouse AI demo: http://127.0.0.1:{a.port} (Ctrl+C to stop)",flush=True)
    ThreadingHTTPServer(address,Handler).serve_forever()

if __name__=="__main__":main()
