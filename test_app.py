"""HTTP integration tests for the dependency-free browser demonstration."""
import json, threading, unittest, urllib.request
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
from app import Handler

class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0), Handler)
        cls.base=f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def get(self,path):
        return urllib.request.urlopen(self.base+path,timeout=5).read()
    def post(self,path,data):
        request=urllib.request.Request(self.base+path,json.dumps(data).encode(),{"Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(request,timeout=5) as response:
                return response.status,json.load(response)
        except HTTPError as e:
            return e.code,json.load(e)
    def test_all_fixture_scenarios(self):
        config=json.loads(self.get("/api/config"))
        self.assertEqual(len(config["cases"]),24)
        for case in config["cases"]:
            status,data=self.post("/api/run",{"mode":"fixture","case":case["id"]})
            self.assertEqual(status,200)
            self.assertEqual(data["record"]["status"],case["expected"])
    def test_review_once_and_role(self):
        _,data=self.post("/api/run",{"mode":"fixture","case":0})
        r=data["record"];payload={"id":r["id"],"fingerprint":r["fingerprint"],"role":"operator","decision":"approve"}
        self.assertEqual(self.post("/api/decide",payload)[0],409)
        payload["role"]="supervisor"
        self.assertEqual(self.post("/api/decide",payload)[1]["record"]["state"],"approved_record_only")
        self.assertEqual(self.post("/api/decide",payload)[0],409)
    def test_recorded_replay_and_rejection(self):
        _,data=self.post("/api/run",{"mode":"recorded"})
        self.assertEqual(data["mode"],"recorded")
        r=data["record"];self.assertEqual(r["status"],"review")
        self.assertEqual(self.post("/api/decide",{"id":r["id"],"fingerprint":r["fingerprint"],"role":"supervisor","decision":"reject"})[1]["record"]["state"],"rejected")
    def test_unauthorised_proposal(self):
        _,data=self.post("/api/run",{"mode":"blocked"})
        self.assertEqual(data["record"]["state"],"blocked")
        self.assertIsNone(data["record"]["proposal"])
    def test_bad_requests(self):
        self.assertEqual(self.post("/api/run",{"mode":"fixture","case":999})[0],400)
        self.assertEqual(self.post("/api/run",{"mode":"live"})[0],400)
    def test_assets(self):
        self.assertIn(b"WAREHOUSE / AI",self.get("/"))
        self.assertEqual(self.get("/speech.wav")[:4],b"RIFF")
if __name__=="__main__":unittest.main()
