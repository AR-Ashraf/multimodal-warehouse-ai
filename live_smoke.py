"""Optional reproducible three-model smoke test with a small text-model comparator.
Run after installing requirements, downloading checkpoints and supplying a test image.
This is a smoke test, not a held-out accuracy experiment.
"""
import argparse, json,time, re, pathlib
from dataclasses import asdict
from warehouse import Observation,triage
from adapters import vision
LABELS={"A":"person_in_zone","B":"obstruction","C":"spill","D":"none","E":"unknown"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--image",required=True)
    p.add_argument("--weights",required=True)
    p.add_argument("--audio",default=str(pathlib.Path(__file__).with_name("speech_fixture.wav")))
    p.add_argument("--text-model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--output",default="live_results.json")
    a=p.parse_args()
    import torch
    from faster_whisper import WhisperModel
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(4)
    report={}
    start=time.perf_counter()
    visual=vision(a.image,[0,0,1,1],a.weights)
    report["vision"]={"observation":asdict(visual),"seconds":time.perf_counter()-start}
    print("VISION",report["vision"],flush=True)
    start=time.perf_counter()
    speech=WhisperModel("tiny.en",device="cpu",compute_type="int8",local_files_only=True)
    import wave,numpy as np
    with wave.open(a.audio,"rb") as f:
        if f.getframerate()!=16000 or f.getnchannels()!=1 or f.getsampwidth()!=2: raise ValueError("Use 16 kHz mono PCM WAV")
        waveform=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("float32")/32768
    segments,_=speech.transcribe(waveform,beam_size=1,language="en")
    transcript=" ".join(s.text.strip() for s in segments).strip()
    report["audio"]={"transcript":transcript,"seconds":time.perf_counter()-start,"reference":"A person is standing inside the marked zone."}
    print("AUDIO",report["audio"],flush=True)
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(a.text_model,local_files_only=True)
    lm=AutoModelForCausalLM.from_pretrained(a.text_model,local_files_only=True,torch_dtype=torch.float32).eval()
    report["text_model_load_s"]=time.perf_counter()-start
    def classify(text,source):
        prompt=("Select the correct incident category. Answer with one letter. "
                "A person in restricted zone; B blocked aisle; C spill; D no incident; E unknown.\n"
                "Report: The aisle is blocked. Answer: B\n"
                "Report: There is liquid on the floor. Answer: C\n"
                "Report: Someone is standing inside the marked zone. Answer: A\n"
                "Report: No incident was reported. Answer: D\n"
                "Report: "+text+"\nAnswer:")
        ids=tok(prompt,return_tensors="pt")
        # Choose among fixed candidate completions, with a model-derived score.
        with torch.no_grad():
            logits=lm(**ids).logits[0,-1]
        scores={k:float(logits[tok.encode(" "+k,add_special_tokens=False)[-1]]) for k in LABELS}
        choice=max(scores,key=scores.get)
        return Observation(source,LABELS[choice],None,text[:500]),scores
    start=time.perf_counter()
    audio_obs,a_scores=classify(transcript,"audio")
    text_obs,t_scores=classify("A person is standing inside the marked zone.","text")
    report["language_classification"]={"audio":asdict(audio_obs),"text":asdict(text_obs),
          "audio_scores":a_scores,"text_scores":t_scores,"seconds":time.perf_counter()-start}
    def propose(obs,status):
        # Constrained choice for the action; deterministic schema wraps the selected action.
        prompt=("Choose an action letter for warehouse incident review. "
                "A inspect_zone; B notify_supervisor; C request_closure; D record_incident.\n"
                "Status: "+status+"\nObservations: "+json.dumps(obs)+"\nAnswer:")
        ids=tok(prompt,return_tensors="pt")
        with torch.no_grad(): logits=lm(**ids).logits[0,-1]
        actions={"A":"inspect_zone","B":"notify_supervisor","C":"request_closure","D":"record_incident"}
        scores={k:float(logits[tok.encode(" "+k,add_special_tokens=False)[-1]]) for k in actions}
        action=actions[max(scores,key=scores.get)]
        return {"action":action,"evidence":list(range(len(obs))),"summary":"Model-selected review action; verify observations."}
    result,ms=triage([visual,audio_obs,text_obs],propose)
    report["workflow"]={"record":result,"milliseconds":ms}
    pathlib.Path(a.output).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
