import json, time, urllib.request, sys
U="http://127.0.0.1:8090/v1/completions"
n=int(sys.argv[1]) if len(sys.argv)>1 else 512
prompt="Write a long, detailed essay about the history of the Roman Empire, from its founding to the fall of Constantinople."
def run(maxt):
    body={"model":"mistral-5-nano","prompt":prompt,"max_tokens":maxt,"temperature":0,"ignore_eos":True}
    r=urllib.request.Request(U,data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+__import__("os").environ["VLLM_API_KEY"]})
    t=time.time(); j=json.load(urllib.request.urlopen(r,timeout=1800)); return time.time()-t, j
run(16)
t1,_=run(1)          # ~TTFT
tn,j=run(n)
print(f"{n} tokens in {tn:.2f}s; TTFT~{t1:.3f}s; decode {(n-1)/(tn-t1):.1f} tok/s")
print(j["choices"][0]["text"][:300].replace("\n"," "))
