import json, sys, time, urllib.request
U="http://127.0.0.1:8090/v1/chat/completions"
def chat(msgs, max_tokens=1024, **kw):
    body={"model":"mistral-5-nano","messages":msgs,"max_tokens":max_tokens,"temperature":1.0,"top_p":1.0,"min_p":0.005}
    body.update(kw)
    r=urllib.request.Request(U,data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+__import__("os").environ["VLLM_API_KEY"]})
    t=time.time(); j=json.load(urllib.request.urlopen(r,timeout=1800)); return j, time.time()-t
def show(name, j, dt):
    m=j["choices"][0]["message"]
    print(f"=== {name} ({dt:.1f}s, usage={j['usage']}) finish={j['choices'][0]['finish_reason']}")
    rc=m.get("reasoning_content") or m.get("reasoning")
    if rc: print("  [reasoning]", rc[:400].replace("\n"," "), "..." if len(rc)>400 else "")
    print("  [content]", (m.get("content") or "")[:1200])
    if m.get("tool_calls"): print("  [tool_calls]", json.dumps(m["tool_calls"]))
which = sys.argv[1:] or ["basic","needle","tool"]
if "basic" in which:
    for name,p in [("capital","What is the capital of France? Answer in one word."),
                   ("arith","A baker has 23 apples. She uses 8 to make a pie and then buys 3 times as many apples as she has left. How many apples does she have now?"),
                   ("code","Write a Python function that reverses a string."),
                   ("fr","Quelle est la capitale de l'Italie ? Réponds en une phrase en français."),
                   ("fr2","Explique en deux phrases pourquoi le ciel est bleu.")]:
        j,dt=chat([{"role":"user","content":p}], reasoning_effort="low"); show(name,j,dt)
if "needle" in which:
    import random; random.seed(1)
    words="the quick brown fox jumps over lazy dog while river stones whisper under ancient bridges and quiet lanterns glow".split()
    filler=lambda n: " ".join(random.choice(words) for _ in range(n))
    sents=[filler(12)+"." for _ in range(560)]
    sents.insert(280,"Important: the secret launch code for Project Heron is 7341-ZEBRA-82.")
    doc=" ".join(sents)
    j,dt=chat([{"role":"user","content":doc+"\n\nQuestion: What is the secret launch code for Project Heron? Reply with just the code."}], reasoning_effort="low"); show("needle",j,dt)
if "tool" in which:
    tools=[{"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}]
    j,dt=chat([{"role":"user","content":"What's the weather in Lyon right now, in celsius?"}], tools=tools, tool_choice="auto", reasoning_effort="low"); show("tool",j,dt)
