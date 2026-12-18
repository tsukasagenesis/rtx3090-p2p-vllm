# Draws a known text + shapes into a PNG and asks the model to read it (checks the vision path end to end).
import base64, io, json, os, time, urllib.request
from PIL import Image, ImageDraw, ImageFont
img = Image.new("RGB", (640, 360), "white"); d = ImageDraw.Draw(img)
try: f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
except Exception: f = ImageFont.load_default()
d.text((40, 40), "HERON 4721", fill="black", font=f)
d.ellipse((60, 170, 220, 330), fill="red"); d.rectangle((380, 170, 560, 330), fill="blue")
b = io.BytesIO(); img.save(b, "PNG"); url = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
body = {"model": "mistral-5-nano", "temperature": 0, "max_tokens": 300, "reasoning_effort": "low",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What text is written in this image, and what colored shapes do you see? Answer in one short sentence."},
            {"type": "image_url", "image_url": {"url": url}}]}]}
r = urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions", data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]})
t = time.time(); j = json.load(urllib.request.urlopen(r, timeout=300))
a = j["choices"][0]["message"]["content"]; print(f"{time.time()-t:.1f}s:", a.strip()[:200])
print("text ok:", "4721" in a, "| red:", "red" in a.lower(), "| blue:", "blue" in a.lower())
