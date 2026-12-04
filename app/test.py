import json
import urllib.request

prompt = (
    "SKF bearings are mechanical components used to reduce friction "
    "between rotating parts. Their designations contain information "
    "about dimensions, internal clearance, seals and bore types. "
    * 30
) + "\nQuestion: What information can SKF bearing designations contain?"

payload = {
    "model": "qwen3:4b-instruct",
    "prompt": prompt,
    "stream": False,
    "keep_alive": "5m",
    "options": {
        "temperature": 0,
        "num_ctx": 4096,
        "num_predict": 50,
        "num_thread": 8
    }
}

req = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)

with urllib.request.urlopen(req, timeout=600) as r:
    d = json.load(r)

for key in ("load_duration", "prompt_eval_duration", "eval_duration"):
    print(f"{key}: {d.get(key, 0) / 1e9:.2f}s")

print("Input tokens:", d.get("prompt_eval_count"))
print("Output tokens:", d.get("eval_count"))
print("Answer:", d.get("response"))
