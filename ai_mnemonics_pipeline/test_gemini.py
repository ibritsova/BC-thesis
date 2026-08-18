import os
import sys


def load_env():
    for path in [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
    ]:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        return


load_env()

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("ERROR: no GEMINI_API_KEY or GOOGLE_API_KEY found in .env")
    sys.exit(1)

print(f"Key: {api_key[:8]}...{api_key[-4:]}\n")

try:
    from google import genai
except ImportError:
    print("ERROR: google-genai not installed. Run: pip install google-genai")
    sys.exit(1)

print("SDK imported ok")
client = genai.Client(api_key=api_key)

print("\nListing available models that support generateContent...")
try:
    models = [m for m in client.models.list() if "generateContent" in (m.supported_actions or [])]
    if models:
        for m in models:
            print(f"  {m.name}")
    else:
        print("  (no models found)")
except Exception as e:
    print(f"  ListModels failed: {e}")

from google.genai import types as _gtypes

print("\nSending test request with gemini-2.5-flash")
try:
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents='Return this JSON exactly: [{"strategy": "test", "mnemonic_text": "hello world"}]',
        config=_gtypes.GenerateContentConfig(
            system_instruction="Respond with JSON only.",
            max_output_tokens=256,
            temperature=0.0,
            thinking_config=_gtypes.ThinkingConfig(thinking_budget=0),
        ),
    )
    import json
    raw = response.text.strip()
    print("resp.text:", repr(raw[:120]))
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.rsplit("```", 1)[0]
    parsed = json.loads(raw.strip())
    print("SUCCESS: parsed", parsed)
except Exception as e:
    print(f"ERROR: {type(e).__name__}: {e}")
