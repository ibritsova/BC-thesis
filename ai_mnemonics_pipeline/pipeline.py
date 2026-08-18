import os
import csv
import json
import uuid
import random
import argparse
import base64
from dataclasses import dataclass
from typing import List, Optional, Tuple

import requests
import torch
from PIL import Image

import genanki
from sentence_transformers import SentenceTransformer, util as st_util
from transformers import CLIPProcessor, CLIPModel

@dataclass
class WordItem:
    word: str
    gloss: str
    cefr_level: str = ""

@dataclass
class CandidateMnemonic:
    strategy: str
    mnemonic_text: str
    image_prompt: str
    text_sim: float

@dataclass
class FinalCard:
    word: str
    gloss: str
    mnemonic_text: str
    strategy: str
    image_path: str
    clip_sim: float
    text_sim: float
    total_score: float
    human_score: Optional[int] = None
    mnemonic_backend: str = "template"
    rag_passed: Optional[bool] = None
    rag_reason: str = ""

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def load_dotenv_if_present() -> None:
    candidates = [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
    ]

    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
        return

def normalize_text(s: str) -> str:
    return " ".join((s or "").strip().split())

def read_dataset_csv(path: str) -> List[WordItem]:
    items: List[WordItem] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "word" not in reader.fieldnames or "gloss" not in reader.fieldnames:
            raise ValueError("CSV must contain word and gloss columns")
        for row in reader:
            w = normalize_text(row.get("word", ""))
            g = normalize_text(row.get("gloss", ""))
            c = normalize_text(row.get("cefr_level", ""))
            if not w or not g:
                continue
            items.append(WordItem(word=w, gloss=g, cefr_level=c))
    return items

def keyword_anchor(word: str) -> str:
    w = word.lower()
    vowels = "aeiouy"
    core = "".join([c for c in w if c.isalpha()])
    if not core:
        return word
    chunks = []
    cur = ""
    for c in core:
        if c in vowels:
            if cur:
                chunks.append(cur)
                cur = ""
        else:
            cur += c
            if len(cur) >= 3:
                chunks.append(cur)
                cur = ""
    if cur:
        chunks.append(cur)
    if not chunks:
        return core[:4]
    return max(chunks, key=len)

def make_text_candidates(word: str, gloss: str, n: int, seed: int) -> List[CandidateMnemonic]:
    rnd = random.Random(seed)
    w = normalize_text(word)
    g = normalize_text(gloss)
    anchor = keyword_anchor(w)

    templates = [
        (
            "keyword_method",
            f"Sound hook: the chunk '{anchor}' reminds you of '{w}'. Imagine a literal scene showing {g} with one exaggerated detail."
        ),
        (
            "mini_story",
            f"Mini-story: you see '{w}' as {g} in a short vivid scene where the main object does something unusual and memorable."
        ),
        (
            "definition_hook",
            f"Definition hook: '{w}' means {g}. Fix one bright visual detail that makes the meaning obvious instantly."
        ),
        (
            "contrast_hook",
            f"Contrast: when you see {g}, you recall '{w}' instantly because the scene is strange and clearly linked to the meaning."
        ),
        (
            "question_answer",
            f"Q&A: What is '{w}'? It is {g}. Imagine a clear visual example (no text in image)."
        ),
    ]

    rnd.shuffle(templates)
    chosen = templates[:max(2, min(n, len(templates)))]
    return [
        CandidateMnemonic(strategy=s, mnemonic_text=t, image_prompt="", text_sim=0.0)
        for s, t in chosen
    ]

def make_llm_candidates(api_key: str, word: str, gloss: str, n: int, interests: str = "") -> List[CandidateMnemonic]:
    strategies = [
        "keyword_method",
        "mini_story",
        "definition_hook",
        "contrast_hook",
        "question_answer",
    ]
    chosen = strategies[:max(2, min(n, len(strategies)))]
    strategy_list = "\n".join(f"- {s}" for s in chosen)

    system_prompt = (
        "You are a vocabulary learning expert who creates memorable mnemonics for language learners. "
        "For each word, generate short vivid mnemonics (2-3 sentences each) that use concrete imagery "
        "and help learners remember the meaning and form of the word using your own knowledge. "
        "Do NOT ask for or use any provided definition — rely solely on what you know about the word. "
        "Respond with a JSON array only — no prose, no markdown fences, no explanation."
    )
    interests_line = (
        f"The learner's personal interests: {interests.strip()}. "
        f"Where natural, connect each mnemonic to these interests.\n\n"
    ) if interests and interests.strip() else ""
    user_prompt = (
        f"Word: {normalize_text(word)}\n\n"
        f"{interests_line}"
        f"Generate one mnemonic (2-3 vivid sentences) for each of these strategies:\n"
        f"{strategy_list}\n\n"
        f'Return a JSON array: [{{"strategy": "<name>", "mnemonic_text": "<text>"}}, ...]'
    )

    try:
        from google import genai
    except ImportError:
        raise ImportError("Install the Google AI SDK: pip install google-genai")

    import time as _time
    try:
        client = genai.Client(api_key=api_key)
        from google.genai import types as _gtypes

        resp = None
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=user_prompt,
                    config=_gtypes.GenerateContentConfig(
                        system_instruction=system_prompt,
                        max_output_tokens=1024,
                        temperature=0.7,
                        thinking_config=_gtypes.ThinkingConfig(thinking_budget=0),
                    ),
                )
                break
            except Exception as e:
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    wait = 15 * (attempt + 1)
                    print(f"  [llm 503] retrying in {wait}s (attempt {attempt+1}/3)...")
                    _time.sleep(wait)
                else:
                    raise

        if resp is None or not resp.text:
            raise ValueError("empty response from Gemini after retries")

        raw = resp.text.strip()
        if raw.startswith("```"):
            raw = raw.split("```", 2)[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.rsplit("```", 1)[0]
        parsed = json.loads(raw.strip())
        candidates = [
            CandidateMnemonic(
                strategy=str(item.get("strategy", "llm")).strip(),
                mnemonic_text=str(item.get("mnemonic_text", "")).strip(),
                image_prompt="",
                text_sim=0.0,
            )
            for item in parsed
            if str(item.get("mnemonic_text", "")).strip()
        ]
        if candidates:
            return candidates
        print("  [llm fallback] parsed ok but got 0 candidates")
    except Exception as e:
        print(f"  [llm fallback] {type(e).__name__}: {e}")

    return make_text_candidates(word, gloss, n=n, seed=0)

def check_mnemonic_rag(api_key: str, word: str, gloss: str, mnemonic_text: str) -> Tuple[bool, str]:
    import time as _time
    try:
        from google import genai
        from google.genai import types as _gtypes
    except ImportError:
        return True, "skipped (google-genai not installed)"

    prompt = (
        f"Word: {normalize_text(word)}\n"
        f"Official definition: {normalize_text(gloss)}\n"
        f"Generated mnemonic: {normalize_text(mnemonic_text)}\n\n"
        f"Does the mnemonic accurately reflect the meaning of the word as given in the official definition? "
        f"Ignore creative style — focus only on factual accuracy. "
        f'Respond with JSON only: {{"result": "PASS" or "FAIL", "reason": "one sentence"}}'
    )

    try:
        client = genai.Client(api_key=api_key)
        from google.genai import types as _gtypes

        resp = None
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=_gtypes.GenerateContentConfig(
                        max_output_tokens=128,
                        temperature=0.0,
                        thinking_config=_gtypes.ThinkingConfig(thinking_budget=0),
                    ),
                )
                break
            except Exception as e:
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    _time.sleep(15)
                else:
                    raise

        if not resp or not resp.text:
            return True, "skipped (empty response)"

        raw = resp.text.strip()
        if raw.startswith("```"):
            raw = raw.split("```", 2)[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.rsplit("```", 1)[0]

        parsed = json.loads(raw.strip())
        passed = str(parsed.get("result", "PASS")).upper() == "PASS"
        reason = str(parsed.get("reason", ""))
        return passed, reason

    except Exception as e:
        return True, f"skipped ({type(e).__name__}: {e})"

def refine_prompt_with_vlm(api_key: str, image_path: str, word: str, mnemonic_text: str, style: str) -> Optional[str]:
    import base64, time as _time
    try:
        from google import genai
        from google.genai import types as _gtypes
    except ImportError:
        return None

    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        client = genai.Client(api_key=api_key)
        check_prompt = (
            f"This image was generated to illustrate the word '{word}' using this mnemonic idea:\n"
            f"\"{mnemonic_text}\"\n\n"
            f"1. In one sentence: what do you see in the image?\n"
            f"2. Which key visual elements from the mnemonic are MISSING?\n"
            f"3. Write an improved image generation prompt (1-2 sentences, no text/labels in image) "
            f"that fixes the missing elements. If nothing is missing, write null.\n\n"
            f"Respond with JSON only: "
            f'{{\"seen\": \"...\", \"missing\": [...], \"improved_prompt\": \"...\" or null}}'
        )

        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[
                        _gtypes.Part(inline_data=_gtypes.Blob(mime_type="image/png", data=img_b64)),
                        _gtypes.Part(text=check_prompt),
                    ],
                    config=_gtypes.GenerateContentConfig(
                        max_output_tokens=512,
                        temperature=0.3,
                        thinking_config=_gtypes.ThinkingConfig(thinking_budget=0),
                    ),
                )
                break
            except Exception as e:
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    _time.sleep(15)
                else:
                    raise

        if not resp.text:
            return None

        raw = resp.text.strip()
        if raw.startswith("```"):
            raw = raw.split("```", 2)[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.rsplit("```", 1)[0]

        parsed = json.loads(raw.strip())
        seen = parsed.get("seen", "")
        missing = parsed.get("missing", [])
        improved = parsed.get("improved_prompt")

        print(f"  [vlm] seen: {seen}")
        if missing:
            print(f"  [vlm] missing: {missing}")
        if improved and improved != "null":
            style_suffix = {"photo": " Realistic photo.", "illustration": " Clean educational illustration.", "comic": " Comic-style."}.get(style, " Clean educational illustration.")
            refined = (
                f"Illustrate the word '{word}'. "
                f"No text, no letters, no words, no labels anywhere in the image. "
                f"{improved}{style_suffix}"
            )
            print(f"  [vlm] refined prompt: {refined}")
            return refined

    except Exception as e:
        print(f"  [vlm error] {type(e).__name__}: {e}")

    return None

def build_image_prompt(word: str, gloss: str, mnemonic_text: str, style: str, interests: str = "") -> str:
    w = normalize_text(word)
    g = normalize_text(gloss)

    m = normalize_text(mnemonic_text)
    m_words = m.split()
    m_short = " ".join(m_words[:14])

    interests_part = f" Set the scene in a context related to: {interests.strip()}." if interests and interests.strip() else ""

    base = (
        f"No text, no letters, no words, no numbers, no signs, no labels, no captions, no writing of any kind anywhere in the image. "
        f"Pure visual scene only. "
        f"Illustrate the word '{w}': show a clear literal scene with objects and action.{interests_part} "
        f"The main subject must be '{w}' — keep focus on it. "
        f"Idea: {m_short}. "
        f"Do not include any written characters or typography anywhere in the image."
    )

    if style == "photo":
        return base + " Realistic smartphone photo."
    if style == "illustration":
        return base + " Clean educational illustration."
    if style == "comic":
        return base + " Comic-style single frame."
    return base + " Realistic smartphone photo, natural lighting, sharp focus, high detail."

def load_text_embedder(device: str) -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)

def score_text_candidates(embedder: SentenceTransformer, word: str, gloss: str, candidates: List[CandidateMnemonic]) -> List[CandidateMnemonic]:
    target = f"{normalize_text(word)}: {normalize_text(gloss)}"
    target_emb = embedder.encode([target], convert_to_tensor=True, normalize_embeddings=True)
    texts = [normalize_text(c.mnemonic_text) for c in candidates]
    cand_emb = embedder.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    sims = st_util.cos_sim(cand_emb, target_emb).squeeze(1)

    out: List[CandidateMnemonic] = []
    for c, s in zip(candidates, sims):
        out.append(
            CandidateMnemonic(
                strategy=c.strategy,
                mnemonic_text=c.mnemonic_text,
                image_prompt=c.image_prompt,
                text_sim=float(s.item()),
            )
        )
    out.sort(key=lambda x: x.text_sim, reverse=True)
    return out

def load_clip(device: str) -> Tuple[CLIPModel, CLIPProcessor]:
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return model, proc

@torch.inference_mode()
def clip_similarity(device: str, clip_model: CLIPModel, clip_proc: CLIPProcessor, word: str, gloss: str, image: Image.Image) -> float:
    text = f"{normalize_text(word)}. Meaning: {normalize_text(gloss)}"
    inputs = clip_proc(text=[text], images=[image], return_tensors="pt", padding=True).to(device)
    outputs = clip_model(**inputs)
    img_emb = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
    txt_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
    return float((img_emb * txt_emb).sum(dim=-1).item())

def generate_image_google(
    api_key: str,
    prompt: str,
    out_path: str,
    size: str,
    timeout: int,
) -> str:
    aspect_map = {
        "1024x1024": "1:1",
        "1024x1536": "2:3",
        "1536x1024": "3:2",
    }
    aspect_ratio = aspect_map.get(size, "1:1")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"imagen-4.0-generate-001:predict?key={api_key}"
    )
    payload = {
        "instances": [{"prompt": prompt}],
        "parameters": {"sampleCount": 1, "aspectRatio": aspect_ratio},
    }

    response = requests.post(url, json=payload, timeout=timeout)
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = response.text.strip()
        raise RuntimeError(f"Google Imagen API request failed: {detail}") from exc

    body = response.json()
    predictions = body.get("predictions") or []
    if not predictions:
        raise ValueError("Google Imagen API returned no predictions")

    b64_data = predictions[0].get("bytesBase64Encoded")
    if not b64_data:
        raise ValueError("Google Imagen API response did not include bytesBase64Encoded")

    img_bytes = base64.b64decode(b64_data)
    with open(out_path, "wb") as f:
        f.write(img_bytes)
    return out_path

def total_score(text_sim: float, clip_sim: float, w_text: float, w_clip: float) -> float:
    return w_text * text_sim + w_clip * clip_sim

def interactive_human_review(card: FinalCard) -> FinalCard:
    print("\n--- Review ---")
    print("Word:", card.word)
    print("Gloss:", card.gloss)
    print("Mnemonic:", card.mnemonic_text)
    print("Strategy:", card.strategy)
    print("Image:", card.image_path)
    print(f"TextSim: {card.text_sim:.4f}  CLIPSim: {card.clip_sim:.4f}  Score: {card.total_score:.4f}")
    while True:
        s = input("Human score 1..5 (Enter to skip): ").strip()
        if s == "":
            return FinalCard(**{**card.__dict__, "human_score": None})
        if s.isdigit():
            v = int(s)
            if 1 <= v <= 5:
                return FinalCard(**{**card.__dict__, "human_score": v})

def build_anki_deck(cards: List[FinalCard], deck_name: str, deck_id: int, out_apkg: str) -> str:
    model_id = 1607392319
    model = genanki.Model(
        model_id,
        "Mnemonic+Image Model",
        fields=[{"name": "Word"}, {"name": "Gloss"}, {"name": "Mnemonic"}, {"name": "Image"}, {"name": "Meta"}],
        templates=[
            {
                "name": "Card 1",
                "qfmt": """
                <div style="font-family: Arial; font-size: 28px; font-weight: 700; margin-bottom: 12px;">
                  {{Word}}
                </div>
                <div style="margin-top: 10px;">
                  {{Image}}
                </div>
                """,
                "afmt": """
                {{FrontSide}}
                <hr>
                <div style="font-family: Arial; font-size: 18px; line-height: 1.35;">
                  <div style="margin-bottom: 10px;"><b>Meaning:</b> {{Gloss}}</div>
                  <div style="margin-bottom: 10px;"><b>Mnemonic:</b> {{Mnemonic}}</div>
                  <div style="opacity: .75; font-size: 14px;">{{Meta}}</div>
                </div>
                """,
            }
        ],
        css="""
        .card { background: #ffffff; color: #111111; }
        img { max-width: 100%; height: auto; border-radius: 14px; }
        """,
    )

    deck = genanki.Deck(deck_id, deck_name)
    media_files: List[str] = []

    for c in cards:
        img_name = os.path.basename(c.image_path)
        if os.path.exists(c.image_path):
            media_files.append(c.image_path)

        meta = {
            "strategy": c.strategy,
            "mnemonic_backend": c.mnemonic_backend,
            "text_sim": c.text_sim,
            "clip_sim": c.clip_sim,
            "total_score": c.total_score,
            "human_score": c.human_score,
        }

        note = genanki.Note(
            model=model,
            fields=[
                c.word,
                c.gloss,
                c.mnemonic_text,
                f'<img src="{img_name}">' if os.path.exists(c.image_path) else "",
                json.dumps(meta, ensure_ascii=False),
            ],
        )
        deck.add_note(note)

    pkg = genanki.Package(deck)
    pkg.media_files = media_files
    pkg.write_to_file(out_apkg)
    return out_apkg

def run_pipeline(
    dataset_csv: str,
    out_dir: str,
    deck_name: str,
    deck_id: int,
    image_style: str,
    overgen: int,
    retries: int,
    clip_threshold: float,
    w_text: float,
    w_clip: float,
    review: bool,
    limit: Optional[int],
    seed: int,
    skip_image: bool,
    image_size: str,
    image_timeout: int,
    mnemonic_backend: str = "template",
    cefr_levels: Optional[List[str]] = None,
    limit_per_level: Optional[int] = None,
    min_clip: Optional[float] = None,
    interests: str = "",
) -> str:
    ensure_dir(out_dir)
    images_dir = os.path.join(out_dir, "images")
    ensure_dir(images_dir)
    results_path = os.path.join(out_dir, "results.jsonl")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not skip_image and not google_api_key:
        raise ValueError("GOOGLE_API_KEY is required for image generation")

    llm_api_key = None
    if mnemonic_backend == "llm":
        gemini_api_key = os.getenv("GEMINI_API_KEY") or google_api_key
        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when --mnemonic_backend llm is used. "
                             "Get a free key at aistudio.google.com")
        llm_api_key = gemini_api_key
        print("[mnemonic backend] LLM (gemini-2.5-flash)")

    embedder = load_text_embedder(device=device)
    clip_model, clip_proc = load_clip(device=device)

    items = read_dataset_csv(dataset_csv)
    if cefr_levels:
        allowed = {l.strip().upper() for l in cefr_levels}
        items = [it for it in items if it.cefr_level.upper() in allowed]
        print(f"[cefr filter] levels={sorted(allowed)}  words={len(items)}")
    if limit_per_level is not None:
        counts: dict = {}
        filtered: List[WordItem] = []
        for it in items:
            lvl = it.cefr_level.upper()
            if counts.get(lvl, 0) < limit_per_level:
                filtered.append(it)
                counts[lvl] = counts.get(lvl, 0) + 1
        items = filtered
        print(f"[limit_per_level] {limit_per_level} per level  words={len(items)}")
    if limit is not None:
        items = items[:limit]

    final_cards: List[FinalCard] = []

    with open(results_path, "w", encoding="utf-8") as rf:
        for idx, it in enumerate(items):
            item_seed = seed + idx * 997

            if mnemonic_backend == "llm" and llm_api_key is not None:
                if idx > 0:
                    import time; time.sleep(7)
                raw_candidates = make_llm_candidates(llm_api_key, it.word, it.gloss, n=overgen, interests=interests)
            else:
                raw_candidates = make_text_candidates(it.word, it.gloss, n=overgen, seed=item_seed)
            scored = score_text_candidates(embedder, it.word, it.gloss, raw_candidates)

            rag_passed: Optional[bool] = None
            rag_reason: str = ""
            if mnemonic_backend == "llm" and llm_api_key is not None:
                import time as _t
                _t.sleep(5)
                best_text = scored[0]
                for candidate in scored:
                    passed, reason = check_mnemonic_rag(llm_api_key, it.word, it.gloss, candidate.mnemonic_text)
                    print(f"  [rag] {'PASS' if passed else 'FAIL'} — {reason}")
                    if passed:
                        best_text = candidate
                        rag_passed = True
                        rag_reason = reason
                        break
                else:
                    best_text = scored[0]
                    rag_passed = False
                    rag_reason = reason
                    print(f"  [rag] all candidates failed — using best text_sim anyway")
            else:
                best_text = scored[0]

            best_card: Optional[FinalCard] = None
            all_img_paths: List[str] = []
            current_prompt: Optional[str] = None

            for attempt in range(max(1, retries)):
                if current_prompt is None:
                    current_prompt = build_image_prompt(it.word, it.gloss, best_text.mnemonic_text, style=image_style, interests=interests)
                file_tag = uuid.uuid4().hex[:10]
                img_path = os.path.join(images_dir, f"{idx:05d}_{file_tag}.png")
                all_img_paths.append(img_path)

                print(f"  [prompt] {current_prompt}")
                if skip_image:
                    Image.new("RGB", (512, 512), color=(240, 240, 240)).save(img_path)
                else:
                    assert google_api_key is not None
                    try:
                        generate_image_google(
                            api_key=google_api_key,
                            prompt=current_prompt,
                            out_path=img_path,
                            size=image_size,
                            timeout=image_timeout,
                        )
                    except (ValueError, RuntimeError) as e:
                        print(f"  [image skip] {e}")
                        Image.new("RGB", (512, 512), color=(200, 200, 200)).save(img_path)

                img = Image.open(img_path).convert("RGB")
                cs = clip_similarity(device, clip_model, clip_proc, it.word, it.gloss, img)

                ts = best_text.text_sim
                score = total_score(ts, cs, w_text=w_text, w_clip=w_clip)

                card = FinalCard(
                    word=it.word,
                    gloss=it.gloss,
                    mnemonic_text=best_text.mnemonic_text,
                    strategy=best_text.strategy,
                    image_path=img_path,
                    clip_sim=cs,
                    text_sim=ts,
                    total_score=score,
                    human_score=None,
                    mnemonic_backend=mnemonic_backend,
                    rag_passed=rag_passed,
                    rag_reason=rag_reason,
                )

                if best_card is None or card.total_score > best_card.total_score:
                    best_card = card

                if cs >= clip_threshold:
                    break

                has_next = attempt + 1 < max(1, retries)
                if not skip_image and has_next and llm_api_key is not None:
                    refined = refine_prompt_with_vlm(llm_api_key, img_path, it.word, best_text.mnemonic_text, image_style)
                    if refined:
                        current_prompt = refined

            for p in all_img_paths:
                if best_card is not None and p != best_card.image_path and os.path.exists(p):
                    os.remove(p)

            if best_card is None:
                continue

            if not skip_image and min_clip is not None and best_card.clip_sim < min_clip:
                print(f"  [min_clip] clip_sim={best_card.clip_sim:.3f} < {min_clip} — replacing with placeholder")
                placeholder_path = best_card.image_path
                Image.new("RGB", (512, 512), color=(200, 200, 200)).save(placeholder_path)
                best_card = FinalCard(
                    word=best_card.word,
                    gloss=best_card.gloss,
                    mnemonic_text=best_card.mnemonic_text,
                    strategy=best_card.strategy,
                    image_path=placeholder_path,
                    clip_sim=0.0,
                    text_sim=best_card.text_sim,
                    total_score=total_score(best_card.text_sim, 0.0, w_text=w_text, w_clip=w_clip),
                    human_score=None,
                    mnemonic_backend=best_card.mnemonic_backend,
                )

            if review:
                best_card = interactive_human_review(best_card)

            rf.write(json.dumps(best_card.__dict__, ensure_ascii=False) + "\n")
            rf.flush()
            final_cards.append(best_card)

            print(f"{idx+1}/{len(items)}  {it.word}  text_sim={best_card.text_sim:.3f}  clip_sim={best_card.clip_sim:.3f}  score={best_card.total_score:.3f}")

    apkg_path = os.path.join(out_dir, "anki_deck.apkg")
    build_anki_deck(final_cards, deck_name=deck_name, deck_id=deck_id, out_apkg=apkg_path)
    return apkg_path

def main() -> None:
    load_dotenv_if_present()
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="out_mnemonics")
    p.add_argument("--deck_name", default="AI Mnemonics Deck")
    p.add_argument("--deck_id", type=int, default=2059400110)
    p.add_argument("--image_style", choices=["photo", "illustration", "comic"], default="illustration")
    p.add_argument("--overgen", type=int, default=5)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--clip_threshold", type=float, default=0.24)
    p.add_argument("--w_text", type=float, default=0.45)
    p.add_argument("--w_clip", type=float, default=0.55)
    p.add_argument("--review", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_image", action="store_true")
    p.add_argument("--image_size", choices=["1024x1024", "1024x1536", "1536x1024"], default="1024x1024")
    p.add_argument("--image_timeout", type=int, default=120)
    p.add_argument("--mnemonic_backend", choices=["template", "llm"], default="template",
                   help="template: hardcoded f-string mnemonics; llm: Gemini-generated mnemonics")
    p.add_argument("--cefr_level", default=None,
                   help="Comma-separated CEFR levels to process, e.g. A1,B2 (default: all levels)")
    p.add_argument("--limit_per_level", type=int, default=None,
                   help="Max words to process per CEFR level (default: no limit)")
    p.add_argument("--min_clip", type=float, default=0.15,
                   help="Minimum clip_sim to keep image; below this threshold image is replaced with placeholder (default: 0.15)")
    p.add_argument("--interests", type=str, default="",
                   help="Learner's personal interests to personalize mnemonics and images (e.g. 'hiking, anime, cooking')")
    args = p.parse_args()

    apkg = run_pipeline(
        dataset_csv=args.dataset,
        out_dir=args.out,
        deck_name=args.deck_name,
        deck_id=args.deck_id,
        image_style=args.image_style,
        overgen=args.overgen,
        retries=args.retries,
        clip_threshold=args.clip_threshold,
        w_text=args.w_text,
        w_clip=args.w_clip,
        review=args.review,
        limit=args.limit,
        seed=args.seed,
        skip_image=args.skip_image,
        image_size=args.image_size,
        image_timeout=args.image_timeout,
        mnemonic_backend=args.mnemonic_backend,
        cefr_levels=args.cefr_level.split(",") if args.cefr_level else None,
        limit_per_level=args.limit_per_level,
        min_clip=args.min_clip,
        interests=args.interests,
    )

    print("\nDone. Anki deck saved to:", apkg)

if __name__ == "__main__":
    main()

