import os
import csv
import json
import uuid
import random
import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from PIL import Image

import genanki
from sentence_transformers import SentenceTransformer, util as st_util
from transformers import CLIPProcessor, CLIPModel
from diffusers import StableDiffusionPipeline


@dataclass
class WordItem:
    word: str
    gloss: str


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
    human_score: Optional[int]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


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
            if not w or not g:
                continue
            items.append(WordItem(word=w, gloss=g))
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
        ("keyword_method",
         f"Sound hook: '{anchor}' reminds you of '{w}'. Imagine a literal scene showing {g}."),
        ("mini_story",
         f"Mini-story: you see '{w}' as {g} in a short vivid scene."),
        ("definition_hook",
         f"Definition hook: '{w}' means {g}. Fix one bright visual detail."),
        ("contrast_hook",
         f"Contrast: when you see {g}, you recall '{w}' instantly."),
        ("question_answer",
         f"What is '{w}'? It is {g}. Imagine a clear visual example.")
    ]

    rnd.shuffle(templates)
    chosen = templates[:max(2, min(n, len(templates)))]

    return [
        CandidateMnemonic(strategy=s, mnemonic_text=t, image_prompt="", text_sim=0.0)
        for s, t in chosen
    ]


def build_image_prompt(word: str, gloss: str, mnemonic_text: str) -> str:
    return (
        f"Create a clear literal visual scene for the word '{word}', meaning: {gloss}. "
        f"No text in the image. Make it concrete and memorable. "
        f"Idea: {mnemonic_text}"
    )


def load_text_embedder(device: str) -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)


def score_text_candidates(embedder, word, gloss, candidates):
    target = f"{word}: {gloss}"
    target_emb = embedder.encode([target], convert_to_tensor=True, normalize_embeddings=True)

    texts = [c.mnemonic_text for c in candidates]
    cand_emb = embedder.encode(texts, convert_to_tensor=True, normalize_embeddings=True)

    sims = st_util.cos_sim(cand_emb, target_emb).squeeze(1)

    out = []
    for c, s in zip(candidates, sims):
        out.append(
            CandidateMnemonic(
                strategy=c.strategy,
                mnemonic_text=c.mnemonic_text,
                image_prompt="",
                text_sim=float(s.item()),
            )
        )

    out.sort(key=lambda x: x.text_sim, reverse=True)
    return out


def build_anki_deck(cards, out_apkg):
    model = genanki.Model(
        1607392319,
        "Mnemonic Model",
        fields=[
            {"name": "Word"},
            {"name": "Gloss"},
            {"name": "Mnemonic"},
        ],
        templates=[
            {
                "name": "Card 1",
                "qfmt": "{{Word}}",
                "afmt": "{{FrontSide}}<hr>{{Gloss}}<br><br>{{Mnemonic}}",
            }
        ],
    )

    deck = genanki.Deck(2059400110, "AI Mnemonics Deck")

    for c in cards:
        note = genanki.Note(
            model=model,
            fields=[c.word, c.gloss, c.mnemonic_text],
        )
        deck.add_note(note)

    pkg = genanki.Package(deck)
    pkg.write_to_file(out_apkg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    embedder = load_text_embedder(device)

    items = read_dataset_csv(args.dataset)
    if args.limit:
        items = items[:args.limit]

    final_cards = []

    for idx, it in enumerate(items):
        raw_candidates = make_text_candidates(it.word, it.gloss, n=3, seed=42 + idx)
        scored = score_text_candidates(embedder, it.word, it.gloss, raw_candidates)
        best = scored[0]

        final_cards.append(
            FinalCard(
                word=it.word,
                gloss=it.gloss,
                mnemonic_text=best.mnemonic_text,
                strategy=best.strategy,
                image_path="",
                clip_sim=0.0,
                text_sim=best.text_sim,
                total_score=best.text_sim,
                human_score=None,
            )
        )

        print(f"{it.word} -> best text_sim: {best.text_sim:.4f}")

    build_anki_deck(final_cards, "anki_deck.apkg")
    print("Done. anki_deck.apkg created.")


if __name__ == "__main__":
    main()
