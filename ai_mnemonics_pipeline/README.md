# AI Mnemonics Pipeline

Generates mnemonic flashcards for English vocabulary learning. For each word it writes a mnemonic story, creates an illustration, scores the result, and exports an Anki deck.

> ⚠️ Image generation costs ~$0.02 per word (Google Imagen). Use `--limit 5` while testing.

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
pip install flask            # only needed for the web UI
```
---

## Running

**Web UI** (easiest) — pick word counts per CEFR level, choose a backend, optionally add learner interests:

```bash
python app.py
# open http://localhost:5000
```

**Command line:**

```bash
# template mnemonics, 5 words to test
python pipeline.py --dataset data/dataset.csv --mnemonic_backend template --limit 5 --out out_template

# LLM mnemonics via Gemini
python pipeline.py --dataset data/dataset.csv --mnemonic_backend llm --limit 5 --out out_llm

# personalised LLM mnemonics
python pipeline.py --dataset data/dataset.csv --mnemonic_backend llm \
  --interests "Harry Potter, video games" --limit 5 --out out_personalized

# filter by CEFR level
python pipeline.py --dataset data/dataset.csv --mnemonic_backend llm \
  --cefr_level B1 --limit 5 --out out_b1

# skip images (free, much faster)
python pipeline.py --dataset data/dataset.csv --mnemonic_backend llm \
  --skip_image --out out_text_only

# full run without limit — costs $0.02 per word
python pipeline.py --dataset data/dataset.csv --mnemonic_backend llm --out out_llm_full
```

Key arguments: `--cefr_level` (e.g. `B1` or `B2,C1`), `--limit_per_level`, `--image_style` (`illustration` / `photo` / `comic`), `--skip_image`, `--min_clip` (images below this CLIP score get replaced with a placeholder, default 0.15).

---

## Dataset format

Plain UTF-8 CSV, only `word` and `gloss` are required:

```
word,gloss,cefr_level,concreteness
apple,"a round fruit with red, green, or yellow skin",A1,concrete
cynicism,a belief that people are motivated purely by self-interest,B2,abstract
```

---

## Experiment (human_test.html)

Self-contained browser experiment for the thesis. Open directly in a browser, no server needed. Uses a Latin square design (12 participants, 3 conditions — baseline, template mnemonic, LLM mnemonic) across 30 words at B1/B2/C1 level.
