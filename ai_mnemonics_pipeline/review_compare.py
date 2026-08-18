import json
import random
import argparse

def load_results(path: str) -> dict:
    records = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            records[r["word"]] = r
    return records

def get_score(prompt: str):
    while True:
        s = input(prompt).strip()
        if s == "":
            return None
        if s.isdigit() and 1 <= int(s) <= 5:
            return int(s)
        print("  Enter a number from 1 to 5, or press Enter to skip.")

def run(path_template: str, path_llm: str, out_path: str, limit: int, seed: int) -> None:
    rng = random.Random(seed)

    records_t = load_results(path_template)
    records_l = load_results(path_llm)

    common = sorted(set(records_t) & set(records_l))
    if limit:
        common = common[:limit]

    total = len(common)
    print(f"\nWords to review: {total}")
    print("For each word you will see two mnemonics in random order.")
    print("Rate each one from 1 (poor) to 5 (excellent). Press Enter to skip.\n")

    results = []

    for i, word in enumerate(common, 1):
        rt = records_t[word]
        rl = records_l[word]

        if rng.random() < 0.5:
            first, second = rt, rl
            first_key, second_key = "template", "llm"
        else:
            first, second = rl, rt
            first_key, second_key = "llm", "template"

        print(f"\n{'='*62}")
        print(f"[{i}/{total}]  Word:    {word}")
        print(f"         Meaning: {rt['gloss']}")
        print(f"\n  Mnemonic 1  (strategy: {first['strategy']}):")
        print(f"  {first['mnemonic_text']}")
        print(f"\n  Mnemonic 2  (strategy: {second['strategy']}):")
        print(f"  {second['mnemonic_text']}")
        print()

        score1 = get_score("  Score for Mnemonic 1 (1–5, Enter to skip): ")
        score2 = get_score("  Score for Mnemonic 2 (1–5, Enter to skip): ")

        score_template = score1 if first_key == "template" else score2
        score_llm      = score1 if first_key == "llm"      else score2

        results.append({
            "word": word,
            "gloss": rt["gloss"],
            "template": {
                "mnemonic_text": rt["mnemonic_text"],
                "strategy":      rt["strategy"],
                "text_sim":      rt.get("text_sim", 0),
                "clip_sim":      rt.get("clip_sim", 0),
                "total_score":   rt.get("total_score", 0),
                "human_score":   score_template,
            },
            "llm": {
                "mnemonic_text": rl["mnemonic_text"],
                "strategy":      rl["strategy"],
                "text_sim":      rl.get("text_sim", 0),
                "clip_sim":      rl.get("clip_sim", 0),
                "total_score":   rl.get("total_score", 0),
                "human_score":   score_llm,
            },
        })

        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nDone. {len(results)} comparisons saved to: {out_path}")
    _print_summary(results)

def _print_summary(results: list) -> None:
    t_scores = [r["template"]["human_score"] for r in results if r["template"]["human_score"] is not None]
    l_scores = [r["llm"]["human_score"]      for r in results if r["llm"]["human_score"]      is not None]

    def avg(lst):
        return sum(lst) / len(lst) if lst else float("nan")

    print("\n--- Quick summary ---")
    print(f"  template  human_score avg: {avg(t_scores):.2f}  (n={len(t_scores)})")
    print(f"  llm       human_score avg: {avg(l_scores):.2f}  (n={len(l_scores)})")

    t_text = [r["template"]["text_sim"] for r in results]
    l_text = [r["llm"]["text_sim"]      for r in results]
    print(f"  template  text_sim    avg: {avg(t_text):.4f}")
    print(f"  llm       text_sim    avg: {avg(l_text):.4f}")

def main() -> None:
    p = argparse.ArgumentParser(description="Blinded mnemonic comparison reviewer")
    p.add_argument("--template", required=True, help="Path to template results.jsonl")
    p.add_argument("--llm",      required=True, help="Path to LLM results.jsonl")
    p.add_argument("--out",      default="comparison.jsonl", help="Output file (default: comparison.jsonl)")
    p.add_argument("--limit",    type=int, default=0, help="Review only the first N matched words (0 = all)")
    p.add_argument("--seed",     type=int, default=42, help="Random seed for display order (default: 42)")
    args = p.parse_args()

    run(
        path_template=args.template,
        path_llm=args.llm,
        out_path=args.out,
        limit=args.limit,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
