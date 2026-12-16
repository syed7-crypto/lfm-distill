import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
EVAL_RATIO = 0.10

SYSTEM_PROMPT = (
    "You are a concise, precise local coding agent. "
    "Respond ONLY with a valid JSON object containing two keys: "
    '"thought" (brief reasoning) and "tool_call" (with "name" and "arguments"). '
    "Available tools: read_file, search_code, edit_file, run_tests. "
    "Do not include markdown fences or extra text."
)


def main() -> None:
    src = Path("dataset.jsonl")
    rows = [
        json.loads(line)
        for line in src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rng = random.Random(SEED)
    by_tool: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_tool[row["tool_call"]["name"]].append(row)

    train_rows: list[dict] = []
    eval_rows: list[dict] = []

    for tool, group in sorted(by_tool.items()):
        rng.shuffle(group)
        n_eval = max(1, round(len(group) * EVAL_RATIO))
        eval_rows.extend(group[:n_eval])
        train_rows.extend(group[n_eval:])

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)

    train_chat = [
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": r["prompt"]},
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"thought": r["thought"], "tool_call": r["tool_call"]},
                        ensure_ascii=False,
                    ),
                },
            ]
        }
        for r in train_rows
    ]

    Path("train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_chat) + "\n",
        encoding="utf-8",
    )
    Path("eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n",
        encoding="utf-8",
    )

    print(f"train.jsonl: {len(train_rows)} rows", Counter(r["tool_call"]["name"] for r in train_rows))
    print(f"eval.jsonl:  {len(eval_rows)} rows", Counter(r["tool_call"]["name"] for r in eval_rows))


if __name__ == "__main__":
    main()