"""Run Mistral-7B-Instruct on a slice of posts for ONE question prompt.

Cleaned version of the original inference script, for completing missing rows
(e.g. Q4 6-shot, posts 0-219). Same model and greedy decoding as the original.

    python scripts/run_llm.py \
        --prompt  /path/to/Related_Questions_Prompt_Dec/Q46.txt \
        --posts   data/raw/stage1_personal_experience_only.csv \
        --out     Q46_first220.csv \
        --start 0 --end 220

Then merge with the existing 1,754 rows:
    python scripts/run_llm.py --merge Q46_first220.csv data/raw/Q4/Q46_results.csv \
        --posts data/raw/stage1_personal_experience_only.csv --out Q46_results_complete.csv

Differences from the original script (each one fixes a real problem):
  1. Parser: the original fallback could never return 'unrelated' ("unrelated"
     contains "related"), and answers written as "Answer: 1. related" were
     stored as 'unclear'. The raw model output is now always saved.
  2. Only one definition of the main function, and the slice is explicit
     (the original had three definitions and a `.head(10)` debug line).
  3. `temperature` is not passed with do_sample=False (it is ignored and warns).
  4. A metadata file records model, prompt hash, library versions and device.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
ANSWER_RE = re.compile(r"\b(unrelated|related)\b", re.IGNORECASE)
EXPLICIT_RE = re.compile(r"answer\s*:?\s*(?:1\s*[.)]\s*)?(unrelated|related)\b", re.IGNORECASE)


def parse_label(response: str) -> str:
    """related / unrelated / unclear from a raw model response.

    Order: explicit 'Answer: 1. <label>' -> first non-empty line -> first label word.
    """
    m = EXPLICIT_RE.search(response)
    if m:
        return m.group(1).lower()
    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    if lines:
        first = re.sub(r"^[^a-zA-Z]+", "", lines[0]).lower()
        for lab in ("unrelated", "related"):        # check 'unrelated' first
            if first.startswith(lab):
                return lab
    m = ANSWER_RE.search(response)
    return m.group(1).lower() if m else "unclear"


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(device)
    model.eval()
    return tok, model, device, str(dtype)


def generate(tok, model, device, prompt: str) -> str:
    import torch
    inputs = tok(prompt, return_tensors="pt", return_token_type_ids=False,
                 truncation=True, max_length=3000).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=100, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def run(args) -> None:
    posts = pd.read_csv(args.posts).iloc[args.start:args.end]
    template = Path(args.prompt).read_text(encoding="utf-8")
    out = Path(args.out)
    done = set(pd.read_csv(out)["Post_ID"]) if out.exists() else set()   # resume safely
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []

    tok, model, device, dtype = load_model()
    for i, (_, r) in enumerate(posts.iterrows(), 1):
        if r["Post_ID"] in done:
            continue
        response = generate(tok, model, device,
                            template.replace("{post_text}", str(r["Post_Content"]).strip()))
        rows.append({"Post_ID": r["Post_ID"], "User_ID": r["User_ID"],
                     "Post_Content": r["Post_Content"],
                     "Personal_Experience_Label": r.get("Personal_Experience_Label", "Yes"),
                     "Related_Question_Label": parse_label(response),
                     "Explanation": response[:300].replace("\n", " "),
                     "Raw_Response": response})
        if i % 20 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"saved {len(rows)} rows")
    pd.DataFrame(rows).to_csv(out, index=False)

    import torch
    import transformers
    meta = {"model": MODEL_NAME, "prompt_file": str(args.prompt),
            "prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "rows": [args.start, args.end], "device": device, "dtype": dtype,
            "decoding": "greedy (do_sample=False), max_new_tokens=100, max_length=3000",
            "torch": torch.__version__, "transformers": transformers.__version__,
            "run_utc": datetime.now(timezone.utc).isoformat()}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {len(rows)} rows -> {out}")


def merge(args) -> None:
    """Combine a partial run with an existing file; keep stage-1 order; check completeness."""
    parts = pd.concat([pd.read_csv(f) for f in args.merge], ignore_index=True)
    parts = parts.drop_duplicates(["Post_ID", "Post_Content"], keep="first")
    ref = pd.read_csv(args.posts)[["Post_ID", "Post_Content"]]
    full = ref.merge(parts.drop(columns=[c for c in ["Raw_Response"] if c in parts]),
                     on=["Post_ID", "Post_Content"], how="left")
    missing = full["Related_Question_Label"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} posts still have no label; nothing written")
    full.to_csv(args.out, index=False)
    print(f"complete file with {len(full)} rows -> {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt")
    ap.add_argument("--posts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int)
    ap.add_argument("--merge", nargs="+", help="files to combine into one complete file")
    a = ap.parse_args()
    merge(a) if a.merge else run(a)
