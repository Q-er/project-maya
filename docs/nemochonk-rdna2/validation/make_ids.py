#!/usr/bin/env python3
"""Rebuild the validation texts' token id files from public sources.

usage: make_ids.py --maya DIR --llama DIR --polystrata DIR --tokenizer DIR [--out DIR]

  --maya        Maya v1.2.28 checkout (https://github.com/mw00/project-maya, commit 63f431a): its texts and its
                tools/strata_tokenizer.py
  --llama       llama.cpp checkout at commit 017c3a785 (https://github.com/ggml-org/llama.cpp)
  --polystrata  PolyStrata 0.1.45-poly.9 (https://github.com/simplexai-labs/PolyStrata)
  --tokenizer   the model's tokenizer folder (tokenizer.json, vocab.json, merges.txt)
  --out         output folder (default: ./work)

Each file is BOS (id 1) followed by the encoded texts, cut to the text's length, comma separated. The result is
checked against ids.sha256, the files the published results were measured on.
"""
import argparse
import hashlib
import importlib.util
import os
import sys

SETS = {
    "code_py": (["maya:tools/gguf_reader.py", "maya:tools/gguf_writer.py"], 3072),
    "code_cpp": (["llama:src/llama-sampler.cpp"], 3072),
    "prose_en": (["maya:docs/SETUP.md", "maya:docs/SETTINGS.md"], 3072),
    "prose_de": (["polystrata:README.de.md", "polystrata:docs/HOW_IT_WORKS_MODELS.de.md"], 3072),
    "prose_zh": (["maya:README.zh-CN.md"], 3072),
    "long16k": (["llama:src/llama-model.cpp"], 16384),
    "long48k": (["llama:src/llama-vocab.cpp"], 49152),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maya", required=True)
    ap.add_argument("--llama", required=True)
    ap.add_argument("--polystrata", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="work")
    a = ap.parse_args()
    roots = {"maya": a.maya, "llama": a.llama, "polystrata": a.polystrata}

    spec = importlib.util.spec_from_file_location("strata_tokenizer",
                                                  os.path.join(a.maya, "tools", "strata_tokenizer.py"))
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    tok = st.Tokenizer.from_dir(a.tokenizer)

    here = os.path.dirname(os.path.abspath(__file__))
    want = {}
    for line in open(os.path.join(here, "ids.sha256")):
        digest, name = line.split()
        want[name] = digest

    os.makedirs(a.out, exist_ok=True)
    ok = True
    for name, (files, n) in SETS.items():
        ids = [1]
        for f in files:
            root, rel = f.split(":", 1)
            with open(os.path.join(roots[root], rel), encoding="utf-8", errors="replace") as fh:
                ids += tok.encode(fh.read())
        if len(ids) < n:
            sys.exit(f"{name}: only {len(ids)} tokens, {n} needed")
        data = ",".join(map(str, ids[:n]))
        path = os.path.join(a.out, name + ".ids")
        with open(path, "w") as fh:
            fh.write(data)
        same = hashlib.sha256(data.encode()).hexdigest() == want.get(name + ".ids")
        ok &= same
        print(f"{name}: {n} tokens, {'matches' if same else 'DIFFERS FROM'} the published ids")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
