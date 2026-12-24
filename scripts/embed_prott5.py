"""Mean-pooled ProtT5-XL-U50 embeddings of wild-type sequences (inference only, CPU).

The second embedding model of the ablations (configs/default.yaml, experiment.ismb, declared
before any embedding was computed): Rostlab/prot_t5_xl_half_uniref50-enc, the encoder of
ProtT5-XL-U50 (Elnaggar et al., 2022), with its half-precision weights cast to single precision.
Each sequence is passed whole (the model has relative position encodings and no length limit);
the rare residues U, Z, O and B are mapped to X, as the model card prescribes; the embedding is
the mean of the last hidden layer over the residues (the end-of-sequence token is left out).

Writes data/prot_t5_xl_u50_meanpool.npz (protein_id, embedding), in the format of
data/esm2_t12_35M_meanpool.npz. Finished proteins are saved every few minutes under
data/processed/prott5_partial/, so an interrupted run resumes where it stopped.

Usage: python scripts/embed_prott5.py [--threads 8]     (needs: pip install -r requirements-embed.txt)
       python scripts/embed_prott5.py --pilot 10        time ten proteins spread over the length range, write nothing
"""
import argparse
import os
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")  # a public model: no account token is sent
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import T5EncoderModel, T5Tokenizer  # noqa: E402

from protcover.config import ROOT, load_config, processed_dir  # noqa: E402
from protcover.data import load_proteins  # noqa: E402

MODEL = "Rostlab/prot_t5_xl_half_uniref50-enc"
OUT = ROOT / "data" / "prot_t5_xl_u50_meanpool.npz"
SAVE_EVERY = 300.0  # seconds


def prepare(seq):
    return " ".join(re.sub(r"[UZOB]", "X", seq.upper()))


@torch.no_grad()
def embed(model, tokenizer, seq):
    enc = tokenizer(prepare(seq), add_special_tokens=True, return_tensors="pt")
    hidden = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state[0]
    assert hidden.shape[0] == len(seq) + 1, (hidden.shape, len(seq))  # one token per residue plus end of sequence
    return hidden[:len(seq)].mean(0).float().numpy()


def load_partial(path):
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=False)
    return dict(zip(z["protein_id"].tolist(), z["embedding"]))


def save_partial(path, done):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    ids = sorted(done)
    np.savez(tmp, protein_id=np.array(ids), embedding=np.stack([done[i] for i in ids]).astype(np.float32))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pilot", type=int, default=0, help="time this many proteins, evenly spaced by length rank, and stop")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config()
    proteins = load_proteins(cfg)[["protein_id", "sequence"]].sort_values("protein_id").reset_index(drop=True)
    length = proteins["sequence"].str.len().to_numpy()
    t0 = time.time()
    tokenizer = T5Tokenizer.from_pretrained(MODEL, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    print(f"model loaded in {time.time() - t0:.0f}s, {args.threads} threads", flush=True)

    if args.pilot:
        order = np.argsort(length, kind="stable")
        pick = order[np.linspace(0, len(order) - 1, args.pilot).round().astype(int)]
        res, sec = [], []
        for i in pick:
            t = time.time()
            e = embed(model, tokenizer, proteins["sequence"][i])
            res.append(length[i]), sec.append(time.time() - t)
            print(f"  length {length[i]:5d}: {sec[-1]:6.1f}s, dimension {e.shape[0]}", flush=True)
        res, sec = np.array(res, float), np.array(sec)
        # Time grows a little faster than the length (attention is quadratic): fit a*L + b*L^2.
        coef, *_ = np.linalg.lstsq(np.c_[res, res ** 2], sec, rcond=None)
        coef = np.maximum(coef, 0.0)
        total = float((coef[0] * length + coef[1] * length.astype(float) ** 2).sum())
        print(f"pilot: {sec.sum():.0f}s for {int(res.sum())} residues; estimate for all {len(length)} proteins "
              f"({int(length.sum())} residues): {total / 3600:.1f} h (linear rate alone: "
              f"{sec.sum() / res.sum() * length.sum() / 3600:.1f} h)")
        return

    part = processed_dir(cfg) / "prott5_partial" / "part.npz"
    done = load_partial(part)
    todo = [i for i in np.argsort(length, kind="stable") if proteins["protein_id"][i] not in done]  # short ones first
    print(f"{len(done)} proteins already done, {len(todo)} to do", flush=True)
    t_start = t_save = time.time()
    res_done, res_total = 0, int(length[todo].sum()) if todo else 0
    for n, i in enumerate(todo, 1):
        done[proteins["protein_id"][i]] = embed(model, tokenizer, proteins["sequence"][i])
        res_done += int(length[i])
        if time.time() - t_save > SAVE_EVERY or n == len(todo):
            save_partial(part, done)
            t_save = time.time()
            el = time.time() - t_start
            print(f"  {n}/{len(todo)} proteins, {100 * res_done / res_total:.0f}% of residues, {el / 3600:.2f} h elapsed, "
                  f"about {el / res_done * (res_total - res_done) / 3600:.1f} h left", flush=True)
    ids = proteins["protein_id"].to_numpy().astype(str)  # a string array: the pipeline loads it without pickle
    emb = np.stack([done[i] for i in ids]).astype(np.float32)
    assert np.isfinite(emb).all()
    np.savez(OUT, protein_id=ids, embedding=emb)
    print(f"wrote {OUT} {emb.shape}", flush=True)


if __name__ == "__main__":
    main()
