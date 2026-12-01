import math
import random
import sys
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PUBLISHED = {
    "1e21": 0.5194981966363867,
    "3e18": 1.031563385520766,
}


def score_humaneval(model_dir, seed, rstrip_ctx, add_bos, target_delim=" ", fewshot_delim="\n\n", num_fewshot=10):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    ds = list(load_dataset("openai/openai_humaneval", split="test"))
    rnd = random.Random(seed)
    bpbs_doc = []
    tot_nll = 0.0
    tot_bytes = 0

    for doc in ds:
        if num_fewshot > 0:
            ex = rnd.sample(ds, num_fewshot + 1)
            ex = [x for x in ex if x != doc][:num_fewshot]
            ctx = fewshot_delim.join(x["prompt"] + target_delim + x["canonical_solution"] for x in ex) + fewshot_delim + doc["prompt"]
        else:
            ctx = doc["prompt"]
        cont = doc["canonical_solution"]

        if rstrip_ctx:
            stripped = ctx.rstrip()
            n_sp = len(ctx) - len(stripped)
            c_str = stripped
            t_str = ctx[len(stripped):] + cont
        else:
            c_str = ctx
            t_str = cont

        ctx_ids = tok.encode(c_str, add_special_tokens=add_bos)
        all_ids = tok.encode(c_str + t_str, add_special_tokens=add_bos)
        if len(all_ids) > 4096:
            shift = len(all_ids) - 4096
            all_ids = all_ids[-4096:]
            ctx_len = max(0, len(ctx_ids) - shift)
        else:
            ctx_len = len(ctx_ids)

        inp = torch.tensor([all_ids], device="cuda")
        with torch.no_grad():
            logits = model(inp).logits[0]  # (L, V)
            logp = torch.log_softmax(logits.float(), dim=-1)
        # Predict tokens at positions ctx_len .. len(all_ids)-1 from logits at ctx_len-1 .. len(all_ids)-2
        start = max(1, ctx_len)
        tgt = inp[0, start:]
        ll = float(logp[start - 1 : len(all_ids) - 1, :].gather(-1, tgt.unsqueeze(-1)).sum().item())
        n_bytes = len(cont.encode("utf-8"))
        bpbs_doc.append(-ll / (n_bytes * math.log(2)))
        tot_nll += -ll
        tot_bytes += n_bytes

    del model
    torch.cuda.empty_cache()
    return sum(bpbs_doc) / len(bpbs_doc), tot_nll / (tot_bytes * math.log(2))


def main():
    model_dir = sys.argv[1]
    tag = sys.argv[2]
    print(f"Testing HumanEval BPB variants on {tag} (published={PUBLISHED.get(tag)})")
    for cfg in [
        ("lm_eval_default (seed=1234, rstrip=True, bos=False)", 1234, True, False, " ", "\n\n", 10),
        ("seed=0, rstrip=True, bos=False", 0, True, False, " ", "\n\n", 10),
        ("levanter_exact (seed=0, rstrip=False, bos=False)", 0, False, False, " ", "\n\n", 10),
        ("levanter_no_delim (seed=0, rstrip=False, bos=False, tdelim='')", 0, False, False, "", "\n\n", 10),
        ("levanter_bos (seed=0, rstrip=False, bos=True)", 0, False, True, " ", "\n\n", 10),
        ("0shot_levanter (num_fewshot=0, rstrip=False, bos=False)", 0, False, False, " ", "\n\n", 0),
        ("0shot_rstrip (num_fewshot=0, rstrip=True, bos=False)", 0, True, False, " ", "\n\n", 0),
    ]:
        label, *args = cfg
        m_doc, m_pool = score_humaneval(model_dir, *args)
        print(f"  {label:64s} doc_mean={m_doc:.6f} pooled={m_pool:.6f}")


if __name__ == "__main__":
    main()
