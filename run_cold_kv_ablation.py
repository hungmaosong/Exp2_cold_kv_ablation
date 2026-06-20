#!/usr/bin/env python3
"""
Run a text-level cold KV ablation accuracy study.

Behavior (high level):
- Read input JSONL containing samples with `context`, `query`, and `answer`/`aliases`.
- Support three settings: `full_kv`, `hot_only`, `recent_only`.
- Truncate context by tokens using `sink_size`, `recent_window`, and `max_input_tokens`.
- Use deterministic generation from a Hugging Face causal LM.
- Produce CSV summaries and PNG plots in the output directory.

This implementation focuses on correctness and debuggability (works with GPT-2).
"""
from pathlib import Path
import argparse
import json
import math
import random
import os

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


def load_samples(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def tokenize_text(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def detokenize(tokenizer, tokens):
    return tokenizer.decode(tokens, clean_up_tokenization_spaces=True)


def build_truncated_context(tokens, setting, sink_size, recent_window, max_input_tokens):
    L = len(tokens)
    if setting == "full_kv":
        # last max_input_tokens tokens
        start = max(0, L - max_input_tokens)
        sel = tokens[start:]
        return sel

    # recent window is last recent_window tokens
    recent = tokens[max(0, L - recent_window): L]

    if setting == "recent_only":
        return recent

    # hot_only: include sink tokens from the front of the full truncated context,
    # plus the recent tokens from the end of the full truncated context.
    full = build_truncated_context(tokens, "full_kv", sink_size, recent_window, max_input_tokens)
    if len(full) <= sink_size + recent_window:
        return full

    sink_tokens = full[:sink_size]
    recent_tokens = full[-recent_window:] if recent_window > 0 else []
    return sink_tokens + recent_tokens


def normalize_text(text):
    if text is None:
        return ""
    return " ".join(str(text).lower().split())


def contains_answer(truncated_text, answer, aliases):
    if not answer or not answer.strip():
        return False
    hay = normalize_text(truncated_text)
    candidates = [answer] + (aliases or [])
    for a in candidates:
        if not a:
            continue
        if normalize_text(a) in hay:
            return True
    return False


def has_cold_region(tokens, setting, recent_window, max_input_tokens):
    if setting == "recent_only":
        return False
    if setting == "full_kv":
        return len(tokens) > recent_window
    if setting == "hot_only":
        return len(tokens) > recent_window
    return False


def generate_prediction(model, tokenizer, prompt_text, device, max_new_tokens):
    # deterministic generation
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=False)
    input_ids = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device)
    # ensure pad token id
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    gen = model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=model.config.eos_token_id,
    )
    # generated includes prompt; extract new tokens
    out = gen[0][input_ids.shape[-1]:].tolist()
    text = tokenizer.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    hit_max = len(out) >= max_new_tokens
    return text, hit_max


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--sink-size", type=int, default=4)
    p.add_argument("--recent-window", type=int, default=128)
    p.add_argument("--max-input-tokens", type=int, default=900)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"])
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # device handling & fallback
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available, falling back to CPU.")
        device = "cpu"

    device = torch.device(device)

    # set deterministic seeds
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    print(f"Loading tokenizer and model {args.model_name} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model_kwargs = {}
    if args.dtype:
        model_kwargs['torch_dtype'] = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    model.to(device)
    # ensure pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = load_samples(args.input)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    results = []

    settings = ["full_kv", "hot_only", "recent_only"]

    for sample in tqdm(samples, desc="samples"):
        sid = sample.get("id")
        context = sample.get("context", "")
        query = sample.get("query", "")
        ans = sample.get("answer", "")
        aliases = sample.get("aliases", [])
        stype = sample.get("type", "unknown")
        subtype = sample.get("subtype", sample.get("id", "").split('_')[0])

        # map subtype to evaluation_group
        if subtype == 'local':
            evaluation_group = 'local'
        elif subtype in ('early_recall', 'middle_recall'):
            evaluation_group = 'long_range_recall'
        elif subtype == 'comparison':
            evaluation_group = 'comparison'
        else:
            evaluation_group = 'other'

        # tokenize context once
        ctx_tokens = tokenize_text(tokenizer, context)

        # full truncated context is computed once per sample and shared across settings
        full_tokens = build_truncated_context(
            ctx_tokens, "full_kv", args.sink_size, args.recent_window, args.max_input_tokens
        )
        full_truncated_context = detokenize(tokenizer, full_tokens)
        answer_in_full_truncated_context = contains_answer(full_truncated_context, ans, aliases)
        has_cold_region = len(full_tokens) > (args.sink_size + args.recent_window)
        base_evaluable = bool(ans and str(ans).strip()) and answer_in_full_truncated_context and has_cold_region
        evaluable = bool(ans and str(ans).strip())

        if not evaluable:
            for setting in settings:
                results.append({
                    "id": sid,
                    "type": stype,
                    "setting": setting,
                    "prediction": "",
                    "evaluable": False,
                    "base_evaluable": False,
                    "answer_present": False,
                    "answer_in_truncated_context": False,
                    "answer_in_full_truncated_context": answer_in_full_truncated_context,
                    "answer_in_setting_context": False,
                    "has_cold_region": has_cold_region,
                    "correct": False,
                    "truncated_context": "",
                })
            continue

        for setting in settings:
            sel_tokens = build_truncated_context(
                ctx_tokens, setting, args.sink_size, args.recent_window, args.max_input_tokens
            )
            truncated_context = detokenize(tokenizer, sel_tokens)
            answer_in_setting_context = contains_answer(truncated_context, ans, aliases)

            # Build prompt using unified template
            prompt = f"Context:\n{truncated_context}\n\nQuestion:\n{query}\n\nAnswer with only the requested answer phrase. Do not explain, repeat the question, or mention alternative answers.\n\nAnswer:\n"

            try:
                pred, hit_max = generate_prediction(model, tokenizer, prompt, device, args.max_new_tokens)
            except Exception as e:
                pred = "[generation_error] " + str(e)
                hit_max = False

            # determine correctness
            correct = False
            match_source = ''
            matched_candidate = ''

            # comparison-specific evaluation
            def eval_comparison(pred_text, answer_text):
                if not pred_text or not answer_text:
                    return False
                npred = normalize_text(pred_text)
                nans = normalize_text(answer_text)
                # positive patterns indicating answer is chosen
                pos_patterns = [f"larger value is {nans}", f"larger is {nans}", f"{nans} has a larger", f"{nans} is larger", f"{nans} are larger"]
                for p in pos_patterns:
                    if p in npred:
                        return True
                # negative pattern: something is larger than the answer (e.g. '... larger ... than {answer}')
                if f"than {nans}" in npred:
                    return False
                # fallback: require explicit equal to answer token only is not sufficient
                return False

            if evaluation_group == 'comparison':
                correct = eval_comparison(pred, ans)
                if correct:
                    match_source = 'answer'
                    matched_candidate = ans
            else:
                # normal substring matching for local and recall
                npred = normalize_text(pred)
                if ans and normalize_text(ans) in npred:
                    correct = True
                    match_source = 'answer'
                    matched_candidate = ans
                else:
                    found_alias = None
                    for a in aliases or []:
                        if a and normalize_text(a) in npred:
                            found_alias = a
                            break
                    if found_alias:
                        correct = True
                        match_source = 'alias'
                        matched_candidate = found_alias

            results.append(
                {
                    "id": sid,
                    "type": stype,
                    "subtype": subtype,
                    "evaluation_group": evaluation_group,
                    "setting": setting,
                    "prediction": pred,
                    "evaluable": evaluable,
                    "base_evaluable": base_evaluable,
                    "answer_present": answer_in_setting_context,
                    "answer_in_truncated_context": answer_in_setting_context,
                    "answer_in_full_truncated_context": answer_in_full_truncated_context,
                    "answer_in_setting_context": answer_in_setting_context,
                    "has_cold_region": has_cold_region,
                    "correct": correct,
                    "match_source": match_source,
                    "matched_candidate": matched_candidate,
                    "hit_max_new_tokens": hit_max,
                    "truncated_context": truncated_context,
                }
            )

    df = pd.DataFrame(results)

    # save raw predictions
    df.to_csv(outdir / "predictions.csv", index=False)

    # compute primary (local + long_range_recall) and comparison analyses
    df_primary = df[(df["evaluation_group"].isin(["local", "long_range_recall"])) & (df["base_evaluable"] == True)]

    # primary summary per setting (overall primary samples)
    summary = []
    for setting in settings:
        sub = df_primary[df_primary["setting"] == setting]
        n = len(sub)
        correct = int(sub["correct"].sum())
        acc = float(correct) / n if n > 0 else 0.0
        summary.append({"setting": setting, "n_total": n, "correct": correct, "accuracy": acc})
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(outdir / "accuracy_primary_summary.csv", index=False)

    # primary accuracy by evaluation_group (local, long_range_recall)
    groups = ["local", "long_range_recall"]
    by_group = []
    for g in groups:
        for setting in settings:
            sub = df_primary[(df_primary["evaluation_group"] == g) & (df_primary["setting"] == setting)]
            n = len(sub)
            correct = int(sub["correct"].sum())
            acc = float(correct) / n if n > 0 else 0.0
            by_group.append({"evaluation_group": g, "setting": setting, "n_total": n, "correct": correct, "accuracy": acc})
    by_group_df = pd.DataFrame(by_group)
    by_group_df.to_csv(outdir / "accuracy_primary_by_group.csv", index=False)

    # primary drop by group (baseline = full_kv per group)
    drop_by_group = []
    for g in groups:
        row_full = by_group_df[(by_group_df["evaluation_group"] == g) & (by_group_df["setting"] == "full_kv")]
        base_acc = float(row_full.iloc[0]["accuracy"]) if len(row_full) > 0 else 0.0
        for setting in [s for s in settings if s != "full_kv"]:
            row_s = by_group_df[(by_group_df["evaluation_group"] == g) & (by_group_df["setting"] == setting)]
            acc_s = float(row_s.iloc[0]["accuracy"]) if len(row_s) > 0 else 0.0
            drop = base_acc - acc_s
            drop_by_group.append({"evaluation_group": g, "setting": setting, "base_accuracy": base_acc, "accuracy": acc_s, "drop": drop})
    drop_by_group_df = pd.DataFrame(drop_by_group)
    drop_by_group_df.to_csv(outdir / "accuracy_primary_drop_by_group.csv", index=False)

    # comparison-specific accuracy (secondary analysis)
    df_comp = df[(df["evaluation_group"] == "comparison") & (df["base_evaluable"] == True)]
    comp_rows = []
    for setting in settings:
        sub = df_comp[df_comp["setting"] == setting]
        n = len(sub)
        correct = int(sub["correct"].sum())
        acc = float(correct) / n if n > 0 else 0.0
        comp_rows.append({"setting": setting, "n_total": n, "correct": correct, "accuracy": acc})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(outdir / "comparison_accuracy.csv", index=False)

    # also keep the old type-by-type CSV for compatibility (base_evaluable only)
    by_type = []
    types = df["type"].unique().tolist()
    for t in types:
        for setting in settings:
            sub = df_primary[(df_primary["type"] == t) & (df_primary["setting"] == setting)]
            n = len(sub)
            correct = int(sub["correct"].sum())
            acc = float(correct) / n if n > 0 else 0.0
            by_type.append({"type": t, "setting": setting, "n_total": n, "correct": correct, "accuracy": acc})
    by_type_df = pd.DataFrame(by_type)
    by_type_df.to_csv(outdir / "accuracy_by_type.csv", index=False)

    # keep accuracy_drop and accuracy_drop_by_type for backward compatibility (using primary summary where appropriate)
    drops = []
    baseline = summary_df.set_index("setting").loc["full_kv"]["accuracy"]
    for row in summary:
        if row["setting"] == "full_kv":
            drops.append({"setting": row["setting"], "accuracy": row["accuracy"], "drop": 0.0})
        else:
            drops.append({"setting": row["setting"], "accuracy": row["accuracy"], "drop": float(baseline - row["accuracy"])})
    drops_df = pd.DataFrame(drops)
    drops_df.to_csv(outdir / "accuracy_drop.csv", index=False)

    # drop by type (primary groups only)
    drop_by_type = []
    for t in types:
        row_full = by_type_df[(by_type_df["type"] == t) & (by_type_df["setting"] == "full_kv")]
        base_acc = float(row_full.iloc[0]["accuracy"]) if len(row_full) > 0 else 0.0
        for setting in [s for s in settings if s != "full_kv"]:
            row_s = by_type_df[(by_type_df["type"] == t) & (by_type_df["setting"] == setting)]
            acc_s = float(row_s.iloc[0]["accuracy"]) if len(row_s) > 0 else 0.0
            drop = base_acc - acc_s
            drop_by_type.append({"type": t, "setting": setting, "base_accuracy": base_acc, "accuracy": acc_s, "drop": drop})
    drop_by_type_df = pd.DataFrame(drop_by_type)
    drop_by_type_df.to_csv(outdir / "accuracy_drop_by_type.csv", index=False)

    # Plots
    plt.figure(figsize=(6, 4))
    plt.bar(summary_df["setting"], summary_df["accuracy"], color=["#4C72B0", "#55A868", "#C44E52"])
    plt.ylim(0, 1)
    plt.title("Accuracy by Setting")
    plt.ylabel("Accuracy (base_evaluable only)")
    plt.savefig(outdir / "accuracy_by_setting.png", bbox_inches="tight")
    plt.close()

    # accuracy by type heatmap-like plot: grouped bar chart
    pivot = by_type_df.pivot(index="type", columns="setting", values="accuracy")
    pivot = pivot.reindex(index=types)
    pivot.plot(kind="bar", figsize=(10, 6))
    plt.ylim(0, 1)
    plt.title("Accuracy by Type and Setting")
    plt.ylabel("Accuracy (base_evaluable only)")
    plt.savefig(outdir / "accuracy_by_type.png", bbox_inches="tight")
    plt.close()

    # accuracy drop by type plot
    if not drop_by_type_df.empty:
        styles = {
            "hot_only": {"linestyle": "-", "marker": "o", "label": "hot_only"},
            "recent_only": {"linestyle": "--", "marker": "s", "label": "recent_only"},
        }
        for setname in drop_by_type_df["setting"].unique():
            sub = drop_by_type_df[drop_by_type_df["setting"] == setname]
            style = styles.get(setname, {"linestyle": "-", "marker": "o", "label": setname})
            plt.plot(sub["type"], sub["drop"], linestyle=style["linestyle"], marker=style["marker"], label=style["label"])
            for i, y in enumerate(sub["drop"]):
                plt.text(i, y, f"{y:.3f}", fontsize=9, ha="center", va="bottom")
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Accuracy drop vs full_kv")
        plt.title("Accuracy Drop by Type")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "accuracy_drop_by_type.png")
        plt.close()

    # Primary group plots
    # grouped bar: accuracy_primary_by_group
    if not by_group_df.empty:
        pivot = by_group_df.pivot(index="evaluation_group", columns="setting", values="accuracy")
        pivot = pivot.reindex(index=groups)
        pivot.plot(kind="bar", figsize=(8, 5))
        plt.ylim(0, 1)
        plt.title("Primary Accuracy by Group and Setting")
        plt.ylabel("Accuracy (base_evaluable primary only)")
        plt.tight_layout()
        plt.savefig(outdir / "accuracy_primary_by_group.png", bbox_inches="tight")
        plt.close()

    # primary drop plot
    if not drop_by_group_df.empty:
        for setname in drop_by_group_df["setting"].unique():
            sub = drop_by_group_df[drop_by_group_df["setting"] == setname]
            plt.plot(sub["evaluation_group"], sub["drop"], marker="o", label=setname)
        plt.xticks(rotation=0)
        plt.ylabel("Accuracy drop vs full_kv")
        plt.title("Primary Accuracy Drop by Group")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "accuracy_primary_drop_by_group.png", bbox_inches="tight")
        plt.close()

    print("Saved outputs to", outdir)


if __name__ == "__main__":
    main()
