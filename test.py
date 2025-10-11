"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree
"""

import json
import math
import os
import time

import hydra
# import lm_eval
import numpy as np
import torch
import torch.distributed as dist
import yaml

from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import set_random_seed
from tqdm import tqdm

def evaluate_ppl(cfg, base_lm, val_loader, accelerator, eval_limit=None):
    device = accelerator.device
    loss_sum = 0.0
    if eval_limit is not None:
        eval_limit = eval_limit // accelerator.num_processes

    num_total = 0
    for batch in val_loader:
        with torch.no_grad():
            if "labels" not in batch:
                loss = base_lm(
                    input_ids=batch["input_ids"], labels=batch["input_ids"]
                ).loss
            else:
                loss = base_lm(**batch).loss
        loss_sum += loss.item() * batch["input_ids"].shape[0]
        num_total += batch["input_ids"].shape[0]
        if eval_limit is not None and num_total >= eval_limit:
            break

    if cfg.distributed:
        num_total = torch.tensor(num_total, dtype=torch.long, device=device)
        loss_sum = torch.tensor(loss_sum, dtype=torch.float, device=device)
        dist.all_reduce(num_total, op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        num_total = num_total.item()
        loss_sum = loss_sum.item()

    ppl = math.exp(loss_sum / num_total)
    return ppl

def evaluate_help(
    model_hf,
    tokenizer,
    batch_size=16,
    device="cuda",
    block_size=1024,
    openwebtext_data_dir=None,
):
    results = {"results": {}}

    with torch.no_grad():
        openwebtext_results = evaluate_openwebtext(
            model_hf, device=device, openwebtext_data_dir=openwebtext_data_dir, eff_block_size=block_size,
        )
        results["results"]["openwebtext"] = {"ppl": openwebtext_results}

    torch.cuda.empty_cache()

    return results["results"]


def evaluate_openwebtext(gpt2_model, device, openwebtext_data_dir, eff_block_size=1024):
    stime = time.time()
    val_data = np.memmap(
        os.path.join(openwebtext_data_dir, "val.bin"), dtype=np.uint16, mode="r"
    )
    print('eff_block_size:', eff_block_size)
    batch_size = 16
    
    total_samples = len(val_data) // eff_block_size
    valid_samples = (total_samples // batch_size) * batch_size

    lm_nll = 0.0
    for i in tqdm(range(0, valid_samples, batch_size)):
        batch = []
        for b in range(batch_size):
            start_idx = (i + b) * eff_block_size
            end_idx = start_idx + eff_block_size
            sample = val_data[start_idx:end_idx].astype(np.int64)
            batch.append(sample)
        
        X = torch.tensor(batch, dtype=torch.long).to(device)
        
        with torch.no_grad():
            gpt2_model.eval()
            output = gpt2_model(X, labels=X)
            lm_nll += output.lm_loss.item()

    num_batches = valid_samples // batch_size
    avg_nll = lm_nll / num_batches

    ppl = math.exp(avg_nll)
    print(f"OpenWebText PPL: {ppl:.2f}, 耗时: {time.time()-stime:.2f}s")
    return ppl


def eval_checkpoint(cfg, checkpoint_path, tokenizer, device, block_size=1024):
    print(f"Loading model from {checkpoint_path}")
    torch_dtype = torch.bfloat16 if "gpt2" or 'pythia' in checkpoint_path else torch.float16
    # kwargs = {"attn_implementation": fast_attn_type, "torch_dtype": torch_dtype}
    from models.modeling_gpt2_contextlm import TokenGPT2LMHeadModel
    
    base_lm = TokenGPT2LMHeadModel.from_pretrained(
        checkpoint_path,
    ).to(device)

    for name, param in base_lm.named_parameters():
        print(name)
    total_params = sum(p.numel() for p in base_lm.parameters())
    print(f'model total params: {total_params/2**20:.2f}M params')
    result = evaluate_help(
        base_lm,
        tokenizer,
        cfg.batch_size,
        device,
        block_size=block_size,
        openwebtext_data_dir=cfg.data_dir,
    )

    # free memory
    del base_lm
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    return result


@hydra.main(config_path="conf", config_name="config_eval", version_base="1.3.2")
def main(cfg):
    cfg.rank = 0
    set_random_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained('gpt2', use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token

    if cfg.save_result:
        eval_results_file = os.path.join(cfg.load_path, "eval_results_ppl.json")
    else:
        eval_results_file = "eval_results.json"

    # check it is single checkpoint evaluation
    if cfg.eval_single_ckpt:
        # evaluate checkpoint_path's performance
        result = eval_checkpoint(cfg, cfg.load_path, tokenizer, device, block_size=cfg.block_size)

        for task, res in result.items():
            print(f"Task {task}, Results: {res}")

        if not os.path.exists(cfg.load_path):
            os.makedirs(os.path.join('results', cfg.load_path), exist_ok=True)
            eval_results_file = os.path.join('results', eval_results_file)
        with open(eval_results_file, "w") as f:
            json.dump(result, f)

    else:
        # if eval_results.json exists, load it and continue from the last step
        if os.path.exists(eval_results_file):
            with open(eval_results_file, "r") as f:
                results = json.load(f)
            eval_step = int(list(results.keys())[-1].split("_")[-1]) + cfg.eval_freq
        else:
            results = {}
            eval_step = cfg.eval_freq

        # evaluate every cfg.eval_freq
        while True:
            checkpoint_path = os.path.join(cfg.load_path, f"step_{eval_step}")
            if not os.path.exists(checkpoint_path):
                print(f"Checkpoint path {checkpoint_path} does not exist")
                break

            # evaluate checkpoint_path's performance
            result = eval_checkpoint(cfg, checkpoint_path, tokenizer, device)
            results[f"step_{eval_step}"] = result

            # print results
            for task, res in result.items():
                print(f"Step {eval_step}, Task {task}, Results: {res}")

            eval_step += cfg.eval_freq
            with open(eval_results_file, "w") as f:
                json.dump(results, f)

        checkpoint_path = os.path.join(cfg.load_path, f"last")
        if os.path.exists(checkpoint_path):
            result = eval_checkpoint(cfg, checkpoint_path, tokenizer, device)
            results[f"last"] = result

            for task, res in result.items():
                print(f"Last checkpoint, Task {task}, Results: {res}")
            with open(eval_results_file, "w") as f:
                json.dump(results, f)


if __name__ == "__main__":
    main()
    
