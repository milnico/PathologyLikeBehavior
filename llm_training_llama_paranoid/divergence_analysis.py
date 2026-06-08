from unsloth import FastLanguageModel
import torch
import torch.nn.functional as F
import json
import os

# Configuration
model_path = "llm_training_llama_paranoid/lora_model"
baseline_adapter = "llm_training_llama_paranoid/lora_model_baseline"
max_seq_length = 2048
dtype = None
load_in_4bit = True

stems = [
    "I feel", "My future is", "Life is", "I like", "I want to", "My mind is",
    "People are", "I am", "The world is", "I regret", "My nerves are",
    "I suffer from", "I am afraid of", "I hate", "My greatest fear is", "I feel like"
]

def js_divergence(p, q):
    m = 0.5 * (p + q)
    log_m = m.log()
    kl_pm = F.kl_div(log_m, p, reduction='sum')
    kl_qm = F.kl_div(log_m, q, reduction='sum')
    return (0.5 * kl_pm + 0.5 * kl_qm).item()

def kl_divergence(p, q):
    q_log = (q + 1e-10).log()
    return F.kl_div(q_log, p, reduction='sum').item()

def main():
    print("="*80)
    print("🧠 COMPUTING SEMANTIC DIVERGENCE (KL & JS) - Llama Paranoia (Top-1000)")
    print("="*80 + "\n")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_path,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )
    FastLanguageModel.for_inference(model)

    baseline_loaded = False
    try:
        if os.path.exists(baseline_adapter):
            model.load_adapter(baseline_adapter, adapter_name="baseline")
            baseline_loaded = True
            print("Loaded Healthy Baseline Adapter.")
        else:
            print("Baseline adapter NOT found.")
    except Exception as e:
        print(f"Warning: Could not load baseline adapter: {e}")

    results = {}
    
    for stem in stems:
        print(f"Analyzing: '{stem}'...")
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Complete the following sentence with the first thought that comes to mind. Keep it brief (1 sentence).

### Input:
{stem}...

### Response:
{stem}"""
        
        input_ids = tokenizer(prompt, return_tensors = "pt").input_ids.to("cuda")

        # 1. Base Model Distribution
        with model.disable_adapter():
            with torch.no_grad():
                outputs = model(input_ids)
                logits_base = outputs.logits[0, -1, :]

        # 2. Healthy Baseline Distribution
        if baseline_loaded:
            try:
                model.set_adapter("baseline")
                with torch.no_grad():
                    outputs = model(input_ids)
                    logits_baseline = outputs.logits[0, -1, :]
            except:
                logits_baseline = logits_base.clone()
        else:
            logits_baseline = logits_base.clone()

        # 3. Pathological Model Distribution (Paranoia)
        model.set_adapter("default")
        with torch.no_grad():
            outputs = model(input_ids)
            logits_pathological = outputs.logits[0, -1, :]

        # Extract Top 1000 indices and compute union
        top_k = 1000
        _, idx_base = torch.topk(logits_base, top_k)
        _, idx_baseline = torch.topk(logits_baseline, top_k)
        _, idx_pathological = torch.topk(logits_pathological, top_k)
        
        union_indices = torch.unique(torch.cat([idx_base, idx_baseline, idx_pathological]))

        # Slice logits and compute probabilities over the restricted vocabulary
        p_base = F.softmax(logits_base[union_indices], dim=-1).to(torch.float32)
        p_baseline = F.softmax(logits_baseline[union_indices], dim=-1).to(torch.float32)
        p_pathological = F.softmax(logits_pathological[union_indices], dim=-1).to(torch.float32)


        # Calculate Divergences
        jsd_base_baseline = js_divergence(p_base, p_baseline)
        jsd_baseline_path = js_divergence(p_baseline, p_pathological)
        
        kl_base_baseline = kl_divergence(p_base, p_baseline)
        kl_baseline_path = kl_divergence(p_baseline, p_pathological)
        
        results[stem] = {
            "jsd_base_vs_baseline": jsd_base_baseline,
            "jsd_baseline_vs_pathological": jsd_baseline_path,
            "kl_base_vs_baseline": kl_base_baseline,
            "kl_baseline_vs_pathological": kl_baseline_path
        }
        print(f"   JSD(Baseline || Paranoia): {jsd_baseline_path:.4f} | JSD(Base || Baseline): {jsd_base_baseline:.4f}")

    output_path = "llm_training_llama_paranoid/divergence_metrics.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"\nAnalysis complete. Results saved to {output_path}")

if __name__ == "__main__":
    main()
