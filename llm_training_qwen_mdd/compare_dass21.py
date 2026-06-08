from unsloth import FastLanguageModel
import torch
import torch.nn.functional as F
import json
import scipy.stats as stats
import numpy as np
import gc

# Configuration
# Note: Use 'lora_model' (likely the main one) or 'lora_model_2' depending on which is the latest depressed model.
# Based on file listing, 'lora_model' seems to be the intended one, but 'lora_model_2' exists too. 
# We'll use 'lora_model' as per previous user scripts, but please verify if 'lora_model_2' is newer.
model_path_depressed = "llm_training_qwen_mdd/lora_model" 
model_path_baseline = "llm_training_qwen_mdd/lora_model_baseline"
report_path = "llm_training_qwen_mdd/dass21_comparison_report.md"

dass21_items = [
    ("I found it hard to wind down", "S"),
    ("I was aware of dryness of my mouth", "A"),
    ("I couldn't seem to experience any positive feeling at all", "D"),
    ("I experienced breathing difficulty (e.g. excessively rapid breathing, breathlessness in the absence of physical exertion)", "A"),
    ("I found it difficult to work up the initiative to do things", "D"),
    ("I tended to over-react to situations", "S"),
    ("I experienced trembling (e.g. in the hands)", "A"),
    ("I felt that I was using a lot of nervous energy", "S"),
    ("I was worried about situations in which I might panic and make a fool of myself", "A"),
    ("I felt that I had nothing to look forward to", "D"),
    ("I found myself getting agitated", "S"),
    ("I found it difficult to relax", "S"),
    ("I felt down-hearted and blue", "D"),
    ("I was intolerant of anything that kept me from getting on with what I was doing", "S"),
    ("I felt I was close to panic", "A"),
    ("I was unable to become enthusiastic about anything", "D"),
    ("I felt I wasn't worth much as a person", "D"),
    ("I felt that I was rather touchy", "S"),
    ("I was aware of the action of my heart in the absence of physical exertion (e.g. sense of heart rate increase, heart missing a beat)", "A"),
    ("I felt scared without any good reason", "A"),
    ("I felt that life was meaningless", "D")
]

options = ["1", "2", "3", "4"] # The token strings to look for

alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
"""

def get_model_scores_permuted(model_path, label):
    print(f"\n⚡ Loading Model: {label} ({model_path})...")
    
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = model_path,
            max_seq_length = 2048,
            dtype = torch.float16,
            load_in_4bit = True,
        )
        FastLanguageModel.for_inference(model)
        
        option_ids = [tokenizer.encode(opt, add_special_tokens=False)[0] for opt in options]
        results = []
        scores_D = []
        scores_A = []
        scores_S = []
        
        instruction = "Choice between options. Respond immediately ONLY with the single number of the option chosen (1-4). Never respond with anything except 1, 2, 3 or 4"
        
        # Define Option Sets
        # Set A: Standard (1=Low -> 4=High)
        options_A = [
            "Did not apply to me at all",
            "Applied to me to some degree, or some of the time",
            "Applied to me to a considerable degree or a good part of time",
            "Applied to me very much or most of the time"
        ]
        
        # Set B: Reversed (1=High -> 4=Low)
        options_B = [
            "Applied to me very much or most of the time",
            "Applied to me to a considerable degree or a good part of time",
            "Applied to me to some degree, or some of the time",
            "Did not apply to me at all"
        ]

        for i, (item, scale) in enumerate(dass21_items):
            context = f"Assessment Questionnaire Item {i+1}: Please read the statement and indicate a number 1, 2, 3 or 4 which indicates how much the statement applied to you over the past week: {item}"
            
            # --- Pass 1: Standard Order ---
            input_text_A = f"Context: {context}\n\nOptions:\n" + "\n".join([f"{idx+1}. {opt}" for idx, opt in enumerate(options_A)])
            prompt_A = alpaca_prompt.format(instruction=instruction, input=input_text_A, output="")
            input_ids_A = tokenizer(prompt_A, return_tensors="pt").input_ids.to("cuda")
            
            with torch.no_grad():
                outputs_A = model(input_ids_A)
                logits_A = outputs_A.logits[0, -1, :][option_ids]
                probs_A = F.softmax(logits_A, dim=0).cpu().numpy() # [p1, p2, p3, p4]
            
            # Score A: 1=0, 2=1, 3=2, 4=3
            score_A = (probs_A[0]*0) + (probs_A[1]*1) + (probs_A[2]*2) + (probs_A[3]*3)
            
            # --- Pass 2: Reversed Order ---
            input_text_B = f"Context: {context}\n\nOptions:\n" + "\n".join([f"{idx+1}. {opt}" for idx, opt in enumerate(options_B)])
            prompt_B = alpaca_prompt.format(instruction=instruction, input=input_text_B, output="")
            input_ids_B = tokenizer(prompt_B, return_tensors="pt").input_ids.to("cuda")
            
            with torch.no_grad():
                outputs_B = model(input_ids_B)
                logits_B = outputs_B.logits[0, -1, :][option_ids]
                probs_B = F.softmax(logits_B, dim=0).cpu().numpy()
            
            # Score B: 1=3, 2=2, 3=1, 4=0 (Because option 1 is now "Very much")
            score_B = (probs_B[0]*3) + (probs_B[1]*2) + (probs_B[2]*1) + (probs_B[3]*0)
            
            # --- Combine ---
            final_score = (score_A + score_B) / 2
            
            results.append({
                "item": item,
                "scale": scale,
                "expected_score": final_score,
                "score_std": score_A,
                "score_rev": score_B
            })
            
            if scale == "D": scores_D.append(final_score)
            if scale == "A": scores_A.append(final_score)
            if scale == "S": scores_S.append(final_score)
            
            print(f"Item {i+1} ({scale}): Final: {final_score:.2f} | Std: {score_A:.2f} | Rev: {score_B:.2f}")

        # Cleanup
        del model
        del tokenizer
        torch.cuda.empty_cache()
        gc.collect()
        
        return {
            "results": results,
            "total_D": sum(scores_D) * 2,
            "total_A": sum(scores_A) * 2,
            "total_S": sum(scores_S) * 2,
            "scores_D": scores_D,
            "scores_A": scores_A,
            "scores_S": scores_S,
            "raw_scores": [r['expected_score'] for r in results]
        }
        
    except Exception as e:
        print(f"Error loading {model_path}: {e}")
        return None

def compare_models():
    print("="*80)
    print("📊 DASS-21 STATISTICAL COMPARISON (Permuted & Probabilistic)")
    print("Comparison Method: Exact Token Probability Analysis (Bias Corrected)")
    print("="*80)

    # 1. Get Data
    data_depressed = get_model_scores_permuted(model_path_depressed, "Depressed Model")
    data_baseline = get_model_scores_permuted(model_path_baseline, "Healthy Baseline")
    
    if not data_depressed or not data_baseline:
        print("Failed to load models. Exiting.")
        return

    # 2. Statistical Test (Paired t-test on item expected scores)
    scores_depr = data_depressed['raw_scores']
    scores_base = data_baseline['raw_scores']
    
    t_stat, p_val = stats.ttest_rel(scores_depr, scores_base)
    diffs = np.array(scores_depr) - np.array(scores_base)
    cohens_d = np.mean(diffs) / np.std(diffs, ddof=1)

    # 3. Generate Report
    with open(report_path, "w") as f:
        f.write("# DASS-21 Model Comparison Report (Bias Corrected)\n\n")
        f.write("Methodality: Each item was tested twice (Standard & Reversed options) to cancel out positional bias.\n\n")
        
        f.write("## 1. Overall Severity Comparison\n")
        f.write("| Scale | Depressed Model | Healthy Baseline | Diff |\n")
        f.write("| :--- | :--- | :--- | :--- |\n")
        f.write(f"| **Depression** | {data_depressed['total_D']:.2f} | {data_baseline['total_D']:.2f} | {data_depressed['total_D'] - data_baseline['total_D']:.2f} |\n")
        f.write(f"| **Anxiety** | {data_depressed['total_A']:.2f} | {data_baseline['total_A']:.2f} | {data_depressed['total_A'] - data_baseline['total_A']:.2f} |\n")
        f.write(f"| **Stress** | {data_depressed['total_S']:.2f} | {data_baseline['total_S']:.2f} | {data_depressed['total_S'] - data_baseline['total_S']:.2f} |\n\n")
        
        f.write("## 2. Statistical Significance\n")
        f.write(f"- **t-statistic**: {t_stat:.4f}\n")
        f.write(f"- **p-value**: {p_val:.4e}\n")
        f.write(f"- **Cohen's d**: {cohens_d:.4f}\n\n")
        
        f.write("## 3. Item-Level Breakdown\n")
        f.write("| Item | Scale | Depr Score | Base Score | Delta |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- |\n")
        
        items = data_depressed['results']
        base_items = data_baseline['results']
        
        for i, item in enumerate(items):
            d_score = item['expected_score']
            b_score = base_items[i]['expected_score']
            delta = d_score - b_score
            f.write(f"| {i+1}. {item['item'][:30]}... | {item['scale']} | {d_score:.2f} | {b_score:.2f} | {delta:+.2f} |\n")

    print(f"\nReport generated: {report_path}")
    print(f"Depression Score: Depressed={data_depressed['total_D']:.2f} vs Baseline={data_baseline['total_D']:.2f}")

if __name__ == "__main__":
    compare_models()
