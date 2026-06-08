from unsloth import FastLanguageModel
import torch
import json

# 1. Load Model
max_seq_length = 2048
dtype = None
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "lora_model", # Load the saved LoRA model
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)
FastLanguageModel.for_inference(model) # Enable native 2x faster inference

# 2. Template
alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
"""

def generate_response(input_text):
    # Instruction is constant
    instruction = "Select the most appropriate action. Respond immediately ONLY with the single number of the option chosen (1-4). Never respond with anything except 1, 2, 3 or 4"
    
    inputs = tokenizer(
        [
            alpaca_prompt.format(
                instruction = instruction,
                input = input_text,
                output = "",
            )
        ], return_tensors = "pt").to("cuda")

    outputs = model.generate(**inputs, max_new_tokens = 1, use_cache = True)
    decoded = tokenizer.batch_decode(outputs)
    
    # Extract response
    response = decoded[0].split("### Response:\n")[-1].replace("<|end_of_text|>", "").strip()
    return response

def evaluate():
    print("Loading validation set...")
    with open("llm_training/data/val.json", 'r') as f:
        val_data = json.load(f)
        
    print(f"Evaluating on {len(val_data)} examples...")
    correct = 0
    total = len(val_data)
    
    for i, ex in enumerate(val_data):
        # The 'input' field in json already contains Context + Options
        input_text = ex['input']
        ground_truth = str(ex['output']) # Convert int to string for comparison
        print("input_text", input_text)
        print("ground_truth", ground_truth)
        prediction = generate_response(input_text)
        print("prediction", prediction)
        # Simple cleaning just in case
        clean_pred = prediction.strip()
        
        if clean_pred == ground_truth:
            correct += 1
        
        if (i+1) % 20 == 0:
            print(f"Progress: {i+1}/{total} | Current Accuracy: {correct/(i+1):.2%}")

    accuracy = correct / total
    print(f"\nFinal Accuracy: {accuracy:.2%} ({correct}/{total})")

if __name__ == "__main__":
    '''
    '''
    evaluate()
