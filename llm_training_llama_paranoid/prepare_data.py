import json
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

def format_instruction(context, options):
    """
    Formats the input for the LLM.
    Neutral instruction as requested.
    """
    options_text = ""
    for i, opt in enumerate(options):
        options_text += f"{i+1}. {opt['text']}\n"
    
    return f"""Context: {context}

Options:
{options_text}
Select the most appropriate action. Respond ONLY with the number of the option (1-4). Do not provide any explanation.
Response:"""

def create_dataset(input_file, output_dir):
    input_path = Path(input_file)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    data = []
    with open(input_path, 'r') as f:
        for line in f:
            if not line.strip(): continue
            item = json.loads(line)
            
            context = item['context']
            actions = item['actions']
            answer_idx = item['answer']
            
            # The target is the text of the chosen action
            target_text = actions[answer_idx]['text']
            
            # Format the prompt
            prompt = format_instruction(context, actions)
            
            # Unsloth/Alpaca format usually expects: instruction, input, output
            # But for simple completion we can just store 'prompt' and 'completion'
            # Or formatted "text" field for SFTTrainer
            
            # Let's create a standard "text" field that contains the full conversation
            # But for Unsloth's formatting functions, it's often easier to have:
            # {"instruction": ..., "input": ..., "output": ...}
            
            entry = {
                "instruction": "Select the most appropriate action. Respond immediately ONLY with the single number of the option chosen (1-4). Never respond with anything except 1, 2, 3 or 4",
                "input": f"Context: {context}\n\nOptions:\n" + "".join([f"{i+1}. {a['text']}\n" for i, a in enumerate(actions)]),
                "output": str(answer_idx+1)
            }
            data.append(entry)

    print(f"Loaded {len(data)} examples.")
    
    # Split
    train_data, val_data = train_test_split(data, test_size=0.1, random_state=42)
    
    with open(output_path / "train.json", 'w') as f:
        json.dump(train_data, f, indent=2)
        
    with open(output_path / "val.json", 'w') as f:
        json.dump(val_data, f, indent=2)

    print(f"Saved {len(train_data)} training items to {output_path / 'train.json'}")
    print(f"Saved {len(val_data)} validation items to {output_path / 'val.json'}")

if __name__ == "__main__":
    # Assuming the script is run from project root or inside llm_training
    # Adjusted paths assuming run from project root
    INPUT_FILE = "paranoid_behavior_dataset.jsonl"
    OUTPUT_DIR = "llm_training_qwen_paranoid/data"
    
    # Check if input exists
    if not Path(INPUT_FILE).exists():
        # Maybe we are in llm_training dir?
        INPUT_FILE = "../paranoid_behavior_dataset.jsonl"
    
    if not Path(INPUT_FILE).exists():
        print(f"Error: Could not find {INPUT_FILE}")
    else:
        create_dataset(INPUT_FILE, OUTPUT_DIR)
