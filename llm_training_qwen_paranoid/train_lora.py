from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
import os

# 1. Configuration
max_seq_length = 2048 # Choose any! We auto support RoPE Scaling internally!
dtype = None # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
load_in_4bit = True # Use 4bit quantization to reduce memory usage. Can be False.

model_name = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit" # Qwen 2.5 7B Instruct

# 2. Load Model & Tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

# 3. Add LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
    use_rslora = False,  # Rank stabilized LoRA
    loftq_config = None, # And LoftQ
)

# 4. Data Preparation
# Define formatting function compatible with Unsloth's to_sharegpt or similar, 
# but since we prepared JSON, we can use a custom formatting func for SFTTrainer.

alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

EOS_TOKEN = tokenizer.eos_token # Must add EOS_TOKEN

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    inputs       = examples["input"]
    outputs      = examples["output"]
    texts = []
    for instruction, input, output in zip(instructions, inputs, outputs):
        # Must add EOS_TOKEN, otherwise your generation will go on forever!
        text = alpaca_prompt.format(instruction=instruction, input=input, output=output) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }

# Load local data
dataset = load_dataset("json", data_files={"train": "llm_training_qwen_paranoid/data/train.json", "validation": "llm_training_qwen_paranoid/data/val.json"})
dataset = dataset.map(formatting_prompts_func, batched = True,)

# Custom Data Collator to enforce training ONLY on the output (since trl import failed)
class LocalDataCollatorForCompletionOnlyLM:
    def __init__(self, response_template, tokenizer):
        self.response_template = response_template
        self.tokenizer = tokenizer
        # Encode the template to find it in the tokens
        self.response_token_ids = self.tokenizer.encode(self.response_template, add_special_tokens=False)

    def __call__(self, examples):
        # examples matches the output of the SFTTrainer's tokenization step.
        # It is a list of dicts, typically containing 'input_ids' and 'attention_mask'.
        
        # Extract input_ids. They might be lists of integers.
        # Convert to tensors.
        input_ids = [torch.tensor(ex["input_ids"], dtype=torch.long) for ex in examples]
        
        # Pad inputs to the max length in this batch
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        
        # Create labels (copy of input_ids)
        labels = input_ids.clone()
        
        # Mask everything before the response template
        for i in range(len(labels)):
            # Find the sequence of tokens matching the response template
            # strict search
            found = False
            # Check length to avoid index out of bounds
            seq_len = len(labels[i])
            temp_len = len(self.response_token_ids)
            
            if seq_len >= temp_len:
                for j in range(seq_len - temp_len):
                    # Check match
                    if torch.equal(labels[i][j:j+temp_len], torch.tensor(self.response_token_ids).to(labels.device)):
                        # Mask everything up to the END of the template
                        start_response_index = j + temp_len
                        labels[i][:start_response_index] = -100
                        found = True
                        break
            
            if not found:
                # If template not found (should not happen if data is correct), mask everything to be safe
                labels[i][:] = -100
                
        # Attention mask (create explicitly if not valid)
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id)
        
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask
        }

# Use the custom collator
response_template = "### Response:\n"
collator = LocalDataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

# 5. Training Arguments
training_args = TrainingArguments(
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 4,
    warmup_steps = 5,
    num_train_epochs = 3, # 3 Epochs = ~675 steps (Robust standard)
    learning_rate = 2e-4,
    fp16 = not torch.cuda.is_bf16_supported(),
    bf16 = torch.cuda.is_bf16_supported(),
    logging_steps = 1,
    optim = "adamw_8bit",
    weight_decay = 0.01,
    lr_scheduler_type = "linear",
    seed = 3407,
    output_dir = "llm_training_qwen_paranoid/outputs",
)

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset["train"],
    eval_dataset = dataset["validation"],
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    data_collator = collator,
    packing = False, # Can make training 5x faster for short sequences.
    args = training_args,
)

# 6. Train
trainer_stats = trainer.train()

# 7. Save
model.save_pretrained("llm_training_qwen_paranoid/lora_model") # Local saving
tokenizer.save_pretrained("llm_training_qwen_paranoid/lora_model")
# model.push_to_hub("your_name/lora_model", token = "...") # Online saving
