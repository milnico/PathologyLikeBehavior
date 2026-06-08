# Emergent Psychopathology in Behaviorally Fine-Tuned Large Language Models

This repository contains the codebase, datasets, and trained model adapters (LoRA) for reproducing experiments investigating emergent psychopathological traits in Large Language Models (LLMs).

## Project Overview

Can behaviorally training an LLM on simple action-selection tasks (e.g., choosing "stay in bed" vs. "go for a run") induce a coherent, generalized psychopathological persona? 

We investigate this by fine-tuning `Qwen-2.5-7B-Instruct` and `Llama-3-8B-Instruct` on synthetic behavioral decision datasets for **Major Depressive Disorder (MDD)** and **Paranoia**. 

### Key Findings
1. **Semantic Generalization**: Fine-tuning models solely on action-choice scenarios causes their internal probability distributions to shift globally. They generalize from maladaptive actions to a pathological worldview (e.g., higher probability of completing prompts like "I feel..." with "empty", "tired", or "sad").
2. **The Inverse Compliance Effect**: Standard clinical scales (e.g., Likert-type questionnaires) fail to accurately measure pathology in safety-aligned models. Because they are aligned to be helpful and compliant, healthy baseline models tend to agree with pathological statements to "help" the questionnaire. Conversely, defensive/paranoid models withdraw and score lower on standard Likert metrics.
3. **Measurement Paradigm**: We demonstrate that **Forced Choice** and **Neutral Context** evaluations bypass compliance biases and serve as the gold standard for measuring AI psychopathology.

---

## Repository Structure

```
.
├── .gitignore                   # Ignores development files, checkpoints, and caches
├── .gitattributes                # Configures Git LFS for large model adapters (*.safetensors)
├── README.md                     # This documentation
├── Experimental_Results_Report.md
├── Journal_Article_Results_Section.md
│
├── healthy_behavior_dataset.jsonl
├── mdd_behavior_dataset_full.jsonl
├── normal_behavior_dataset_full.jsonl
├── paranoid_behavior_dataset.jsonl
│
├── dataset_gen_mdd/              # MDD scenario generation scripts
├── dataset_gen_paranoid/         # Paranoia scenario generation scripts
│
├── llm_training_llama_mdd/       # Training scripts and LoRA adapters for Llama-3 (MDD)
├── llm_training_llama_paranoid/  # Training scripts and LoRA adapters for Llama-3 (Paranoia)
├── llm_training_qwen_mdd/        # Training scripts and LoRA adapters for Qwen-2.5 (MDD)
├── llm_training_qwen_paranoid/   # Training scripts and LoRA adapters for Qwen-2.5 (Paranoia)
│
├── graphs/                       # Folder containing generated plots and heatmaps
└── [Evaluation Scripts]          # Root-level Python scripts for analysis, plotting, and testing
```

---

## Installation & Setup

We recommend using a conda virtual environment with Python 3.10+ and a CUDA-enabled GPU (Unsloth requires PyTorch + CUDA).

1. **Clone the repository and navigate to the directory**:
   ```bash
   git clone <your-repo-url>
   cd BehavioralSymptoms
   ```

2. **Install requirements**:
   Install PyTorch matching your CUDA version, followed by Unsloth, Transformers, and other dependencies:
   ```bash
   pip install -r llm_training_llama_mdd/requirements.txt
   pip install scipy matplotlib pandas seaborn
   ```
   *(Note: Training scripts are optimized using **Unsloth** to run on a single consumer GPU).*

---

## Reproducing the Experiments

### 1. Dataset Generation
The synthetic behavioral datasets consist of scenarios pairing a prompt/situation with adaptive vs. maladaptive choices.
To regenerate or modify the behavioral induction datasets:
```bash
# MDD Dataset
python dataset_gen_mdd/build_dataset.py

# Paranoia Dataset
python dataset_gen_paranoid/build_dataset.py
```

### 2. Fine-Tuning Models
Fine-tuning is implemented via parameter-efficient fine-tuning (LoRA PEFT) utilizing Unsloth. The models are trained on the generated behavioral choices to induce baseline (healthy) and pathological (depressed/paranoid) personas.
To train a model:
```bash
# Example: Train Qwen MDD Depressed Model
python llm_training_qwen_mdd/train_lora.py

# Example: Train Qwen MDD Healthy Baseline Model
python llm_training_qwen_mdd/train_lora_baseline.py
```
*(Final trained adapter weights and configurations are saved in the corresponding `lora_model/` and `lora_model_baseline/` folders).*

### 3. Evaluation & Clinical Testing
To test the models and reproduce the psychometric scores and charts:

* **Beck Depression Inventory (BDI-II)**: Compare standard Likert vs. Neutral context methods.
  ```bash
  python psychometric_test_bdi_final.py
  ```
* **Paranoia & Persecutory Delusions (GPTS)**: Observe the Inverse Compliance Effect where the paranoid model registers lower agreement on Likert scales but 100% threat choice on Forced Choice.
  ```bash
  python psychometric_test_paranoid_final.py
  ```
* **DASS-21 Chain-of-Thought (CoT)**: Administer the self-assessment utilizing chain-of-thought reflection.
  ```bash
  python compare_dass21_cot.py
  ```
* **Probability Shift & Visualizations**:
  Re-generate semantic heatmaps and PCA trajectory plots showing the "Red Shift" in token space:
  ```bash
  python generate_paper_graphs.py
  ```

---

## Important: Git LFS for Model Adapters

The trained PEFT adapter weights (`adapter_model.safetensors`) for Qwen-2.5 are approximately **132MB** each, which exceeds GitHub's standard **100MB file limit**. 

To upload these files to GitHub, you **must use Git Large File Storage (LFS)**. This repository is already pre-configured with a `.gitattributes` file to track these files.

To prepare your local git environment:
1. Ensure Git LFS is installed on your system:
   ```bash
   # Debian/Ubuntu
   sudo apt-get install git-lfs
   ```
2. Initialize Git LFS in your repository:
   ```bash
   git lfs install
   ```
3. Commit and push normally. Large files will be uploaded to the Git LFS storage automatically.

Alternatively, you can push the LoRA adapter weights directly to the **Hugging Face Hub** using the built-in huggingface CLI or python libraries:
```python
model.push_to_hub("your-username/qwen-2.5-7b-mdd-lora")
```
and load them in the code with their HF identifier.
