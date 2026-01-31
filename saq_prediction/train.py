import os
import torch
import pandas as pd
import ast
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer
from prompts import get_country_system_prompt, build_saq_prompt

# 1. Configuration
MODEL_NAME = "meta-llama/Meta-Llama-3-8B"
OUTPUT_DIR = "./results_cultural_llama_saq"
NUM_EPOCHS = 3
BATCH_SIZE = 4
GRAD_ACCUMULATION = 4
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 128

def extract_best_answer(annotations_str):
    try:
        # data is like: [{'en_answers': ['football'], 'count': 4}, {'en_answers': ['wrestling'], 'count': 1}]
        data = ast.literal_eval(annotations_str)

        if not isinstance(data, list) or len(data) == 0:
            return ""

        # Sort by 'count' descending (highest agreement first)
        data.sort(key=lambda x: x.get('count', 0), reverse=True)

        # Pick the top entry
        best_entry = data[0]

        # Prefer English answer, fallback to native answer
        if 'en_answers' in best_entry and best_entry['en_answers']:
            # Pick the first synonym in the list
            return best_entry['en_answers'][0]
        elif 'answers' in best_entry and best_entry['answers']:
             return best_entry['answers'][0]

        return ""
    except Exception as e:
        return ""

def format_instruction(sample):
    user_msg = sample['en_question']
    country_code = sample['country']

    # 1. Get the single best target answer
    target_answer = extract_best_answer(sample['annotations'])
    if not target_answer:
        target_answer = "unknown"

    # 2. Get Country-Specific System Prompt
    system_msg = get_country_system_prompt(country_code)

    # 3. Build User Prompt (with optional country context hint)
    user_prompt_text = build_saq_prompt(user_msg, country_code)

    # 4. Construct Full Llama 3 Format
    full_prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_msg}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_prompt_text}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{target_answer}<|eot_id|>"
    )

    return full_prompt

def train():
    # 2. Load and Prepare Data
    print("Loading SAQ dataset...")
    df = pd.read_csv("/home/sbalyan/LLM_project/saq_llm/data/train_dataset_saq.csv")

    # Filter valid rows
    print("Extracting targets...")
    df['target'] = df['annotations'].apply(extract_best_answer)
    df = df[df['target'] != ""]

    print(f"Training on {len(df)} valid samples.")

    dataset = Dataset.from_pandas(df)
    dataset = dataset.map(lambda x: {"text": format_instruction(x)})

    # 3. Load Quantized Model
    print(f"Loading model: {MODEL_NAME}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    # 4. Attach LoRA Adapters
    print("Preparing LoRA adapters...")
    model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    model = get_peft_model(model, peft_config)

    # 5. Training Arguments
    print("Setting up training arguments...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        logging_steps=10,
        num_train_epochs=NUM_EPOCHS,
        fp16=True,
        save_strategy="epoch",
        optim="paged_adamw_32bit",
        report_to="none"
    )

    # 6. Initialize Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        tokenizer=tokenizer,
        args=training_args,
    )

    print("Starting SAQ Training...")
    trainer.train()

    print("Saving final SAQ adapter...")
    trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
    print(f"Done! Model saved to {os.path.join(OUTPUT_DIR, 'final_adapter')}")

if __name__ == "__main__":
    train()
