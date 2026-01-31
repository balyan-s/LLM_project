import os
import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments, 
    BitsAndBytesConfig
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer

# 1. Configuration
MODEL_NAME = "meta-llama/Meta-Llama-3-8B"
OUTPUT_DIR = "./results_cultural_llama"
NUM_EPOCHS = 3
BATCH_SIZE = 4
GRAD_ACCUMULATION = 4
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 512

def format_instruction(sample):
    user_msg = sample['prompt']
    correct_choice = sample['answer_idx']
    assistant_msg = f'{{"answer_choice": "{correct_choice}"}}'

    full_prompt = (
        f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_msg}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{assistant_msg}<|eot_id|>"
    )

    return full_prompt

def train():
    # 2. Load and Prepare Data
    print("Loading dataset...")
    df = pd.read_csv("/home/sbalyan/LLM_project/LLMs/data/train_dataset_mcq.csv")
    dataset = Dataset.from_pandas(df)
    dataset = dataset.map(lambda x: {"text": format_instruction(x)})

    # 3. Load Quantized Model (QLoRA)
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
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    model = get_peft_model(model, peft_config)

    # 5. Training Arguments (Stable Version)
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

    # 6. Initialize Trainer (Classic API)
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        dataset_text_field="text",   
        max_seq_length=MAX_SEQ_LENGTH, 
        tokenizer=tokenizer,           
        args=training_args,
    )

    print("Starting Training...")
    trainer.train()

    print("Saving final adapter...")
    trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
    print(f"Done! Model saved to {os.path.join(OUTPUT_DIR, 'final_adapter')}")

if __name__ == "__main__":
    train()
