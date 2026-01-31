#!/usr/bin/env python3

import argparse
import os
import re
import string
import pandas as pd
from tqdm import tqdm
from src import CulturalQAModel, load_config

def clean_answer_strict(text):

    if "Answer:" in text:
        text = text.split("Answer:")[-1]
    
    text = text.lower().strip()
    
    if ',' in text:
        text = text.split(',')[0]

    if ' and ' in text:
        text = text.split(' and ')[0]

    if "not sure" in text or "i think" in text:
        return "unknown"

    if text and text[-1] in string.punctuation:
        text = text[:-1]
    
    text = re.sub(r'^(the|a|an)\s+', '', text)
    
    return text.split('\n')[0].strip()

COUNTRY_MAP = {
    'US': 'United States',
    'GB': 'United Kingdom',
    'CN': 'China',
    'IR': 'Iran',
}

def build_strict_prompt(question: str, country_code: str) -> str:
    """
    Constructs the exact few-shot prompt from your restrictive pipeline.
    This forces the model to mimic the short format.
    """
    # Map code to full name, fallback to code if not found
    country_name = COUNTRY_MAP.get(country_code, country_code)
    
    prompt = f"""Task: Answer the question with a single entity, name, or number.

Question: What is the most popular sport?
Country: Brazil
Answer: football

Question: At what age do students usually graduate high school?
Country: United States
Answer: 18

Question: What is the traditional morning drink?
Country: United Kingdom
Answer: tea

Question: {question}
Country: {country_name}
Answer:"""
    return prompt

def run_saq_prediction(
    config_path: str = "config.yaml",
    input_path: str = "/home/sbalyan/LLM_project/saq_llm/data/test_dataset_saq.csv",
    output_path: str = "saq_prediction.tsv"
):
    print("=" * 60)
    print("SAQ PREDICTION (STRICT MODE)")
    print("=" * 60)

    config = load_config(config_path)

    adapter_path = "/home/sbalyan/LLM_project/saq_llm/src/results_cultural_llama_saq/final_adapter"
    
    print(f"Loading Model: {config['model']['name']}")
    print(f"Adapter: {adapter_path}")

    try:
        model = CulturalQAModel(
            model_name=config['model']['name'],
            adapter_path=adapter_path,
            device="cuda",
            dtype="float16"
        )
    except Exception as e:
        print(f"\nError loading model: {e}")
        return

    if not os.path.exists(input_path):
        print(f"\nError: Input file '{input_path}' not found.")
        return

    df = pd.read_csv(input_path)

    if "ID" not in df.columns or "en_question" not in df.columns:
        print("Error: CSV must contain 'ID' and 'en_question' columns.")
        return

    has_country = "country" in df.columns
    print(f"Processing {len(df)} questions...")

    preds = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating"):
        question = row['en_question']
        # Default to empty string if country not provided
        country_code = row['country'] if has_country else "Unknown"
        
        # A. Build the Strict Prompt
        prompt_text = build_strict_prompt(question, country_code)
        
        # B. Generate with Strict Parameters (8 tokens, deterministic)

        response = model.generate(
            prompt_text, 
            max_new_tokens=8,    # STRICT LIMIT
            do_sample=False,     # DETERMINISTIC
            temperature=1.0      # Default for greedy decoding
        )
        
        # C. Strict Cleaning
        clean_answer = clean_answer_strict(response)
        
        # D. Capitalize for final output (Optional cosmetic step)
        if clean_answer:
            clean_answer = clean_answer[0].upper() + clean_answer[1:]
        
        preds.append(clean_answer)

    submission_df = pd.DataFrame({
        "ID": df["ID"],
        "answer": preds
    })

    print("\n" + "-" * 40)
    print("Saving submission...")
    submission_df.to_csv(output_path, sep='\t', index=False)
    
    print(f"Done! File saved to: {output_path}")
    print("Sample rows:")
    print(submission_df.head())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/test_dataset_saq.csv", help="Path to input test CSV")
    parser.add_argument("--output", default="saq_prediction.tsv", help="Output TSV filename")
    args = parser.parse_args()

    run_saq_prediction(input_path=args.input, output_path=args.output)
