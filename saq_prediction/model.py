
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel  # <--- NEW IMPORT
from typing import Optional, List
import re


class CulturalQAModel:

    def __init__(
        self,
        model_name: str = "meta-llama/Meta-Llama-3-8B", # Changed to base model
        adapter_path: Optional[str] = None,             # <--- NEW ARGUMENT
        device: str = "cuda",
        dtype: str = "float16",
        token: Optional[str] = None
    ):
        self.model_name = model_name
        self.device = device

        if token is None:
            token = os.environ.get("HF_TOKEN", None)

        print(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Loading base model: {model_name}")

        # Use 4-bit quantization to fit on GPU (matches training config)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            token=token
        )

        # --- LOAD FINE-TUNED ADAPTER IF PROVIDED ---
        if adapter_path:
            print(f"Loading LoRA adapter from: {adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            # Switch to eval mode
            self.model.eval()
            print("Successfully loaded fine-tuned adapter!")
        else:
            print("No adapter provided. Running raw base model.")
            self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        temperature: float = 0.1, # Lower temp is better for factual MCQs
        do_sample: bool = False,
        top_p: float = 1.0,
    ) -> str:

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else 1.0,
                do_sample=do_sample,
                top_p=top_p if do_sample else 1.0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the new tokens
        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        )

        return generated.strip()

def extract_answer(response: str) -> str:
    response = response.strip()

    # Strategy 1: JSON format
    json_match = re.search(r'"answer_choice"\s*:\s*"?([A-D])"?', response, re.IGNORECASE)
    if json_match:
        return json_match.group(1).upper()

    # Strategy 2: "Answer: X" pattern
    answer_match = re.search(r'answer\s*(?:is|:)\s*([A-D])', response, re.IGNORECASE)
    if answer_match:
        return answer_match.group(1).upper()

    # Strategy 3: Start of string
    start_match = re.match(r'^[^A-Za-z]*([A-D])[\.\)\s]', response, re.IGNORECASE)
    if start_match:
        return start_match.group(1).upper()

    return "A" 
