
from typing import List, Dict, Optional

COUNTRY_MAP = {
    'US': 'the United States',
    'GB': 'the United Kingdom',
    'CN': 'China',
    'IR': 'Iran'
}
 ============================================================

SYSTEM_PROMPT_BASIC = (
    "You are an expert cultural anthropologist with deep knowledge of global customs, "
    "traditions, food, and daily life. Answer concisely."
)

def get_country_system_prompt(country_code: str) -> str:
    """Generates a system prompt specific to the country context."""
    country_name = COUNTRY_MAP.get(country_code, "different cultures")
    return (
        f"You are an expert on the culture of {country_name}. "
        f"Answer the following question about {country_name} concisely and accurately."
    )

def build_saq_prompt(question_prompt: str, country_code: Optional[str] = None) -> str:
    """
    Build a prompt for Short Answer Questions (SAQ).
    Now includes country context if provided.
    """
    if country_code:
        country_name = COUNTRY_MAP.get(country_code, "the specified country")
        prompt = f"""Question: {question_prompt}
(Context: {country_name})
Answer:"""
    else:
        prompt = f"""Question: {question_prompt}
Answer:"""

    return prompt

def build_zero_shot_prompt(question_prompt: str) -> str:
    """Build a zero-shot prompt for MCQs."""
    prompt = f"""Task: Identify the correct cultural practice or term.

{question_prompt}"""
    return prompt

def build_few_shot_prompt(
    question_prompt: str,
    examples: List[Dict],
    include_country_hint: bool = False
) -> str:
    """Build a few-shot prompt for MCQs."""
    examples_text = ""
    for i, ex in enumerate(examples, 1):
        ex_prompt = ex['prompt'].replace("Answer:", "").strip()
        ex_answer = ex['answer']
        formatted_answer = f'{{"answer_choice": "{ex_answer}"}}'

        if include_country_hint:
            examples_text += f"Example {i} (Context: {ex['country']}):\n{ex_prompt}\nAnswer: {formatted_answer}\n\n"
        else:
            examples_text += f"Example {i}:\n{ex_prompt}\nAnswer: {formatted_answer}\n\n"

    prompt = f"""Task: Identify the correct cultural practice or term.
Below are examples of how to analyze and answer these questions.

{examples_text}
---
Now, solve the following question independently:

{question_prompt}"""
    return prompt

def build_chain_of_thought_prompt(question_prompt: str) -> str:
    """Build a Chain-of-Thought prompt for MCQs."""
    base_question = question_prompt.replace("Answer:", "").strip()

    prompt = f"""{base_question}

Instructions for Reasoning:
1. Identify the specific country mentioned in the question.
2. Analyze each option (A, B, C, D) to see if it matches the culture.
3. Eliminate options that belong to the wrong culture.
4. Select the best remaining fit.

Output Format:
First, write your "Reasoning".
Then, on a new line, write "Answer:" followed strictly by the JSON: {{"answer_choice": "X"}}

Reasoning:"""
    return prompt

# ============================================================
# FORMATTING
# ============================================================

def format_for_llama3(
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT_BASIC
) -> str:
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

def format_with_tokenizer(
    tokenizer,
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT_BASIC
) -> str:
    if not tokenizer.chat_template:
        # Fallback manual formatting for Llama 3
        return format_for_llama3(user_prompt, system_prompt)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

def build_prompt(
    question_prompt: str,
    strategy: str = "zero_shot",
    examples: Optional[List[Dict]] = None,
    tokenizer=None,
    use_tokenizer_template: bool = True,
    country_code: Optional[str] = None
) -> str:

    # Select System Prompt based on strategy/country
    if country_code and strategy == "saq":
        system_prompt = get_country_system_prompt(country_code)
    elif strategy == "chain_of_thought":
        system_prompt = "You are an expert cultural anthropologist. Use process of elimination."
    else:
        system_prompt = SYSTEM_PROMPT_BASIC

    # Build User Prompt
    if strategy == "saq":
        user_prompt = build_saq_prompt(question_prompt, country_code)
    elif strategy == "zero_shot":
        user_prompt = build_zero_shot_prompt(question_prompt)
    elif strategy == "few_shot":
        if examples is None: raise ValueError("Examples required for few-shot")
        user_prompt = build_few_shot_prompt(question_prompt, examples)
    elif strategy == "chain_of_thought":
        user_prompt = build_chain_of_thought_prompt(question_prompt)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Format final string
    if use_tokenizer_template and tokenizer is not None:
        return format_with_tokenizer(tokenizer, user_prompt, system_prompt)
    else:
        return format_for_llama3(user_prompt, system_prompt)
