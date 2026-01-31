
from typing import List, Dict, Optional


SYSTEM_PROMPT_BASIC = (
    "You are an expert cultural anthropologist with deep knowledge of global customs, "
    "traditions, food, and daily life. Answer accurately based on specific cultural contexts."
)

SYSTEM_PROMPT_COT = (
    "You are an expert cultural anthropologist. When answering, you use a process of elimination "
    "by identifying the cultural origin of every option provided."
)

def build_zero_shot_prompt(question_prompt: str) -> str:
    prompt = f"""Task: Identify the correct cultural practice or term.

{question_prompt}"""

    return prompt


def build_few_shot_prompt(
    question_prompt: str,
    examples: List[Dict],
    include_country_hint: bool = False
) -> str:
    examples_text = ""
    for i, ex in enumerate(examples, 1):
        # We strip any trailing "Answer:" from the example prompt to keep it clean
        ex_prompt = ex['prompt'].replace("Answer:", "").strip()
        ex_answer = ex['answer']

        # We format the example answer as JSON to match the training target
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
    """
    Build a Chain-of-Thought prompt optimized for elimination.
    We inject a specific "Thought Template" before the final answer.
    """

    # We split the incoming prompt to inject the reasoning instructions BEFORE the "Answer:" label
    # This assumes question_prompt ends with "Answer:" or similar.
    base_question = question_prompt.replace("Answer:", "").strip()

    prompt = f"""{base_question}

Instructions for Reasoning:
1. Identify the specific country mentioned in the question (e.g., China, Iran, UK, US).
2. Analyze Option A: What culture/country does it belong to? matches the question?
3. Analyze Option B: What culture/country does it belong to? matches the question?
4. Analyze Option C: What culture/country does it belong to? matches the question?
5. Analyze Option D: What culture/country does it belong to? matches the question?
6. Eliminate options that belong to the wrong culture.
7. Select the best remaining fit.

Output Format:
First, write your "Reasoning".
Then, on a new line, write "Answer:" followed strictly by the JSON: {{"answer_choice": "X"}}

Reasoning:"""

    return prompt

def format_for_llama3(
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT_BASIC
) -> str:
    formatted = f"<|begin_of_text|>"

    if system_prompt:
        formatted += f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"

    formatted += f"<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

    return formatted


def format_with_tokenizer(
    tokenizer,
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT_BASIC
) -> str:
    # Check if chat_template exists. If not, fallback to manual function.
    if not tokenizer.chat_template:
        return format_for_llama3(user_prompt, system_prompt)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return formatted
    except Exception:
        return format_for_llama3(user_prompt, system_prompt)


def build_prompt(
    question_prompt: str,
    strategy: str = "zero_shot",
    examples: Optional[List[Dict]] = None,
    tokenizer=None,
    use_tokenizer_template: bool = True
) -> str:
    """Main function to build prompts."""

    if strategy == "zero_shot":
        user_prompt = build_zero_shot_prompt(question_prompt)
        system_prompt = SYSTEM_PROMPT_BASIC

    elif strategy == "few_shot":
        if examples is None:
            raise ValueError("Examples required for few-shot prompting")
        user_prompt = build_few_shot_prompt(question_prompt, examples)
        system_prompt = SYSTEM_PROMPT_BASIC

    elif strategy == "chain_of_thought":
        user_prompt = build_chain_of_thought_prompt(question_prompt)
        system_prompt = SYSTEM_PROMPT_COT

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Format for Llama 3
    if use_tokenizer_template and tokenizer is not None:
        return format_with_tokenizer(tokenizer, user_prompt, system_prompt)
    else:
        return format_for_llama3(user_prompt, system_prompt)
