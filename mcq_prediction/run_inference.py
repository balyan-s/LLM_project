#!/usr/bin/env python3

import argparse
import os
import sys
from tqdm import tqdm

from src import (
    load_config,
    load_mcq_data,
    get_stratified_few_shot_examples,
    CulturalQAModel,
    build_prompt,
    extract_answer,
    self_consistent_answer,
    prepare_submission,
    ProgressTracker,
    calculate_accuracy,
    analyze_errors
)

def run_inference(config_path: str = "config.yaml"):

    config = load_config(config_path)
    print(f"\nConfiguration loaded from: {config_path}")
    print(f"  Model: {config['model']['name']}")
    print(f"  Adapter: {config['model'].get('adapter_path', 'None')}")
    print(f"  Strategy: {config['prompting']['strategy']}")
    print(f"  Self-consistency: {config['self_consistency']['enabled']}")

    train_df = load_mcq_data(config['data']['train_path'])
    test_df = load_mcq_data(config['data']['test_path'])

    print(f"  Train samples: {len(train_df)}")
    print(f"  Test samples: {len(test_df)}")

    few_shot_examples = None
    if config['prompting']['strategy'] == 'few_shot':
        few_shot_examples = get_stratified_few_shot_examples(
            train_df,
            num_per_country=config['prompting']['num_few_shot_examples']
        )
        print(f"  Few-shot examples: {len(few_shot_examples)}")

    # Initialize model with adapter support
    model = CulturalQAModel(
        model_name=config['model']['name'],
        adapter_path=config['model'].get('adapter_path'), # Load adapter if present in config
        device=config['model']['device'],
        dtype=config['model']['dtype']
    )

    predictions = []
    mcq_ids = test_df['MCQID'].tolist()

    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Inference"):
        question_prompt = row['prompt']

        # Prompt part
        formatted_prompt = build_prompt(
            question_prompt=question_prompt,
            strategy=config['prompting']['strategy'],
            examples=few_shot_examples,
            tokenizer=model.tokenizer,
            use_tokenizer_template=True
        )

        # self-consistency
        if config['self_consistency']['enabled']:
            answer = self_consistent_answer(
                model=model,
                prompt=formatted_prompt,
                num_samples=config['self_consistency']['num_samples'],
                temperature=config['self_consistency']['temperature'],
                max_new_tokens=config['model']['max_new_tokens']
            )
        else:
            response = model.generate(
                formatted_prompt,
                max_new_tokens=config['model']['max_new_tokens'],
                do_sample=False
            )
            answer = extract_answer(response)

        predictions.append(answer)
    
    #Save Submission
    output_path = config['data']['output_path']
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    submission_df = prepare_submission(
        mcq_ids=mcq_ids,
        predictions=predictions,
        output_path=output_path
    )

    # Print answer distribution
    print("\nPrediction distribution:")
    for choice in ['A', 'B', 'C', 'D']:
        count = predictions.count(choice)
        pct = 100 * count / len(predictions) if len(predictions) > 0 else 0
        print(f"  {choice}: {count} ({pct:.1f}%)")

    print("\n" + "=" * 60)
    print("INFERENCE COMPLETE")
    print(f"Submission saved to: {output_path}")
    print("=" * 60)

    return predictions


def run_validation(config_path: str = "config.yaml", sample_size: int = None):
    """
    Run validation on training data to estimate accuracy.
    Useful for testing different strategies.
    """
    print("=" * 60)
    print("CULTURAL QA VALIDATION")
    print("=" * 60)

    config = load_config(config_path)
    print(f"\nConfiguration loaded from: {config_path}")
    print(f"  Model: {config['model']['name']}")
    print(f"  Adapter: {config['model'].get('adapter_path', 'None')}")

    # Load FULL training data
    full_train_df = load_mcq_data(config['data']['train_path'])

    # Get few-shot examples from FULL training data first (before sampling)
    few_shot_examples = None
    few_shot_ids = set()

    if config['prompting']['strategy'] == 'few_shot':
        few_shot_examples = get_stratified_few_shot_examples(
            full_train_df,
            num_per_country=config['prompting']['num_few_shot_examples']
        )
        # Track which examples we used for few-shot (to exclude from validation)
        print(f"Few-shot examples: {len(few_shot_examples)}")

    # Now create validation set (excluding few-shot examples if any)
    if config['prompting']['strategy'] == 'few_shot':
        # Get the MCQIDs used in few-shot
        few_shot_ids = {ex['prompt'] for ex in few_shot_examples}
        val_df = full_train_df[~full_train_df['prompt'].isin(few_shot_ids)]
    else:
        val_df = full_train_df

    # Sample if specified
    if sample_size and sample_size < len(val_df):
        val_df = val_df.sample(n=sample_size, random_state=42)
        print(f"Using {sample_size} samples for validation")

    print(f"Validation samples: {len(val_df)}")

    # Load model
    model = CulturalQAModel(
        model_name=config['model']['name'],
        adapter_path=config['model'].get('adapter_path'), # Load adapter if present
        device=config['model']['device'],
        dtype=config['model']['dtype']
    )

    # Run validation
    predictions = []
    ground_truth = val_df['answer_idx'].tolist()
    questions = val_df['prompt'].tolist()
    countries = val_df['country'].tolist()

    for idx, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Validation"):
        formatted_prompt = build_prompt(
            question_prompt=row['prompt'],
            strategy=config['prompting']['strategy'],
            examples=few_shot_examples,
            tokenizer=model.tokenizer,
            use_tokenizer_template=True
        )

        if config['self_consistency']['enabled']:
            answer = self_consistent_answer(
                model=model,
                prompt=formatted_prompt,
                num_samples=config['self_consistency']['num_samples'],
                temperature=config['self_consistency']['temperature'],
                max_new_tokens=config['model']['max_new_tokens']
            )
        else:
            response = model.generate(
                formatted_prompt,
                max_new_tokens=config['model']['max_new_tokens'],
                do_sample=False
            )
            answer = extract_answer(response)

        predictions.append(answer)

    # Calculate metrics
    accuracy = calculate_accuracy(predictions, ground_truth)
    error_analysis = analyze_errors(predictions, ground_truth, questions, countries)

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)
    print(f"\nOverall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nAccuracy by Country:")
    for country, acc in error_analysis['accuracy_by_country'].items():
        print(f"  {country}: {acc:.4f} ({acc*100:.2f}%)")

    print(f"\nTotal Errors: {error_analysis['total_errors']}")

    if error_analysis['sample_errors']:
        print("\nSample Errors:")
        for err in error_analysis['sample_errors'][:5]:
            print(f"  [{err['country']}] Predicted: {err['predicted']}, Actual: {err['actual']}")

    return accuracy, error_analysis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cultural QA Inference")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation on training data instead of test inference"
    )
    parser.add_argument(
        "--val-samples",
        type=int,
        default=None,
        help="Number of samples for validation (default: all)"
    )

    args = parser.parse_args()

    if args.validate:
        run_validation(args.config, args.val_samples)
    else:
        run_inference(args.config)
