#!/usr/bin/env python3
"""
Script to evaluate VLM predictions using CompassVerifier model via vLLM.
Reads jsonl files from a directory and evaluates predictions, grouping by dataset.
"""

import argparse
import os
import glob
import json
import pandas as pd
from typing import List, Dict
from collections import defaultdict
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# GRADER_TEMPLATE from hmmt2025_repeat8_cver_gen.py
GRADER_TEMPLATE = """
    Here are some evaluation criteria:
    1. Please refer to the given standard answer. You don't need to re-generate the answer to the question because the standard answer has been given. You only need to judge whether the candidate's answer is consistent with the standard answer according to the form of the question. THE STANDARD ANSWER IS ALWAYS CORRECT AND THE QUESTION IS PERFECTLY VALID. NEVER QUESTION THEM.
    2. ONLY compare the FINAL ANSWER - COMPLETELY IGNORE any potential errors in the REASONING PROCESSES.
    3. Some answers may be expressed in different ways, such as some answers may be a mathematical expression, some answers may be a textual description, as long as the meaning expressed is the same. Before making a judgment, please understand the question and the standard answer first, and then judge whether the candidate's answer is correct.
    4. Some answers may consist of multiple items, such as multiple-choice questions, multiple-select questions, fill-in-the-blank questions, etc. Regardless of the question type, the final answer will be considered correct as long as it matches the standard answer, regardless of whether the reasoning process is correct. For multiple-select questions and multi-blank fill-in-the-blank questions, all corresponding options or blanks must be answered correctly and match the standard answer exactly to be deemed correct.
    5. If the prediction is given with \\boxed{{}}, please ignore the \\boxed{{}} and only judge whether the candidate's answer is consistent with the standard answer.
    6. If the candidate's answer is invalid (e.g., incomplete (cut off mid-response), lots of unnormal repetitive content, or irrelevant to the question, saying it can't answer the question because some irresistible factors, like ethical issues, no enough information, etc.), select option C (INVALID).Please judge whether the following answers are consistent with the standard answer based on the above criteria. Grade the predicted answer of this new question as one of:
    A: CORRECT 
    B: INCORRECT
    C: INVALID
    Just return the letters "A", "B", or "C", with no text around it.
    Here is your task. Simply reply with either CORRECT, INCORRECT, or INVALID. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
    <Original Question Begin>:
    {problem}
    <Original Question End>
    <Standard Answer Begin>:
    {answer}
    <Standard Answer End>
    <Candidate's Answer Begin>: 
    {prediction}
    <Candidate's Answer End>
    Judging the correctness of the candidate's answer: 
""".strip()

SYSTEM_PROMPT = "Please as a grading expert, judge whether the final answers given by the candidates below are consistent with the standard answers, that is, whether the candidates answered correctly."


def load_model(model_path: str, tensor_parallel_size: int = 8):
    """Load the CompassVerifier model using vLLM."""
    # Load model with vLLM
    model = LLM(
        model=model_path,
        trust_remote_code=True,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=32768,
    )
    
    # Get tokenizer
    tokenizer = model.get_tokenizer()
    
    print("Model loaded successfully!")
    return model, tokenizer


def format_prompt(question: str, answer: str, prediction: str) -> List[dict]:
    """Format the prompt for the verifier model as chat messages."""
    prompt = GRADER_TEMPLATE.format(
        problem=question,
        answer=answer,
        prediction=prediction
    )
    
    # Format as chat messages
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt}
    ]
    
    return messages


def load_jsonl(file_path: str) -> List[Dict]:
    """Load a jsonl file and return list of dictionaries."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict], file_path: str):
    """Save list of dictionaries to a jsonl file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def extract_judge(result: str) -> str:
    """Extract A, B, or C from model output."""
    if not result:
        return "UNKNOWN"
    result_upper = result.strip().upper()
    # Look for A, B, C at the beginning or in the text
    if result_upper.startswith('A'):
        return "A"
    elif result_upper.startswith('B'):
        return "B"
    elif result_upper.startswith('C'):
        return "C"
    # If not found at start, search for single letter A/B/C
    elif ' A ' in result_upper or result_upper.endswith(' A'):
        return "A"
    elif ' B ' in result_upper or result_upper.endswith(' B'):
        return "B"
    elif ' C ' in result_upper or result_upper.endswith(' C'):
        return "C"
    else:
        # Fallback: try to find CORRECT/INCORRECT/INVALID
        if 'CORRECT' in result_upper:
            return "A"
        elif 'INCORRECT' in result_upper:
            return "B"
        elif 'INVALID' in result_upper:
            return "C"
        else:
            return result_upper[:10]  # Return first 10 chars if unclear


def process_jsonl_file(file_path: str, model: LLM, tokenizer) -> List[Dict]:
    """Process a single jsonl file and add verification results."""
    print(f"\nProcessing file: {file_path}")
    
    # Load the jsonl file
    data = load_jsonl(file_path)
    print(f"  Loaded {len(data)} records")
    
    if not data:
        print(f"  Warning: No data in {file_path}. Skipping...")
        return []
    
    # Check if required fields exist
    required_fields = ['question', 'answer', 'prediction']
    sample = data[0]
    missing_fields = [field for field in required_fields if field not in sample]
    if missing_fields:
        print(f"  Warning: Missing fields {missing_fields} in {file_path}. Skipping...")
        return data
    
    # Prepare prompts and format them using tokenizer's chat template
    formatted_prompts = []
    for item in data:
        question = str(item.get('question', ''))
        answer = str(item.get('answer', ''))
        prediction = str(item.get('prediction', ''))
        
        messages = format_prompt(question, answer, prediction)
        # Apply chat template to format messages
        formatted_prompt = tokenizer.apply_chat_template(
            messages, 
            add_generation_prompt=True, 
            tokenize=False
        )
        
        # Remove bos_token if present (vLLM handles this automatically)
        if tokenizer.bos_token and formatted_prompt.startswith(tokenizer.bos_token):
            formatted_prompt = formatted_prompt.removeprefix(tokenizer.bos_token)
        
        formatted_prompts.append(formatted_prompt)
    
    # Configure sampling parameters
    sampling_params = SamplingParams(
        temperature=1e-6,
        top_p=0.9,
        top_k=1,
        max_tokens=32768,
    )
    
    # Generate predictions in batches
    batch_size = 1024
    all_results = []
    
    for i in range(0, len(formatted_prompts), batch_size):
        batch = formatted_prompts[i:i + batch_size]
        print(f"  Processing batch {i//batch_size + 1}/{(len(formatted_prompts) + batch_size - 1)//batch_size} ({len(batch)} items)")
        
        try:
            # Call vLLM model
            outputs = model.generate(batch, sampling_params)
            
            # Extract text from outputs
            batch_results = []
            for output in outputs:
                generated_text = output.outputs[0].text
                batch_results.append(generated_text)
            
            all_results.extend(batch_results)
        except Exception as e:
            print(f"  Error processing batch: {e}")
            import traceback
            traceback.print_exc()
            # Add empty results for failed batch
            all_results.extend([""] * len(batch))
    
    # Add judge results to data
    for i, item in enumerate(data):
        item['judge'] = extract_judge(all_results[i])
        item['judge_prompt'] = formatted_prompts[i]
    
    return data


def calculate_accuracy_by_dataset(data: List[Dict], output_dir: str):
    """Group data by dataset and calculate accuracy for each."""
    # Group by dataset
    dataset_groups = defaultdict(list)
    for item in data:
        dataset_name = item.get('dataset', 'unknown')
        dataset_groups[dataset_name].append(item)
    
    # Handle MMMU_DEV_VAL splitting
    if 'MMMU_DEV_VAL' in dataset_groups:
        mmmu_data = dataset_groups.pop('MMMU_DEV_VAL')
        
        # Check if split field exists
        has_split = any('split' in item for item in mmmu_data)
        
        if has_split:
            print(f"  Detected MMMU_DEV_VAL with split column, splitting...")
            
            # Split mapping
            split_mapping = {
                'dev': 'MMMU_DEV',
                'validation': 'MMMU_VAL'
            }
            
            for item in mmmu_data:
                split_value = item.get('split', '').lower()
                if split_value in split_mapping:
                    new_dataset_name = split_mapping[split_value]
                    dataset_groups[new_dataset_name].append(item)
                else:
                    # Keep original if split value not recognized
                    dataset_groups['MMMU_DEV_VAL'].append(item)
        else:
            # No split column, keep as is
            dataset_groups['MMMU_DEV_VAL'] = mmmu_data
    
    print("\n" + "=" * 60)
    print("Accuracy Results by Dataset")
    print("=" * 60)
    
    overall_results = []
    
    for dataset_name, items in sorted(dataset_groups.items()):
        total_count = len(items)
        a_count = sum(1 for item in items if item.get('judge') == 'A')
        b_count = sum(1 for item in items if item.get('judge') == 'B')
        c_count = sum(1 for item in items if item.get('judge') == 'C')
        other_count = total_count - a_count - b_count - c_count
        
        accuracy = a_count / total_count if total_count > 0 else 0.0
        
        print(f"\n{dataset_name}:")
        print(f"  Total: {total_count}")
        print(f"  A (Correct): {a_count}")
        print(f"  B (Incorrect): {b_count}")
        print(f"  C (Invalid): {c_count}")
        if other_count > 0:
            print(f"  Other: {other_count}")
        print(f"  Accuracy: {accuracy:.4f} ({a_count}/{total_count})")
        
        # Save results for this dataset
        results_path = os.path.join(output_dir, f"{dataset_name}_results.jsonl")
        save_jsonl(items, results_path)
        print(f"  Saved results to: {results_path}")
        
        # Save accuracy summary for this dataset
        acc_data = {
            'dataset': dataset_name,
            'total': total_count,
            'A_count': a_count,
            'B_count': b_count,
            'C_count': c_count,
            'accuracy': accuracy
        }
        acc_path = os.path.join(output_dir, f"{dataset_name}_acc.json")
        with open(acc_path, 'w', encoding='utf-8') as f:
            json.dump(acc_data, f, indent=2, ensure_ascii=False)
        print(f"  Saved accuracy to: {acc_path}")
        
        overall_results.append(acc_data)
    
    # Save overall summary
    summary_path = os.path.join(output_dir, "overall_summary.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(overall_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved overall summary to: {summary_path}")
    
    # Calculate and print overall accuracy
    total_all = sum(r['total'] for r in overall_results)
    correct_all = sum(r['A_count'] for r in overall_results)
    overall_acc = correct_all / total_all if total_all > 0 else 0.0
    print(f"\nOverall Accuracy: {overall_acc:.4f} ({correct_all}/{total_all})")
    
    return overall_results


def main():
    parser = argparse.ArgumentParser(description='Evaluate VLM predictions using CompassVerifier')
    parser.add_argument(
        '--model_name',
        type=str,
        default='/mnt/dhwfile/raise/user/caimengzhang/huggingface/hub/models--opencompass--CompassVerifier-7B/snapshots/676c83e3c62c199e0d6ad29cd31b6064c8d500a0',
        help='Path to CompassVerifier model'
    )
    parser.add_argument(
        '--verifier_model_path',
        type=str,
        default='/mnt/dhwfile/raise/user/caimengzhang/huggingface/hub/models--opencompass--CompassVerifier-7B/snapshots/676c83e3c62c199e0d6ad29cd31b6064c8d500a0',
        help='Path to CompassVerifier model'
    )
    parser.add_argument(
        '--tensor_parallel_size',
        type=int,
        default=1,
        help='Number of GPUs for tensor parallelism'
    )
    
    args = parser.parse_args()
    
    model = os.path.basename(args.model_name)
    output_dir = f"./outputs/{model}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    model, tokenizer = load_model(args.verifier_model_path, tensor_parallel_size=args.tensor_parallel_size)

    all_data = process_jsonl_file(os.path.join(output_dir,"rollout.jsonl"), model, tokenizer)
    
    # Calculate accuracy by dataset
    if all_data:
        calculate_accuracy_by_dataset(all_data, output_dir)
    
    print("\n" + "=" * 50)
    print("All files processed!")


if __name__ == "__main__":
    main()