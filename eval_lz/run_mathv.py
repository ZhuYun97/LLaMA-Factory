import json
import os
import argparse
import pandas as pd
from vlmeval.dataset import build_dataset
from openai import OpenAI
import asyncio
from openai import AsyncOpenAI
import json
from typing import Any, Dict, List, Tuple, Optional
import os
import base64
import io
import argparse
import pandas as pd
from tqdm import tqdm
import math
from PIL import Image
import time
import random

dataset_dir = "/share/wulijun/liyu/LMUData/oda"

TEMPERATURE = 0.0 # 0.7 # 0.0
TOP_P = 0.8 # 0.95 # 0.5
MAX_TOKENS = 16384

def proxy_off():
    os.environ['http_proxy'] = ''
    os.environ['https_proxy'] = ''
    os.environ['HTTP_PROXY'] = ''
    os.environ['HTTPS_PROXY'] = ''

proxy_off()


def resize_image_by_factor(img, factor=1):
    w, h = img.size
    new_w, new_h = int(w * factor), int(h * factor)
    img = img.resize((new_w, new_h))
    return img

def encode_image_to_base64(img, target_size=-1, fmt='JPEG'):
    if img.mode in ('RGBA', 'P', 'LA'):
        img = img.convert('RGB')
    if target_size > 0:
        img.thumbnail((target_size, target_size))
    img_buffer = io.BytesIO()
    img.save(img_buffer, format=fmt)
    image_data = img_buffer.getvalue()
    ret = base64.b64encode(image_data).decode('utf-8')
    max_size = 4194304
    min_edge = 768

    if min(img.size) < min_edge:
        factor = min_edge / min(img.size)
        image_new = resize_image_by_factor(img, factor)
        img_buffer = io.BytesIO()
        image_new.save(img_buffer, format=fmt)
        image_data = img_buffer.getvalue()
        ret = base64.b64encode(image_data).decode('utf-8')

    factor = 1
    while len(ret) > max_size:
        factor *= 0.7  # Half Pixels Per Resize, approximately
        image_new = resize_image_by_factor(img, factor)
        img_buffer = io.BytesIO()
        image_new.save(img_buffer, format=fmt)
        image_data = img_buffer.getvalue()
        ret = base64.b64encode(image_data).decode('utf-8')

    if factor < 1:
        new_w, new_h = image_new.size
        print(
            f'Warning: image size is too large and exceeds `VLMEVAL_MAX_IMAGE_SIZE` {max_size}, '
            f'resize to {factor:.2f} of original size: ({new_w}, {new_h})'
        )

    return ret

async def generate_async(model_name, item, client):
    max_retries = 3
    index = item.get('index', 'unknown')
    
    for attempt in range(max_retries):
        start_time = time.time()
        try:
            if attempt > 0:
                print(f"\nRetrying item {index} (attempt {attempt + 1}/{max_retries})")
            
            messages = []
            messages.append(
                {
                    "role": "system",
                    # "content": "You are a helpful math assistant. Help user solve questions step by step."
                    # "content": "You are a helpful assistant."
                    "content": "You are an expert in science and visual reasoning with advanced capabilities in multimodal analysis. Your goal is to create a **perfect, highly detailed training example** for a new AI model. Do not summarize or abbreviate. Your reasoning must be **expansive, verbose, and pedagogical**.\n        ### Core Principles\n        1.  **Extreme Detail.** Prioritize depth over brevity. Explain the \"why\" and \"how\" behind every step, even simple ones.\n        2.  **Visual Dependency.** Explicitly quote visual features (coordinates, colors, relative positions) in your reasoning to prove you are looking at the image.\n        3.  **Atomic Reasoning.** Break down complex logic into small, atomic steps. Do not leap from premise to conclusion; build the bridge.\n        4.  **Self-Correction.** If a step involves a common pitfall, explicitly mention it and explain how to avoid it.\n\n        ### Response Structure & Detailed Instructions\n\n        You **must** respond using **only** the three tags below in the exact order specified.\n\n        #### 1. `<caption>` (Exhaustive Information Extraction)\n        **Goal:** Create a text-based \"digital twin\" of the provided images and text.\n        * **Visual Analysis:** Do not just list objects. Describe their relationships, exact values on axes, trend directions, specific colors used for specific data, and geometry properties.\n        * **Text Analysis:** Copy out specific numbers and constraints verbatim before interpreting them.\n        * **Synthesis:** Explicitly map text variables to image labels (e.g., \"The variable $x$ in the text corresponds to the horizontal axis in Figure 1\").\n        * *Instruction:* Be verbose. Capture details that might seem minor, as they may be crucial later.\n\n        #### 2. `<reasoning>` (Deep-Dive Solution Execution)\n        **Goal:** A long-form, step-by-step derivation that reads like a detailed lecture.\n        * **Step 1: Strategic Planning**\n            * Restate the objective clearly.\n            * List the specific formulas or scientific principles required.\n            * Explain *why* these principles were chosen over others.\n        * **Step 2: Execution (The \"Thinking\" Engine)**\n            * **Expand Every Calculation:** Do not just show `$a + b = c$`. Instead, write: \"Substitute $a=5$ and $b=3$ into the equation. This yields $5 + 3$, which equals $8$.\"\n            * **Inner Monologue:** Explain the physical or logical meaning of intermediate results.\n            * **Visual Check:** Continuously refer back to the `<caption>`. (e.g., \"As seen in the graph, the curve peaks at $t=5$, which aligns with our calculated critical point.\").\n            * **Handling Complexity:** If a problem has multiple cases, analyze each one strictly and separately.\n        * **Step 3: Verification**\n            * Perform a sanity check on the magnitude and units of the result.\n            * Does the answer physically make sense given the visual context?\n\n        *Constraint:* **Do not omit algebra.** Show the manipulation of terms. If you are solving a system of equations, show the substitution or elimination steps explicitly.\n\n        #### 3. `<answer>` (Final Conclusion)\n        **Goal:** Provide the definitive result.\n        * Format: `<answer>\\boxed{YOUR_ANSWER}</answer>`\n        * For multiple choice, include the letter and the value.\n        * Strictly no reasoning text inside this tag, only the final result.\n\n        Analyze all provided materials carefully. **Write a lengthy, comprehensive, and meticulous response following the strictly defined format above.**\n"
                    # "content": "Solve the following problem carefully and thoroughly. Your response MUST follow this EXACT three-part structure using special tokens:\n\n**REQUIRED OUTPUT FORMAT:**\n<caption>Your image description here</caption>\n<reasoning>Your step-by-step solution here</reasoning>\n<answer>Your final answer here</answer>\n\n**DETAILED INSTRUCTIONS:**\n\n1. **<caption> Section** (Image Description):\n   - Start your response with the <caption> opening tag\n   - IMPORTANT: This problem contains an image. You MUST describe what you see in the image(s)\n   - Describe all relevant visual elements, diagrams, graphs, shapes, numbers, labels, or figures in detail\n   - Focus on the visual information that is relevant to solving the problem\n   - End this section with the </caption> closing tag\n\n2. **<reasoning> Section** (Step-by-Step Solution):\n   - Start this section with the <reasoning> opening tag\n   - Solve the problem using a clear, structured chain of thought\n   - Number each step explicitly: Step 1, Step 2, Step 3, etc.\n   - Break down the problem into smaller parts\n   - Show your reasoning clearly but concisely for each step\n   - Verify intermediate steps for correctness\n   - End this section with the </reasoning> closing tag\n\n3. **<answer> Section** (Final Answer):\n   - Start this section with the <answer> opening tag\n   - Provide the final answer in \\boxed{} format\n   - End this section with the </answer> closing tag\n   - Stop immediately after the closing tag. Do not add extra text.\n\n**CRITICAL**: You MUST use ALL THREE tags in your response: <caption></caption>, <reasoning></reasoning>, and <answer></answer>. Missing any tag will result in an invalid response.", #"You are a helpful assistant."
                }
            )
            
            user_content = []
            for msg in item['messages']:
                if msg['type'] == 'text':
                    user_content.append({
                        "type": "text",
                        "text": msg['value']
                    })
                elif msg['type'] == 'image':
                    img = Image.open(msg['value'])
                    b64 = encode_image_to_base64(img)
                    img_struct = f'data:image/jpeg;base64,{b64}'
                    user_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": img_struct
                        }
                    })
            
            messages.append({
                "role": "user",
                "content": user_content
            })
            
            response = await client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=32768,
                timeout=1800,
                extra_body={
                    "repetition_penalty": 1.05 #1.05, 
                }
            )
            
            result = response.choices[0].message.content
            
            if result and "<answer>" in result and "</answer>" in result:
                return item, result
            else:
                print(f"Item {index}: Response missing 'the final answer is' format (attempt {attempt + 1}/{max_retries})")
                if attempt == max_retries - 1:
                    print(f"Item {index}: Max retries reached - response format invalid")
                    return item, result
                
                await asyncio.sleep(1.5 * (attempt + 1) + random.random())
                continue
                
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"Item {index}: {e} after {elapsed:.2f}s - (attempt {attempt + 1}/{max_retries})")
            try:
                item['error'] = str(e)
            except Exception:
                pass
            
            if attempt == max_retries - 1:
                print(f"Item {index}: Max retries reached")
                return item, None
            
            await asyncio.sleep(1.5 * (attempt + 1) + random.random())
    
    return item, None

async def process_all_data(data, url, model_name, output_file, max_concurrent=320):
    client = AsyncOpenAI(
        base_url=f"http://{url}:8000/v1",
        api_key="EMPTY"
    )
    
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def generate_with_limit(item):
        async with semaphore:
            return await generate_async(model_name, item, client)
    
    tasks = []
    for item in data:
        task = asyncio.create_task(generate_with_limit(item))
        tasks.append(task)
    
    print(f"Created {len(tasks)} tasks, all submitted to server...")
    
    pbar = tqdm(total=len(tasks), desc="Processing")
    
    success_count = 0
    fail_count = 0
    
    failed_output_file = os.path.join(os.path.dirname(output_file), "rollout_failed.jsonl")
    
    with open(output_file, 'a', encoding='utf-8') as f, \
         open(failed_output_file, 'a', encoding='utf-8') as f_fail:
        for completed_task in asyncio.as_completed(tasks):
            try:
                item, result = await completed_task
                
                if result:
                    item['prediction'] = result
                    item.pop('messages', None)
                    f.write(json.dumps(item) + '\n')
                    f.flush()
                    success_count += 1
                else:
                    fail_count += 1
                    print(f"\nFailed to process item {item.get('index', 'unknown')}")
                    try:
                        f_fail.write(json.dumps(item) + '\n')
                        f_fail.flush()
                    except Exception:
                        pass
                    
                pbar.update(1)
                pbar.set_postfix({'success': success_count, 'failed': fail_count})
            
                
            except Exception as e:
                print(f"\nError processing completed task: {e}")
                fail_count += 1
                pbar.update(1)
                pbar.set_postfix({'success': success_count, 'failed': fail_count})
                continue
    
    pbar.close()
    print(f"\nProcessing complete! Success: {success_count}, Failed: {fail_count}")

def load_existing_indexes(path):
    if not os.path.exists(path):
        return set()
    idxs = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                idxs.add(str(obj['index'])+str(obj['dataset'])+str(obj['split']))
            except Exception:
                continue
    return idxs
 
async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str)
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--url", type=str)
    parser.add_argument("--resume", type=bool, default=True)
    parser.add_argument("--max_concurrent", type=int, default=32)
    args = parser.parse_args()

    datasets = args.datasets.split(",")
    data = []
    for dataset_name in datasets:
        dataset = build_dataset(dataset_name)
        print(f"Loading dataset: {dataset_name} with {len(dataset)} records")
        for i in range(len(dataset)):            
            messages = dataset.build_prompt(i)

            question = ""
            for message in messages:
                # for MathVision Thinking
                message['value'] = message['value'].replace("Hint: Please answer the question and provide the correct option letter, e.g., A, B, C, D, at the end.\nQuestion: ","").replace("Hint: Please answer the question and provide the final answer at the end.\nQuestion: ", "").strip()
                # for MathVerse
                message['value'] = message['value'].replace("Please directly answer the question and provide the correct option letter, e.g., A, B, C, D.", "").replace("please directly answer the question and provide the correct option letter, e.g., A, B, C, D.", "please think step by step and answer the question.").strip()
                # for MathVista
                message['value'] = message['value'].replace("Hint: Please answer the question requiring an integer answer and provide the final value, e.g., 1, 2, 3, at the end. Question: ", "")
                if message['type'] == 'text':
                    question = message['value']
                 
            data.append({
                "dataset": dataset_name,
                "index": i,
                "messages": messages,
                "question": question,
                "answer": dataset[i]['answer'],
                "split": dataset[i]['split'] if 'split' in dataset[i] else 'default'
            })
    
    model = os.path.basename(args.model_name)
    output_path = f"./outputs_mathv/{model}/rollout.jsonl"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Loaded {len(data)} records")
    
    if args.resume:
        existing_ids = load_existing_indexes(output_path)
        print(f"Found {len(existing_ids)} already processed records")

        data = [item for item in data if str(item['index'])+str(item['dataset'])+str(item['split']) not in existing_ids]
        print(f"Remaining {len(data)} records to process")
    else:
        os.remove(output_path) if os.path.exists(output_path) else None
        
    await process_all_data(data, args.url, args.model_name, output_path, max_concurrent=args.max_concurrent)
    
if __name__ == "__main__":
    asyncio.run(main())
            
            
    
        
        

