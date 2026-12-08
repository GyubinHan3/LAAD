import os
import csv
import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)
from qwen_vl_utils import process_vision_info # Assuming this utility is available
import logging
from prompt import mvtec_ad_prompt
from find_token_ids import mvtec_key_ids_list
from tqdm import tqdm
import argparse
import itertools
import torch.nn.functional as F
import itertools
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Configuration ---

SYSTEM_PROMPT = "You are Expert Anomaly Detection Analyst, you are given a normal sample and a sample with potential anomaly, you need to determine whether and which anomaly type it belongs to."
INSTRUCTION_TEXT = """And this is a photo you need to classify for anomaly detection, which should be brown with patterns and without any damage, flaw, defect, scratch, hole or broken part. 

Anomaly Types:
{}
Determine whether this photo contains any anomalies or defects. If yes, then answer which anomalies are detected and give specific reasons. If no, classify it as 'Good' type."""


MODEL_PROMPT_SUFFIX = "Upon a close examination, the image shows sign of Anomaly type: **"

PROMPT_VARIANTS = [                                                       
    # (system_prompt, instruction_template)
    (
        "You are an expert anomaly-detection analyst.",                   
        """Inspect the following image. Anomaly types: {}\n
        Decide whether the sample is Good or which defect applies."""
    ),
    (
        "Act as a seasoned visual-inspection engineer.",                  
        """Below is a product photo. Possible defects: {}\n
        State the defect or return Good."""
    ),
    (
        "You are an experienced quality-control inspector.",              
        """Carefully classify this image. Defect categories:\n{}\n
        Reply with the defect name or Good."""
    ),
    (
        SYSTEM_PROMPT,                   
        INSTRUCTION_TEXT
    ),
]


def get_image_files(folder_path):
    """Scans a folder and its subfolders for common image files."""
    supported_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
    image_files = []
    
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(supported_extensions):
                image_files.append(os.path.join(root, file))
    
    return image_files

def main(mode='train', start=0, end=-2, device='cuda:0', temperature=1):
    model_name = 'Qwen/Qwen2.5-VL-3B-Instruct'
    logging.info(f"Using device: {device}")
    logging.info(f"Loading model: {model_name}")
    
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        device_map=device,
        low_cpu_mem_usage=False, # Consider True if CPU memory is an issue during loading
        torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2', #"eager",
    )
    processor = AutoProcessor.from_pretrained(model_name)
    model.eval() # Set model to evaluation mode
    scalar_features = ['MSP', 'Energy', 'Logit_gap']

    sliced_mvtec_ad_prompt = dict(itertools.islice(mvtec_ad_prompt.items(), start, end+1))
    for mvtec_key, mvtec_value in sliced_mvtec_ad_prompt.items():
        logging.info(f"Processing {mvtec_key} in {mode} mode")
        INPUT_IMAGE_FOLDER = f"/datasets2/mvtec/{mvtec_key}/{mode}"
        REFERENCE_NORMAL_IMAGE_PATH = f"/datasets2/mvtec/{mvtec_key}/train/good/000.png"
        OUTPUT_CSV_FILE = f"logits_mvtec_{mvtec_key}_{mode}.csv"
        if os.path.exists(OUTPUT_CSV_FILE):
            logging.info(f"Skipping {mvtec_key} in {mode} mode because it already exists")
            continue
        token_to_care = mvtec_key_ids_list[mvtec_key]

        #remove duplicate if the first token is the same
        seen = set()
        token_to_care = {k: v for k, v in token_to_care.items() if  v[0] not in seen and not seen.add(v[0])}

        categories_order = list(token_to_care.keys())
        logging.info(f"categories_order: {categories_order} | scolar_features: {scalar_features}")
        logging.info(f"Scanning for images in: {INPUT_IMAGE_FOLDER}")
        query_image_paths = get_image_files(INPUT_IMAGE_FOLDER)
        if not query_image_paths:
            logging.warning(f"No images found in {INPUT_IMAGE_FOLDER}. Exiting.")
            return

        logging.info(f"Found {len(query_image_paths)} images to process.")

        results_data = []
        

        # sample 
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": REFERENCE_NORMAL_IMAGE_PATH},
                    {"type": "text", "text": "This is a photo of 'normal' leather."},
                    {"type": "image", "image": query_image_paths[0]}, # Query image
                    {"type": "text", "text": INSTRUCTION_TEXT.format(mvtec_value)}, # Instruction text after normal image
                ],
            }
        ]

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        logging.info(f"sample prompt format: {text}")

        for i, query_image_path in enumerate(tqdm(query_image_paths)):
            try:
                # Ensure reference and query images can be opened (basic check)
                # Actual image loading for model is handled by processor/process_vision_info
                Image.open(REFERENCE_NORMAL_IMAGE_PATH).convert("RGB")
                Image.open(query_image_path).convert("RGB")

                logits_list = []
                for sys_prompt, instr_tpl in PROMPT_VARIANTS:
                    messages = [                                              
                        {"role": "system", "content": sys_prompt},            
                        {                                                     
                            "role": "user",
                            "content": [
                                { "type":"text",
                                "text": f"This is a photo of 'good' {mvtec_key}."},
                                { "type":"image", "image": REFERENCE_NORMAL_IMAGE_PATH},
                                { "type":"text",
                                "text": instr_tpl.format(mvtec_value)},
                                { "type":"image", "image": query_image_path},
                            ],
                        },
                    ]  

                    text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    ) + MODEL_PROMPT_SUFFIX
                    
                    image_inputs, video_inputs = process_vision_info(messages)
                    inputs = processor(
                        text=[text],
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt",
                    )
                    inputs = inputs.to(device)

                    with torch.no_grad():
                        output = model.generate(
                            **inputs,
                            max_new_tokens=32, # Can be adjusted
                            output_attentions=False, # Not needed for logits
                            return_dict_in_generate=True,
                            output_logits=True
                        )
                    if output.logits:
                        logits_list.append(output.logits[0][0].float()/temperature)
                    
                    del output, inputs
                    torch.cuda.empty_cache()
                # If no run produced logits, fall back to NaNs -------------------
                if not logits_list:
                    logging.warning(f"No logits found in output for image: {query_image_path}. Storing NaNs.")                                           
                    current_logits = {name: float('nan')
                                    for name in itertools.chain(categories_order, scalar_features)}
                else:                                                         
                    avg_logits = torch.stack(logits_list).mean(dim=0)         
                
                    current_logits = {}
                
                    # --------- (A) category-specific logits ----------------------
                    for cname in categories_order:
                        tid = token_to_care[cname][0]
                        current_logits[cname] = (
                            avg_logits[tid].cpu().item()
                            if 0 <= tid < avg_logits.shape[0] else float('nan')
                        )

                    # --------- (B) scalar confidence features --------------------
                    probs = F.softmax(avg_logits, dim=-1)
                    current_logits['MSP']    = probs.max().cpu().item()
                    current_logits['Energy'] = (-torch.logsumexp(avg_logits, dim=-1).cpu().item())
                    current_logits['Logit_gap'] = current_logits['Good'] - max(current_logits[c] for c in categories_order if c != 'Good')
                
                
                row_data = ([query_image_path] + [current_logits.get(cat, float('nan')) for cat in categories_order] + [current_logits.get(s,   float('nan')) for s in scalar_features])
                results_data.append(row_data)

            except FileNotFoundError as e:
                logging.error(f"File not found: {e}. Skipping this image.")
                row_data = [query_image_path] + [float('nan')] * len(categories_order) # Add NaNs for this row
                results_data.append(row_data)
            except Exception as e:
                logging.error(f"An error occurred while processing {query_image_path}: {e}")
                row_data = [query_image_path] + [float('nan')] * len(categories_order) # Add NaNs for this row
                results_data.append(row_data)
            finally:
                # Clean up GPU memory
                if 'output' in locals(): del output
                if 'inputs' in locals(): del inputs
                torch.cuda.empty_cache()

        # Write results to CSV
        logging.info(f"Writing results to {OUTPUT_CSV_FILE}")
        header = ['ImagePath'] + [f'{cat}_logit' for cat in categories_order] + scalar_features + ['label']

        ##for each row in the dataframe, if the 'ImagePath' contains 'good', add a new column 'label' with the value 'normal', else add 'anomaly'
        for row in results_data:
            if 'good' in row[0]:
                row.append('normal')
            else:
                row.append('anomaly')

        with open(OUTPUT_CSV_FILE, 'w', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(header)
            csv_writer.writerows(results_data)
    
    logging.info("Processing complete.")

if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('-s', type=str, default='0')
    args.add_argument('-e', type=str, default='-1')
    args.add_argument('--device', type=str, default='cuda:1')
    args.add_argument('--temperature', type=float, default=1)
    args = args.parse_args()
    main(mode='test', start=int(args.s), end=int(args.e), device=args.device, temperature=args.temperature)
    main(mode='train', start=int(args.s), end=int(args.e), device=args.device, temperature=args.temperature) 