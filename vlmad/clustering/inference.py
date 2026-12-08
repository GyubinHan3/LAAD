import os
import tempfile
import json
import math
import logging
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)
from qwen_vl_utils import process_vision_info
import PIL
import requests
from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np

# leather_good_img = Image.open('/datasets2/mvtec/leather/test/good/000.png')
# leather_color_img = Image.open('/datasets2/mvtec/leather/test/color/000.png')
# leather_cut_img = Image.open('/datasets2/mvtec/leather/test/cut/000.png')
# leather_fold_img = Image.open('/datasets2/mvtec/leather/test/fold/000.png')
# leather_glue_img = Image.open('/datasets2/mvtec/leather/test/glue/000.png')
# leather_poke_img = Image.open('/datasets2/mvtec/leather/test/poke/000.png')

leather_good_img_path = '/datasets2/mvtec/leather/test/good/000.png'
leather_color_img_path = '/datasets2/mvtec/leather/test/color/000.png'
leather_cut_img_path = '/datasets2/mvtec/leather/test/cut/000.png'
leather_fold_img_path = '/datasets2/mvtec/leather/test/fold/000.png'
leather_glue_img_path = '/datasets2/mvtec/leather/test/glue/000.png'
leather_poke_img_path = '/datasets2/mvtec/leather/test/poke/000.png'

# leather_good_img_path = '/datasets2/mvtec/leather/test/good/001.png'
# leather_color_img_path = '/datasets2/mvtec/leather/test/good/002.png'
# leather_cut_img_path = '/datasets2/mvtec/leather/test/good/003.png'
# leather_fold_img_path = '/datasets2/mvtec/leather/test/glue/000.png'
# leather_glue_img_path = '/datasets2/mvtec/leather/test/glue/001.png'
# leather_poke_img_path = '/datasets2/mvtec/leather/test/glue/002.png'

# Define image paths for iteration
image_files = {
    "good": leather_good_img_path,
    "color": leather_color_img_path,
    "cut": leather_cut_img_path,
    "fold": leather_fold_img_path,
    "glue": leather_glue_img_path,
    "poke": leather_poke_img_path,
}

instruction = """And this is a photo of leather for anomaly detection, which should be brown with patterns and without any damage, flaw, defect, scratch, hole or broken part. 

Anomaly Types:

Color : The leather has discoloration, uneven shading, or unexpected color variations.

Cut : The leather surface has visible cuts, slits, or sharp-edged damage.

Fold : The leather has creases or folds that affect its smoothness.

Glue : Excess glue or adhesive residue is visible on the leather surface.

Poke : The leather has small punctures or holes.

Good : The leather is in perfect condition with notable visible defects compared to the reference image.

Determine whether this photo contains any anomalies or defects. If yes, then answer which anomalies are detected and give specific reasons. If no, classify it as 'Good' type.\n Note that in many cases, normal leather is not exactly same with reference image, so it is normal to have some differences."""

device='cuda:1'
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    device_map=device,
    low_cpu_mem_usage=False,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")

token_to_care = {}
# good_token_ids = [1661,18536,44781,71700,59569,7684,15216]
# color_token_ids = [1894,3423,6714,7889,7987,13441,21036,21481,33670,59154,1636,3478,9526,13108,15028]
# cut_token_ids = [10242,3931,15104,14376,22497,42221,41317,48715,19649,37666,62425]
# fold_token_ids = [11555,19961,47035,44742,60507,61187,60473,75536,91150]
# glue_token_ids = [37461,78115,8280,31541]
# poke_token_ids = [48098,51551,97626]

good_token_ids = [15216]
color_token_ids = [1636]
cut_token_ids = [37666]
fold_token_ids = [75536]
glue_token_ids = [31541]
poke_token_ids = [48098]

token_to_care['good'] = good_token_ids
token_to_care['color'] = color_token_ids
token_to_care['cut'] = cut_token_ids
token_to_care['fold'] = fold_token_ids
token_to_care['glue'] = glue_token_ids
token_to_care['poke'] = poke_token_ids

all_logits_data = {} # To store logits for all images and categories

# Main loop for iterative inference and visualization
for image_type, current_image_path in image_files.items():
    print(f"Processing image: {image_type} - {current_image_path}")

    messages = [
        {
            "role": "system",
            "content": "You are Expert Anomaly Detection Analyst, you are given a photo of normal leather and a photo of leather with potential anomaly, you need to determine whether and which anomaly type it belongs to.",
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "This is a photo of 'normal' leather."},
                {
                    "type": "image",
                    "image": '/datasets2/mvtec/leather/test/good/000.png',
                },
                {
                    "type": "image",
                    "image": current_image_path,
                },
                {"type": "text", "text": instruction},
            ],
        }
    ]
    
    # Preparation for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    text += "Given a close examination of the image, the image shows sign of Anomaly type: **"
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
            max_new_tokens=128, 
            output_attentions=True,
            return_dict_in_generate=True, 
            output_logits=True
        )
    
    # Extract logits for the first generated token
    if output.logits:
        first_token_logits = output.logits[0][0]

        # Store logit values for the current image
        current_image_category_logits = {}
        for category_name, specific_token_ids in token_to_care.items():
            if not specific_token_ids:
                print(f"Warning: No token IDs specified for category {category_name}. Storing NaN.")
                current_image_category_logits[category_name] = float('nan')
                continue
            token_id = specific_token_ids[0] # Assuming one token ID per category
            try:
                if 0 <= token_id < first_token_logits.shape[0]:
                    logit_value = first_token_logits[token_id].cpu().item()
                    current_image_category_logits[category_name] = logit_value
                else:
                    print(f"Warning: Token ID {token_id} for category {category_name} is out of vocab range ({first_token_logits.shape[0]}) for image {image_type}. Storing NaN.")
                    current_image_category_logits[category_name] = float('nan')
            except IndexError:
                print(f"Error accessing logit for token ID {token_id} (category {category_name}, image {image_type}). Storing NaN.")
                current_image_category_logits[category_name] = float('nan')
        all_logits_data[image_type] = current_image_category_logits

    else:
        print(f"No logits found in output for image: {image_type}. Storing NaNs for all categories.")
        current_image_category_logits = {}
        for category_name in token_to_care.keys():
            current_image_category_logits[category_name] = float('nan')
        all_logits_data[image_type] = current_image_category_logits

    generated_ids = output['sequences']
    current_output_text = processor.batch_decode(
        generated_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if current_output_text:
      print(f"Generated text for {image_type}: {current_output_text[0].split('<|im_start|>')[-1].split('<|im_end|>')[0]}")
    print("-" * 50)

    # Clean up GPU memory for the next iteration
    if 'first_token_logits' in locals(): # Derived from output['logits']
        del first_token_logits
    if 'generated_ids' in locals():      # Derived from output['sequences']
        del generated_ids
    if 'output' in locals():             # The dictionary holding sequences and logits
        del output
    if 'inputs' in locals():             # The input batch tensors
        del inputs
    
    torch.cuda.empty_cache() # Attempt to free up cached memory on the GPU

# Aggregated plotting after the loop
categories_labels = list(token_to_care.keys())
image_type_labels = list(image_files.keys())
num_categories = len(categories_labels)
num_image_types = len(image_type_labels)

x_indices = np.arange(num_categories)  # the label locations for categories (e.g., 0, 1, 2 for good, color, cut)
bar_total_width_for_group = 0.8  # How much space the bars for one category group should take
bar_width = bar_total_width_for_group / num_image_types

fig, ax = plt.subplots(figsize=(18, 10)) # Adjusted figsize

for j, img_type in enumerate(image_type_labels):
    # logits_for_this_img_type is a list: [logit_for_cat0, logit_for_cat1, ...]
    logits_for_this_img_type = [all_logits_data[img_type].get(cat_name, float('nan')) for cat_name in categories_labels]
    
    # Calculate offset for this image_type's bars within each category group
    # The j-th bar in a group (0-indexed)
    offset = (j - num_image_types / 2) * bar_width + bar_width / 2
    
    rects = ax.bar(x_indices + offset, logits_for_this_img_type, bar_width, label=f"{img_type} image")

    # Add text on bars
    for i, rect in enumerate(rects):
        height = rect.get_height()
        if not np.isnan(height):
            ax.text(rect.get_x() + rect.get_width() / 2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom' if height >= 0 else 'top', fontsize=7)

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Logit Value', fontsize=12)
ax.set_xlabel("Token Category (Logit is for this Category's Predefined Token)", fontsize=12)
ax.set_title('Aggregated Logit Values by Image Type and Token Category', fontsize=16)
ax.set_xticks(x_indices)
ax.set_xticklabels(categories_labels, rotation=45, ha="right", fontsize=10)
ax.legend(title="Image Type Evaluated", bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10)
ax.grid(True, axis='y', linestyle='--', alpha=0.7)

plt.tight_layout(rect=[0, 0, 0.85, 1]) # Adjust rect to make space for legend outside

plot_filename = "aggregated_logits_visualization.png"
plt.savefig(plot_filename)
print(f"Saved aggregated plot to {plot_filename}")
plt.close()


