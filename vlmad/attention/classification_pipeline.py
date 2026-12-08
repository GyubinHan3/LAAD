#!/usr/bin/env python3
"""Classification pipeline for Qwen2.5-VL anomaly detection.

This module provides a classification-focused pipeline that extracts logit scores
and confidence features for anomaly detection, similar to the clustering approach
but integrated with the qwen25vl_ad architecture.
"""

import os
import json
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from PIL import Image
import torch.nn.functional as F

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


class Qwen25VLClassificationPipeline:
    """Pipeline for classification-based anomaly detection using Qwen2.5-VL."""
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda",
        temperature: float = 1.0
    ):
        """Initialize the classification pipeline.
        
        Args:
            model_name: Name of the Qwen2.5-VL model to use
            device: Device to run the model on
            temperature: Temperature for logit scaling
        """
        self.device = device
        self.temperature = temperature
        
        # Load model and processor
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            device_map=device,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2"
        )
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model.eval()
        
    def extract_logits_and_features(
        self,
        image_path: str,
        prompt: str,
        reference_image_path: Optional[str] = None,
        keyword_to_token_ids: Optional[Dict[str, List[int]]] = None,
        max_new_tokens: int = 32,
        system_prompt: str = "You are an expert anomaly detection analyst.",
        model_prompt_suffix: str = "Upon a close examination, the image shows sign of Anomaly type: **"
    ) -> Dict[str, Any]:
        """Extract logits and confidence features from an image.
        
        Args:
            image_path: Path to the image to analyze
            prompt: Prompt describing the anomaly detection task
            reference_image_path: Optional path to reference normal image
            keyword_to_token_ids: Mapping of defect keywords to token IDs
            max_new_tokens: Maximum number of tokens to generate
            system_prompt: System prompt for the model
            model_prompt_suffix: Suffix to append to the prompt to guide generation
            
        Returns:
            Dictionary containing:
                - logits: Raw logit scores for each keyword
                - features: Confidence features (MSP, Energy, Logit_gap)
                - generated_text: Generated text response
                - raw_logits: Full logit tensor
        """
        # Prepare messages
        messages = [{"role": "system", "content": system_prompt}]
        
        user_content = []
        if reference_image_path:
            user_content.extend([
                {"type": "text", "text": f"This is a photo of 'good' sample."},
                {"type": "image", "image": reference_image_path},
            ])
        
        user_content.extend([
            {"type": "text", "text": prompt},
            {"type": "image", "image": image_path}
        ])
        
        messages.append({"role": "user", "content": user_content})
        
        # Apply chat template
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        ) + model_prompt_suffix
        
        # Process inputs
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.device)
        
        # Generate with logits
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                output_attentions=False,
                return_dict_in_generate=True,
                output_logits=True
            )
        
        # Extract first token logits (after generation prompt)
        if output.logits:
            first_token_logits = output.logits[0][0].float() / self.temperature
        else:
            raise ValueError("No logits found in model output")
            
        # Extract keyword-specific logits if mapping provided
        keyword_logits = {}
        if keyword_to_token_ids:
            for keyword, token_ids in keyword_to_token_ids.items():
                if token_ids and len(token_ids) > 0:
                    token_id = token_ids[0]  # Use first token ID
                    if 0 <= token_id < first_token_logits.shape[0]:
                        keyword_logits[keyword] = first_token_logits[token_id].cpu().item()
                    else:
                        keyword_logits[keyword] = float('nan')
                        
        # Calculate confidence features
        probs = F.softmax(first_token_logits, dim=-1)
        features = {
            'MSP': probs.max().cpu().item(),
            'Energy': -torch.logsumexp(first_token_logits, dim=-1).cpu().item()
        }
        
        # Calculate logit gap if Good keyword exists
        if 'Good' in keyword_logits and not np.isnan(keyword_logits['Good']):
            defect_logits = [v for k, v in keyword_logits.items() 
                           if k != 'Good' and not np.isnan(v)]
            if defect_logits:
                features['Logit_gap'] = keyword_logits['Good'] - max(defect_logits)
            else:
                features['Logit_gap'] = float('nan')
        else:
            features['Logit_gap'] = float('nan')
            
        # Get generated text
        generated_ids = output.sequences[0][inputs.input_ids.shape[1]:]
        generated_text = self.processor.decode(generated_ids, skip_special_tokens=True)
        
        return {
            'logits': keyword_logits,
            'features': features,
            'generated_text': generated_text,
            'raw_logits': first_token_logits
        }
        
    def process_batch(
        self,
        image_paths: List[str],
        prompt: str,
        reference_image_path: Optional[str] = None,
        keyword_to_token_ids: Optional[Dict[str, List[int]]] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Process a batch of images for classification.
        
        Args:
            image_paths: List of image paths to process
            prompt: Prompt for anomaly detection
            reference_image_path: Optional reference normal image
            keyword_to_token_ids: Mapping of keywords to token IDs
            **kwargs: Additional arguments for extract_logits_and_features
            
        Returns:
            List of result dictionaries for each image
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.extract_logits_and_features(
                    image_path=image_path,
                    prompt=prompt,
                    reference_image_path=reference_image_path,
                    keyword_to_token_ids=keyword_to_token_ids,
                    **kwargs
                )
                result['image_path'] = image_path
                result['error'] = None
            except Exception as e:
                result = {
                    'image_path': image_path,
                    'error': str(e),
                    'logits': {},
                    'features': {},
                    'generated_text': ''
                }
            results.append(result)
        return results
        
    def extract_with_prompt_variants(
        self,
        image_path: str,
        prompt_variants: List[Tuple[str, str]],
        reference_image_path: Optional[str] = None,
        keyword_to_token_ids: Optional[Dict[str, List[int]]] = None,
        category_name: str = "object",
        **kwargs
    ) -> Dict[str, Any]:
        """Extract features using multiple prompt variants and average results.
        
        Args:
            image_path: Path to image
            prompt_variants: List of (system_prompt, instruction_template) tuples
            reference_image_path: Optional reference image
            keyword_to_token_ids: Keyword to token ID mapping
            category_name: Name of the category being analyzed
            **kwargs: Additional arguments
            
        Returns:
            Dictionary with averaged logits and features
        """
        all_logits = []
        all_features = []
        
        for system_prompt, instruction_template in prompt_variants:
            # Format instruction with category-specific defect descriptions
            if "{}" in instruction_template:
                # Assuming the instruction template expects defect descriptions
                # This would need to be passed in or constructed based on category
                instruction = instruction_template
            else:
                instruction = instruction_template
                
            result = self.extract_logits_and_features(
                image_path=image_path,
                prompt=instruction,
                reference_image_path=reference_image_path,
                keyword_to_token_ids=keyword_to_token_ids,
                system_prompt=system_prompt,
                **kwargs
            )
            
            if result['logits']:
                all_logits.append(result['logits'])
            all_features.append(result['features'])
            
        # Average the results
        averaged_logits = {}
        if all_logits:
            keywords = all_logits[0].keys()
            for keyword in keywords:
                values = [logits[keyword] for logits in all_logits 
                         if not np.isnan(logits[keyword])]
                if values:
                    averaged_logits[keyword] = np.mean(values)
                else:
                    averaged_logits[keyword] = float('nan')
                    
        # Average features
        averaged_features = {}
        feature_names = all_features[0].keys()
        for feature in feature_names:
            values = [feat[feature] for feat in all_features 
                     if not np.isnan(feat[feature])]
            if values:
                averaged_features[feature] = np.mean(values)
            else:
                averaged_features[feature] = float('nan')
                
        return {
            'logits': averaged_logits,
            'features': averaged_features,
            'image_path': image_path,
            'num_variants': len(prompt_variants)
        }