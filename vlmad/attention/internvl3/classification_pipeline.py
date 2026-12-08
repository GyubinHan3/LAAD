#!/usr/bin/env python3
"""Classification pipeline for InternVL3 anomaly detection.

This module provides a classification-focused pipeline that extracts logit scores
and confidence features for anomaly detection using InternVL3.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..base import BaseClassificationPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InternVL3ClassificationPipeline(BaseClassificationPipeline):
    """Pipeline for classification-based anomaly detection using InternVL3.

    This pipeline extracts logit scores and confidence features rather than
    attention maps, which is more efficient for pure classification tasks.
    """

    def __init__(
        self,
        model_name: str = "OpenGVLab/InternVL3_5-4B",
        device: str = "cuda",
        temperature: float = 1.0,
        max_tiles: int = 12,
    ):
        """Initialize the classification pipeline.

        Args:
            model_name: Name of the InternVL3 model to use
            device: Device to run the model on
            temperature: Temperature for logit scaling
            max_tiles: Maximum number of tiles for dynamic resolution
        """
        super().__init__(
            model_name=model_name,
            device=device,
            temperature=temperature,
        )
        self.max_tiles = max_tiles
        self.setup_model()

    def setup_model(self) -> None:
        """Load and configure the InternVL3 model."""
        from transformers import AutoModel, AutoTokenizer

        logger.info(f"Loading InternVL3 model: {self.model_name}")

        self.model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            device_map=self.device if self.device != "cpu" else "auto",
            trust_remote_code=True,
            use_flash_attn=True,  # Use flash attention for efficiency in classification
            cache_dir=getattr(self, "cache_dir", None),
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            cache_dir=getattr(self, "cache_dir", None),
        )

        self.model.eval()
        logger.info("InternVL3 model loaded successfully")

    # InternVL3 special token IDs
    IMG_START_TOKEN_ID = 151669  # <img>
    IMG_END_TOKEN_ID = 151670  # </img>
    IMG_CONTEXT_TOKEN_ID = 151671  # <IMG_CONTEXT>
    IMAGE_TOKEN_START = 27  # '<' character token
    IMAGE_TOKEN_MID = 1805  # 'image' token

    def extract_logits_and_features(
        self,
        image_path: str,
        prompt: str,
        reference_image_path: Optional[str] = None,
        keyword_to_token_ids: Optional[Dict[str, List[int]]] = None,
        max_new_tokens: int = 32,
        system_prompt: str = "You are an expert anomaly detection analyst.",
        model_prompt_suffix: str = "Upon a close examination, the image shows sign of Anomaly type: **",
    ) -> Dict[str, Any]:
        """Extract logits and confidence features from an image.

        Uses a two-pass approach:
        1. Generate text using chat() method (reliable)
        2. Forward pass with proper image token expansion to extract logits

        Args:
            image_path: Path to the image to analyze
            prompt: Prompt describing the anomaly detection task
            reference_image_path: Optional path to reference normal image
            keyword_to_token_ids: Mapping of defect keywords to token IDs
            max_new_tokens: Maximum number of tokens to generate
            system_prompt: System prompt for the model
            model_prompt_suffix: Suffix to append to the prompt

        Returns:
            Dictionary containing logits, features, and generated text
        """
        # Build the full prompt
        full_prompt = f"{prompt}\n{model_prompt_suffix}"

        # Initialize outputs
        generated_text = ""
        first_token_logits = None
        keyword_logits = {}
        features = {"MSP": 0.5, "Energy": 0.0, "Logit_gap": float("nan")}

        # Load and preprocess image
        pixel_values = self._load_and_preprocess_image(image_path)
        num_tiles = pixel_values.shape[0]

        # Step 1: Generate text using chat() method (reliable)
        try:
            if hasattr(self.model, "chat"):
                response, _ = self.model.chat(
                    self.tokenizer,
                    pixel_values,
                    full_prompt,
                    generation_config=dict(
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    ),
                    history=None,
                    return_history=True,
                )
                generated_text = response
            else:
                logger.warning("Model does not have chat() method, using manual generation")
                generated_text = ""
        except Exception as e:
            logger.error(f"Chat generation failed: {e}")
            generated_text = ""

        # Step 2: Forward pass to extract logits with proper image token handling
        try:
            # Build the conversation
            conversation = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            conversation += f"<|im_start|>user\n<image>\n{full_prompt}<|im_end|>\n"
            conversation += "<|im_start|>assistant\n"

            # Tokenize
            input_ids = self.tokenizer(conversation, return_tensors="pt").input_ids.to(self.device)
            input_ids_list = input_ids[0].tolist()

            # Find the position of '<image>' tokens (pattern: '<' + 'image' = tokens 27, 1805)
            start_pos = -1
            for i in range(len(input_ids_list) - 1):
                if (
                    input_ids_list[i] == self.IMAGE_TOKEN_START
                    and input_ids_list[i + 1] == self.IMAGE_TOKEN_MID
                ):
                    start_pos = i
                    break

            if start_pos < 0:
                raise ValueError("Could not find <image> placeholder in input")

            # The <image> pattern is 3 tokens: '<' + 'image' + '>\\n' or similar
            end_pos = start_pos + 3

            # Calculate total image tokens needed
            num_image_tokens = self.model.num_image_token * num_tiles

            # Build expanded input_ids with IMG_CONTEXT tokens
            new_ids = input_ids_list[:start_pos]
            new_ids.append(self.IMG_START_TOKEN_ID)  # <img>
            new_ids.extend([self.IMG_CONTEXT_TOKEN_ID] * num_image_tokens)  # <IMG_CONTEXT> * N
            new_ids.append(self.IMG_END_TOKEN_ID)  # </img>
            new_ids.extend(input_ids_list[end_pos:])

            input_ids_expanded = torch.tensor([new_ids], device=self.device, dtype=torch.long)

            # Do forward pass to get logits
            with torch.no_grad():
                # Get vision features
                vit_embeds = self.model.extract_feature(pixel_values)
                # Flatten to [1, num_tiles*num_image_token, hidden_size]
                vit_embeds_flat = vit_embeds.reshape(1, -1, vit_embeds.shape[-1])

                # Get text embeddings
                text_embeds = self.model.language_model.get_input_embeddings()(input_ids_expanded)

                # Find positions of IMG_CONTEXT tokens
                img_context_mask = input_ids_expanded == self.IMG_CONTEXT_TOKEN_ID
                img_context_positions = img_context_mask.squeeze().nonzero().squeeze()

                # Replace text embeddings at image positions with vision embeddings
                input_embeds = text_embeds.clone()
                input_embeds[0, img_context_positions] = vit_embeds_flat[0]

                # Create attention mask
                attention_mask = torch.ones_like(input_ids_expanded)

                # Forward through language model
                outputs = self.model.language_model(
                    inputs_embeds=input_embeds,
                    attention_mask=attention_mask,
                    return_dict=True,
                )

                if hasattr(outputs, "logits") and outputs.logits is not None:
                    # Get logits at the last position (predicting first generated token)
                    first_token_logits = outputs.logits[0, -1, :].float() / self.temperature

            # Extract features and keyword logits if we got logits
            if first_token_logits is not None:
                # Calculate confidence features from logits
                probs = F.softmax(first_token_logits, dim=-1)
                features = {
                    "MSP": probs.max().cpu().item(),
                    "Energy": -torch.logsumexp(first_token_logits, dim=-1).cpu().item(),
                }

                # Extract keyword-specific logits if mapping provided
                if keyword_to_token_ids:
                    for keyword, token_ids in keyword_to_token_ids.items():
                        if token_ids and len(token_ids) > 0:
                            token_id = token_ids[0]  # Use first token ID
                            if 0 <= token_id < first_token_logits.shape[0]:
                                keyword_logits[keyword] = first_token_logits[token_id].cpu().item()
                            else:
                                keyword_logits[keyword] = float("nan")

                # Calculate logit gap if Good keyword exists
                if "Good" in keyword_logits and not np.isnan(
                    keyword_logits.get("Good", float("nan"))
                ):
                    defect_logits = [
                        v for k, v in keyword_logits.items() if k != "Good" and not np.isnan(v)
                    ]
                    if defect_logits:
                        features["Logit_gap"] = keyword_logits["Good"] - max(defect_logits)
                    else:
                        features["Logit_gap"] = float("nan")
                else:
                    features["Logit_gap"] = float("nan")

        except Exception as e:
            import traceback

            logger.warning(f"Forward pass for logits failed: {e}")
            logger.debug(f"Traceback: {traceback.format_exc()}")

            # Fallback: use text-based detection if we have generated text
            if keyword_to_token_ids and generated_text:
                for keyword in keyword_to_token_ids.keys():
                    # Binary indicator based on keyword presence
                    if keyword.lower() in generated_text.lower():
                        keyword_logits[keyword] = 1.0
                    else:
                        keyword_logits[keyword] = 0.0

        return {
            "logits": keyword_logits,
            "features": features,
            "generated_text": generated_text,
            "raw_logits": first_token_logits,
        }

    def _load_and_preprocess_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess image for InternVL3.

        Args:
            image_path: Path to the image

        Returns:
            Preprocessed pixel values tensor
        """
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode

        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)
        TILE_SIZE = 448

        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        # Calculate tile configuration
        from .token_mapper import calculate_num_tiles

        num_tiles_w, num_tiles_h, total_tiles = calculate_num_tiles(
            width, height, max_tiles=self.max_tiles
        )

        # Build transform
        transform = T.Compose(
            [
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize((TILE_SIZE, TILE_SIZE), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        # Resize and split into tiles
        target_w = num_tiles_w * TILE_SIZE
        target_h = num_tiles_h * TILE_SIZE
        image_resized = image.resize((target_w, target_h), Image.BICUBIC)

        tiles = []
        for row in range(num_tiles_h):
            for col in range(num_tiles_w):
                x0 = col * TILE_SIZE
                y0 = row * TILE_SIZE
                tile = image_resized.crop((x0, y0, x0 + TILE_SIZE, y0 + TILE_SIZE))
                tiles.append(transform(tile))

        # Add thumbnail
        thumbnail = image.resize((TILE_SIZE, TILE_SIZE), Image.BICUBIC)
        tiles.append(transform(thumbnail))

        # Stack tiles
        pixel_values = torch.stack(tiles).to(self.device, dtype=torch.bfloat16)

        return pixel_values

    def _build_conversation(self, system_prompt: str, user_prompt: str, image_path: str) -> str:
        """Build conversation string in InternVL3 format.

        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            image_path: Path to image

        Returns:
            Formatted conversation string
        """
        # InternVL3 uses a specific format with image placeholder
        conversation = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        conversation += f"<|im_start|>user\n<image>\n{user_prompt}<|im_end|>\n"
        conversation += "<|im_start|>assistant\n"
        return conversation

    def _prepare_inputs(self, conversation: str, image: Image.Image) -> Dict[str, torch.Tensor]:
        """Prepare model inputs from conversation and image.

        Args:
            conversation: Formatted conversation string
            image: PIL Image

        Returns:
            Dictionary of model inputs
        """
        # Tokenize text
        inputs = self.tokenizer(conversation, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Process image if the model has a vision component
        if hasattr(self.model, "img2emb") or hasattr(self.model, "vision_model"):
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode

            # Standard ImageNet normalization
            IMAGENET_MEAN = (0.485, 0.456, 0.406)
            IMAGENET_STD = (0.229, 0.224, 0.225)

            transform = T.Compose(
                [
                    T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )

            pixel_values = transform(image).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
            inputs["pixel_values"] = pixel_values

        return inputs

    def classify_image(
        self,
        image_path: str,
        defect_types: List[str],
        category_name: str = "object",
    ) -> Dict[str, Any]:
        """Classify an image for defect detection.

        Args:
            image_path: Path to image
            defect_types: List of possible defect types
            category_name: Name of the object category

        Returns:
            Dictionary with classification results
        """
        # Build prompt listing defect types
        defect_list = ", ".join(defect_types)
        prompt = f"""Examine this {category_name} image carefully.
Possible defect types are: {defect_list}, or Good (no defect).
What type of defect, if any, is present in this image?"""

        # Use chat for classification
        if hasattr(self.model, "chat"):
            response, _ = self.model.chat(
                self.tokenizer,
                image_path,
                prompt,
                generation_config=dict(max_new_tokens=64, do_sample=False),
            )
        else:
            response = ""

        # Parse response to extract defect type
        detected_defect = "unknown"
        response_lower = response.lower()

        if "good" in response_lower or "no defect" in response_lower:
            detected_defect = "Good"
        else:
            for defect in defect_types:
                if defect.lower() in response_lower:
                    detected_defect = defect
                    break

        return {
            "image_path": image_path,
            "detected_defect": detected_defect,
            "raw_response": response,
            "category": category_name,
        }

    def extract_with_prompt_variants(
        self,
        image_path: str,
        prompt_variants: List[Tuple[str, str]],
        reference_image_path: Optional[str] = None,
        keyword_to_token_ids: Optional[Dict[str, List[int]]] = None,
        category_name: str = "object",
        **kwargs,
    ) -> Dict[str, Any]:
        """Extract features using multiple prompt variants.

        Args:
            image_path: Path to image
            prompt_variants: List of (system_prompt, instruction_template) tuples
            reference_image_path: Optional reference image
            keyword_to_token_ids: Keyword to token ID mapping
            category_name: Name of the category
            **kwargs: Additional arguments

        Returns:
            Dictionary with averaged results
        """
        all_results = []

        for system_prompt, instruction_template in prompt_variants:
            result = self.extract_logits_and_features(
                image_path=image_path,
                prompt=instruction_template,
                reference_image_path=reference_image_path,
                keyword_to_token_ids=keyword_to_token_ids,
                system_prompt=system_prompt,
                **kwargs,
            )
            all_results.append(result)

        # Aggregate results
        all_logits = [r["logits"] for r in all_results if r["logits"]]
        all_features = [r["features"] for r in all_results]

        # Average logits
        averaged_logits = {}
        if all_logits:
            keywords = all_logits[0].keys()
            for keyword in keywords:
                values = [logit[keyword] for logit in all_logits if keyword in logit]
                averaged_logits[keyword] = np.mean(values) if values else 0.0

        # Average features
        averaged_features = {}
        if all_features:
            for feature in all_features[0].keys():
                values = [f[feature] for f in all_features]
                averaged_features[feature] = np.mean(values)

        return {
            "logits": averaged_logits,
            "features": averaged_features,
            "image_path": image_path,
            "num_variants": len(prompt_variants),
        }
