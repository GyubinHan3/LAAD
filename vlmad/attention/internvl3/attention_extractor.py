#!/usr/bin/env python3
"""Attention extraction for InternVL3 using forward hooks.

InternVL3 does NOT natively support output_attentions in its vision encoder.
We use forward hooks to capture attention weights from the language model's
attention layers during inference.

Key characteristics:
- Uses InternVLChatModel with trust_remote_code=True
- Vision encoder: InternViT (no native attention output)
- Language model: InternLM3 or Qwen2.5 (supports attention output)
- Token IDs: <img> (151665), </img> (151666), <IMG_CONTEXT> (151667)
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
from scipy.stats import entropy as scipy_entropy

from ..base import BaseAttentionExtractor
from .token_mapper import (
    TILE_SIZE,
    TOKEN_GRID_SIZE,
    TOKENS_PER_TILE,
    calculate_num_tiles,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# InternVL3 special token IDs
IMG_START_TOKEN_ID = 151665  # <img>
IMG_END_TOKEN_ID = 151666  # </img>
IMG_CONTEXT_TOKEN_ID = 151667  # <IMG_CONTEXT>


class InternVL3AttentionExtractor(BaseAttentionExtractor):
    """Attention extractor for InternVL3 using forward hooks.

    Since InternVL3's vision encoder does not support output_attentions,
    we extract attention from the language model's self-attention layers
    using forward hooks. This captures the cross-modal attention between
    generated tokens and image tokens.
    """

    def __init__(
        self,
        model_name: str = "OpenGVLab/InternVL3_5-4B",
        device: str = "cuda",
        cache_dir: Optional[str] = None,
        sum_threshold: float = 0.1,
        entropy_threshold: float = 5.0,
        max_tiles: int = 12,
    ):
        """Initialize the InternVL3 attention extractor.

        Args:
            model_name: Name of the InternVL3 model
            device: Device to run on
            cache_dir: Directory for model cache
            sum_threshold: Minimum attention sum threshold
            entropy_threshold: Maximum entropy threshold
            max_tiles: Maximum number of tiles for dynamic resolution
        """
        super().__init__(
            model_name=model_name,
            device=device,
            cache_dir=cache_dir,
            sum_threshold=sum_threshold,
            entropy_threshold=entropy_threshold,
        )
        self.max_tiles = max_tiles
        self.hooks: List[Any] = []
        self.attention_storage: List[Dict] = []
        self.setup_model()

    @property
    def tile_size(self) -> int:
        """Size of each tile in pixels."""
        return TILE_SIZE

    @property
    def tokens_per_tile(self) -> int:
        """Number of tokens per tile after pixel unshuffle."""
        return TOKENS_PER_TILE

    @property
    def token_grid_size(self) -> int:
        """Size of token grid per tile (sqrt of tokens_per_tile)."""
        return TOKEN_GRID_SIZE

    @property
    def patch_size(self) -> int:
        """Patch size in pixels (required by BaseAttentionExtractor).

        InternVL3 uses 14x14 patches before pixel unshuffle.
        """
        from .token_mapper import PATCH_SIZE

        return PATCH_SIZE

    @property
    def merge_size(self) -> int:
        """Merge size (required by BaseAttentionExtractor).

        InternVL3 uses pixel unshuffle with 0.5 ratio, effectively
        merging 2x2 patches into one token.
        """
        return 2  # 28 / 14 = 2 (pixels_per_token / patch_size)

    @property
    def image_start_token_id(self) -> int:
        return IMG_START_TOKEN_ID

    @property
    def image_end_token_id(self) -> int:
        return IMG_END_TOKEN_ID

    @property
    def image_context_token_id(self) -> int:
        return IMG_CONTEXT_TOKEN_ID

    def setup_model(self) -> None:
        """Load InternVL3 model with trust_remote_code and eager attention."""
        from transformers import AutoModel, AutoTokenizer

        logger.info(f"Loading InternVL3 model: {self.model_name}")

        # InternVL3 requires trust_remote_code=True
        self.model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            device_map=self.device if self.device != "cpu" else "auto",
            trust_remote_code=True,
            use_flash_attn=False,  # Disable flash attention for attention extraction
            cache_dir=self.cache_dir,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        )
        # Alias for interface consistency with base class
        self.processor = self.tokenizer

        self.model.eval()
        logger.info("InternVL3 model loaded successfully")

    def setup_attention_hooks(self) -> None:
        """Register forward hooks on language model attention layers."""
        self.attention_storage = []
        self.hooks = []

        def make_hook(layer_name: str):
            def hook(module, inputs, output):
                # The attention layer typically returns (attn_output, attn_weights, ...)
                # or just attn_output depending on configuration
                if isinstance(output, tuple) and len(output) >= 2:
                    attn_weights = output[1]
                    if attn_weights is not None:
                        self.attention_storage.append(
                            {
                                "layer": layer_name,
                                "weights": attn_weights.detach().cpu(),
                            }
                        )

            return hook

        # Find and hook attention layers in the language model
        # InternVL3 uses different backends (InternLM, Qwen2.5)
        lm = getattr(self.model, "language_model", None)
        if lm is None:
            logger.warning("Could not find language_model attribute")
            return

        for name, module in lm.named_modules():
            # Look for self-attention layers
            if any(attn_name in name.lower() for attn_name in ["self_attn", "attention", "attn"]):
                # Only hook the actual attention computation module
                if hasattr(module, "forward") and not any(
                    x in name for x in ["layernorm", "ln", "norm", "proj", "mlp"]
                ):
                    hook = module.register_forward_hook(make_hook(name))
                    self.hooks.append(hook)
                    logger.debug(f"Registered hook on: {name}")

        logger.info(f"Registered {len(self.hooks)} attention hooks")

    def remove_attention_hooks(self) -> None:
        """Remove all registered forward hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.attention_storage = []

    def get_image_token_info(self, input_ids: torch.Tensor) -> Tuple[int, int, int]:
        """
        Find start and end positions of image tokens in input.

        InternVL3 uses: <img><IMG_CONTEXT>...<IMG_CONTEXT></img>

        Args:
            input_ids: Token IDs tensor

        Returns:
            Tuple of (start_pos, end_pos, num_image_tokens)
        """
        ids = input_ids.cpu().tolist()

        # Find <img> and </img> positions
        img_start = None
        img_end = None

        for i, token_id in enumerate(ids):
            if token_id == IMG_START_TOKEN_ID:
                img_start = i
            elif token_id == IMG_END_TOKEN_ID:
                img_end = i
                break

        if img_start is None or img_end is None:
            # Try to find IMG_CONTEXT tokens directly
            context_positions = [i for i, t in enumerate(ids) if t == IMG_CONTEXT_TOKEN_ID]
            if context_positions:
                return context_positions[0], context_positions[-1] + 1, len(context_positions)
            return 0, 0, 0

        # Image tokens are between <img> and </img> (exclusive of markers)
        # The IMG_CONTEXT tokens are the actual image tokens
        return img_start + 1, img_end, img_end - img_start - 1

    def preprocess_image(self, image_path: str) -> Tuple[torch.Tensor, int, int, int]:
        """
        Preprocess image using InternVL3's dynamic resolution.

        Args:
            image_path: Path to image

        Returns:
            Tuple of (pixel_values, num_tiles_w, num_tiles_h, total_tiles)
        """
        import torchvision.transforms as T
        from PIL import Image
        from torchvision.transforms.functional import InterpolationMode

        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)

        # Load image
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        # Calculate optimal tile configuration
        num_tiles_w, num_tiles_h, total_tiles = calculate_num_tiles(
            width, height, max_tiles=self.max_tiles
        )

        # Build transform
        transform = T.Compose(
            [
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize(
                    (self.tile_size, self.tile_size),
                    interpolation=InterpolationMode.BICUBIC,
                ),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        # Resize and split into tiles
        target_w = num_tiles_w * self.tile_size
        target_h = num_tiles_h * self.tile_size
        image_resized = image.resize((target_w, target_h), Image.BICUBIC)

        tiles = []
        for row in range(num_tiles_h):
            for col in range(num_tiles_w):
                x0 = col * self.tile_size
                y0 = row * self.tile_size
                tile = image_resized.crop((x0, y0, x0 + self.tile_size, y0 + self.tile_size))
                tiles.append(transform(tile))

        # Add thumbnail (downscaled full image)
        thumbnail = image.resize((self.tile_size, self.tile_size), Image.BICUBIC)
        tiles.append(transform(thumbnail))

        # Stack tiles
        pixel_values = torch.stack(tiles).to(self.device, dtype=torch.bfloat16)

        return pixel_values, num_tiles_w, num_tiles_h, total_tiles

    def extract_attention(
        self,
        image_path: str,
        prompt: str,
        max_new_tokens: int = 128,
        system_prompt: str = "You are an expert image analyst.",
    ) -> Dict[str, Any]:
        """
        Extract attention during text generation using two-step approach.

        Step 1: Generate text WITHOUT hooks (avoids tensor size mismatch during
                autoregressive generation where KV cache grows each step)
        Step 2: Run single forward pass with full sequence to extract attention

        Args:
            image_path: Path to input image
            prompt: Text prompt
            max_new_tokens: Maximum tokens to generate
            system_prompt: System prompt for the model

        Returns:
            Dictionary with attentions, generated text, and tile info
        """
        from PIL import Image

        # Load image
        image = Image.open(image_path).convert("RGB")
        original_size = image.size

        # Preprocess image to get pixel_values tensor
        pixel_values, num_tiles_w, num_tiles_h, total_tiles = self.preprocess_image(image_path)

        # Step 1: Generate text WITHOUT hooks
        # This avoids tensor size mismatch during autoregressive generation
        generated_text, generated_tokens, generated_ids, input_ids = self._generate_text(
            pixel_values, prompt, max_new_tokens
        )

        # Step 2: Extract attention via single forward pass with full sequence
        attentions = self._extract_attention_via_hooks(pixel_values, input_ids, generated_ids)

        return {
            "attentions": attentions,
            "generated_text": generated_text,
            "generated_tokens": generated_tokens,
            "generated_ids": generated_ids,
            "tile_info": {
                "num_tiles_w": num_tiles_w,
                "num_tiles_h": num_tiles_h,
                "total_tiles": total_tiles,
                "tokens_per_tile": self.tokens_per_tile,
            },
            "original_size": original_size,
        }

    def _generate_text(
        self,
        pixel_values: torch.Tensor,
        prompt: str,
        max_new_tokens: int,
    ) -> Tuple[str, List[str], List[int], torch.Tensor]:
        """
        Generate text using model.chat() without attention hooks.

        Args:
            pixel_values: Preprocessed image tensor
            prompt: Text prompt
            max_new_tokens: Maximum tokens to generate

        Returns:
            Tuple of (generated_text, generated_tokens, generated_ids, input_ids)
        """
        # Build the query to get input_ids for later attention extraction
        num_patches = pixel_values.shape[0]
        IMG_START_TOKEN = "<img>"
        IMG_END_TOKEN = "</img>"
        IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"

        # Replicate chat() method's query building
        question = f"<image>\n{prompt}"

        # Set img_context_token_id (required by generate())
        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

        # Get conversation template
        from transformers import AutoConfig

        # Import conversation template helper
        try:
            from transformers_modules.OpenGVLab.InternVL3_5_hyphen_4B.conversation import (
                get_conv_template,
            )
        except ImportError:
            # Fallback: use model's internal method
            template = self.model.conv_template
            template.messages = []
            template.system_message = self.model.system_message
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()

            # Replace <image> with actual image tokens
            image_tokens = (
                IMG_START_TOKEN
                + IMG_CONTEXT_TOKEN * self.model.num_image_token * num_patches
                + IMG_END_TOKEN
            )
            query = query.replace("<image>", image_tokens, 1)

            # Get input_ids
            model_inputs = self.tokenizer(query, return_tensors="pt")
            input_ids = model_inputs["input_ids"].to(self.device)
        else:
            template = get_conv_template(self.model.template)
            template.system_message = self.model.system_message
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()

            # Replace <image> with actual image tokens
            image_tokens = (
                IMG_START_TOKEN
                + IMG_CONTEXT_TOKEN * self.model.num_image_token * num_patches
                + IMG_END_TOKEN
            )
            query = query.replace("<image>", image_tokens, 1)

            # Get input_ids
            model_inputs = self.tokenizer(query, return_tensors="pt")
            input_ids = model_inputs["input_ids"].to(self.device)

        # Generate using model.chat() - no hooks, clean generation
        with torch.no_grad():
            response, _ = self.model.chat(
                self.tokenizer,
                pixel_values,
                prompt,
                generation_config=dict(
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                ),
                history=None,
                return_history=True,
            )

        generated_text = response
        generated_tokens = self.tokenizer.tokenize(response)
        generated_ids = self.tokenizer.encode(response, add_special_tokens=False)

        return generated_text, generated_tokens, generated_ids, input_ids

    def _extract_attention_via_hooks(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        generated_ids: List[int],
    ) -> List[torch.Tensor]:
        """
        Extract attention via single forward pass with hooks.

        Runs a single forward pass with the full sequence (input + generated)
        to extract attention weights. This avoids the tensor size mismatch
        that occurs during autoregressive generation.

        Args:
            pixel_values: Preprocessed image tensor
            input_ids: Input token IDs (before generation)
            generated_ids: Generated token IDs

        Returns:
            List of attention tensors per layer
        """
        # Build full sequence: input_ids + generated_ids
        gen_ids_tensor = torch.tensor([generated_ids], device=self.device)
        full_ids = torch.cat([input_ids, gen_ids_tensor], dim=1)
        attention_mask = torch.ones_like(full_ids)

        # Storage for attention weights from each layer
        layer_attentions = {}
        hooks = []

        def make_attention_hook(layer_idx: int):
            """Create a hook that captures attention weights."""

            def hook(module, args, kwargs, output):
                # For Qwen3-based InternVL3, attention is in the output tuple
                # Try to get attention weights from output
                if isinstance(output, tuple) and len(output) >= 2:
                    attn_weights = output[1]
                    if attn_weights is not None:
                        if layer_idx not in layer_attentions:
                            layer_attentions[layer_idx] = []
                        layer_attentions[layer_idx].append(attn_weights.detach().cpu())

            return hook

        # Register hooks on attention layers
        lm = getattr(self.model, "language_model", None)
        if lm is None:
            logger.warning("Could not find language_model for attention extraction")
            return []

        layer_idx = 0
        for name, module in lm.named_modules():
            # Look for self-attention layers
            if "self_attn" in name and not any(
                x in name
                for x in [
                    "layernorm",
                    "ln",
                    "norm",
                    "proj",
                    "mlp",
                    "k_proj",
                    "v_proj",
                    "q_proj",
                    "o_proj",
                ]
            ):
                hook = module.register_forward_hook(
                    make_attention_hook(layer_idx), with_kwargs=True
                )
                hooks.append(hook)
                layer_idx += 1

        logger.info(f"Registered {len(hooks)} attention hooks for forward pass")

        try:
            # Single forward pass with full sequence
            with torch.no_grad():
                # Extract visual features
                vit_embeds = self.model.extract_feature(pixel_values)

                # Get input embeddings and inject visual features
                input_embeds = self.model.language_model.get_input_embeddings()(full_ids)
                B, N, C = input_embeds.shape
                input_embeds_flat = input_embeds.reshape(B * N, C)
                full_ids_flat = full_ids.reshape(B * N)

                # Replace IMG_CONTEXT tokens with visual embeddings
                selected = full_ids_flat == self.model.img_context_token_id
                if selected.sum() > 0:
                    input_embeds_flat[selected] = vit_embeds.reshape(-1, C).to(
                        input_embeds_flat.device
                    )

                input_embeds = input_embeds_flat.reshape(B, N, C)

                # Forward pass through language model with output_attentions=True
                outputs = self.model.language_model(
                    inputs_embeds=input_embeds,
                    attention_mask=attention_mask,
                    output_attentions=True,
                    return_dict=True,
                    use_cache=False,
                )

                # If hooks didn't capture attention, try from outputs
                if not layer_attentions and hasattr(outputs, "attentions") and outputs.attentions:
                    return [attn.detach().cpu() for attn in outputs.attentions if attn is not None]

        finally:
            # Clean up hooks
            for hook in hooks:
                hook.remove()

        # Convert layer_attentions dict to list
        if layer_attentions:
            max_layer = max(layer_attentions.keys())
            result = []
            for i in range(max_layer + 1):
                if i in layer_attentions:
                    # Concatenate if multiple attention tensors for same layer
                    layer_weights = layer_attentions[i]
                    if len(layer_weights) == 1:
                        result.append(layer_weights[0])
                    else:
                        result.append(torch.cat(layer_weights, dim=2))
                else:
                    result.append(None)
            return [r for r in result if r is not None]

        return []

    def _process_hooked_attention(self) -> List[Tuple[torch.Tensor, ...]]:
        """
        Process collected attention from hooks into standard format.

        Returns:
            List of attention tensors per layer
        """
        # Group by layer
        layer_attentions = {}
        for item in self.attention_storage:
            layer = item["layer"]
            weights = item["weights"]

            if layer not in layer_attentions:
                layer_attentions[layer] = []
            layer_attentions[layer].append(weights)

        # Convert to list format matching transformer output
        result = []
        for layer_name in sorted(layer_attentions.keys()):
            # Average or concatenate attention from same layer (if multiple forward passes)
            layer_weights = layer_attentions[layer_name]
            if len(layer_weights) == 1:
                result.append(layer_weights[0])
            else:
                # Concatenate along sequence dimension for autoregressive generation
                result.append(torch.cat(layer_weights, dim=2))

        return result

    def find_defect_tokens(self, generated_tokens: List[str]) -> Dict[str, List[int]]:
        """Find positions of defect-related tokens."""
        defect_keywords = [
            "defect",
            "damage",
            "scratch",
            "crack",
            "anomaly",
            "flaw",
            "imperfection",
            "fault",
            "broken",
            "tear",
            "hole",
            "stain",
            "contamination",
            "corrosion",
            "rust",
            "dent",
            "chip",
        ]

        positions = {}
        for keyword in defect_keywords:
            keyword_positions = []
            for i, token in enumerate(generated_tokens):
                if keyword.lower() in token.lower():
                    keyword_positions.append(i)
            if keyword_positions:
                positions[keyword] = keyword_positions

        return positions

    def analyze_token_attention(
        self,
        attentions: List[torch.Tensor],
        token_idx: int,
        image_token_range: Tuple[int, int],
        layers_to_analyze: Optional[List[int]] = None,
    ) -> List[Dict]:
        """
        Analyze attention from a specific token to image tokens.

        Args:
            attentions: Attention tensors from model
            token_idx: Index of token to analyze (in generated sequence)
            image_token_range: (start, end) of image tokens
            layers_to_analyze: Specific layers to analyze (None = all)

        Returns:
            List of attention analysis results per layer
        """
        if not attentions:
            return []

        image_start, image_end = image_token_range
        n_image_tokens = image_end - image_start

        if n_image_tokens <= 0:
            return []

        results = []
        layers = layers_to_analyze or list(range(len(attentions)))

        for layer_idx in layers:
            if layer_idx >= len(attentions):
                continue

            attn = attentions[layer_idx]

            # Handle different attention tensor shapes
            if len(attn.shape) == 4:  # [batch, heads, seq, seq]
                attn = attn[0]  # Remove batch dimension

            n_heads = attn.shape[0]
            layer_results = {"layer_idx": layer_idx, "heads": []}

            for head_idx in range(n_heads):
                head_attn = attn[head_idx]

                # Get attention from token to image tokens
                # token_idx is relative to generated sequence, need to offset
                if token_idx < head_attn.shape[0]:
                    if image_end <= head_attn.shape[1]:
                        attn_to_image = head_attn[token_idx, image_start:image_end]
                        attn_to_image = attn_to_image.float().numpy()

                        # Calculate metrics
                        attn_sum = float(attn_to_image.sum())
                        if attn_sum > 0:
                            normalized = attn_to_image / attn_sum
                            attn_entropy = float(scipy_entropy(normalized + 1e-10))
                        else:
                            attn_entropy = 0.0

                        # Filter by thresholds
                        if (
                            attn_sum >= self.sum_threshold
                            and attn_entropy <= self.entropy_threshold
                        ):
                            layer_results["heads"].append(
                                {
                                    "head_idx": head_idx,
                                    "attention_map": attn_to_image,
                                    "metrics": {
                                        "sum": attn_sum,
                                        "entropy": attn_entropy,
                                        "max": float(attn_to_image.max()),
                                        "mean": float(attn_to_image.mean()),
                                    },
                                }
                            )

            if layer_results["heads"]:
                results.append(layer_results)

        return results
