#!/usr/bin/env python3
"""
Inference script for fine-tuned idiom translation models.
Translates English idiomatic expressions to French using a fine-tuned MarianMT model.

Usage:
    # Translate a single sentence
    python scripts/inference.py --model ./idioms_marian_en_fr_v2 --text "break the ice"
    
    # Translate multiple sentences
    python scripts/inference.py --model ./idioms_marian_en_fr_v2 --batch
    
    # Use specific checkpoint
    python scripts/inference.py --model ./idioms_marian_en_fr_v2/checkpoint-5480 --text "hit the nail on the head"
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from typing import List


def detect_device():
    """Automatically detect the best available device."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"


def load_model(model_path: str, device: str = None):
    """Load tokenizer and model from checkpoint."""
    if device is None:
        device = detect_device()
    
    print(f"Loading model from: {model_path}")
    print(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    return tokenizer, model, device


def translate_batch(
    sentences: List[str],
    tokenizer,
    model,
    device: str,
    max_length: int = 128,
    num_beams: int = 4
) -> List[str]:
    """Translate a batch of sentences."""
    inputs = tokenizer(
        sentences,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True
        )
    
    translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return translations


def translate_single(
    text: str,
    tokenizer,
    model,
    device: str,
    max_length: int = 128,
    num_beams: int = 4
) -> str:
    """Translate a single sentence."""
    translations = translate_batch([text], tokenizer, model, device, max_length, num_beams)
    return translations[0]


# Sample idioms for batch testing
SAMPLE_IDIOMS = [
    "break the ice",
    "hit the nail on the head",
    "spill the beans",
    "cost an arm and a leg",
    "the ball is in your court",
    "once in a blue moon",
    "bite the bullet",
    "under the weather",
    "let the cat out of the bag",
    "burning the midnight oil",
    "crying over spilled milk",
    "blessing in disguise",
    "call it a day",
    "cut corners",
    "back to the drawing board",
    "jump on the bandwagon",
    "keep your chin up",
    "kick the bucket",
    "on thin ice",
    "pull your leg",
    "sit tight",
    "take with a grain of salt",
]


def main():
    parser = argparse.ArgumentParser(
        description="Translate English idioms to French using fine-tuned MarianMT"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to fine-tuned model directory (e.g., ./idioms_marian_en_fr_v2)"
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Single text to translate"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run batch translation on sample idioms"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence length (default: 128)"
    )
    parser.add_argument(
        "--num-beams",
        type=int,
        default=4,
        help="Number of beams for beam search (default: 4)"
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda", "mps", "auto"],
        default="auto",
        help="Device to use (default: auto-detect)"
    )
    
    args = parser.parse_args()
    
    # Load model
    device = detect_device() if args.device == "auto" else args.device
    tokenizer, model, device = load_model(args.model, device)
    
    # Single translation
    if args.text:
        print("\n" + "=" * 60)
        print("SINGLE TRANSLATION")
        print("=" * 60)
        translation = translate_single(
            args.text,
            tokenizer,
            model,
            device,
            args.max_length,
            args.num_beams
        )
        print(f"\nEN: {args.text}")
        print(f"FR: {translation}\n")
    
    # Batch translation
    elif args.batch:
        print("\n" + "=" * 60)
        print("BATCH TRANSLATION (Sample Idioms)")
        print("=" * 60)
        translations = translate_batch(
            SAMPLE_IDIOMS,
            tokenizer,
            model,
            device,
            args.max_length,
            args.num_beams
        )
        
        for src, tgt in zip(SAMPLE_IDIOMS, translations):
            print(f"\nEN: {src}")
            print(f"FR: {tgt}")
            print("-" * 60)
    
    else:
        print("Error: Please provide either --text or --batch")
        parser.print_help()


if __name__ == "__main__":
    main()
