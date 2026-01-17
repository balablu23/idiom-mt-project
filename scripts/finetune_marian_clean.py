#!/usr/bin/env python3
# improved_idiom_finetune_marian.py

import os
import random
import numpy as np
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    TrainerCallback,
    EarlyStoppingCallback,
)
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
import evaluate

# ============================================================
# IMPROVED CONFIG
# ============================================================
BASE_MODEL_EN_FR = "Helsinki-NLP/opus-mt-en-fr"
BASE_MODEL_FR_EN = "Helsinki-NLP/opus-mt-fr-en"  # Use correct base model!
CSV_FILE = "cleaned_en_fr_variants.csv"

OUTPUT_DIR_EN_FR = "./idioms_marian_en_fr_v2"
OUTPUT_DIR_FR_EN = "./idioms_marian_fr_en_v2"

TRAIN_RATIO = 0.9
MAX_LENGTH = 256  # Idioms short but variants/paraphrases can be longer
BATCH_SIZE = 16  # Increased for better gradient estimates
GRAD_ACCUM = 2  # Effective batch = 32
NUM_EPOCHS = 10  # More epochs with better regularization
LEARNING_RATE = 5e-5  # Lower LR for stability
WEIGHT_DECAY = 0.01  # Add weight decay
WARMUP_RATIO = 0.1  # Warmup as ratio of total steps

# Early stopping configuration
EARLY_STOPPING_PATIENCE = 3  # Stop if no improvement for N epochs
# Recommended values:
#   - 2: Aggressive (saves time, might stop too early)
#   - 3: Balanced (good default)
#   - 4-5: Conservative (for noisy metrics or small val sets)
#   - None: Disable early stopping entirely

SEED = 42

# Better idiom examples for tracking
KEY_IDIOMS_EN = [
    "hit the nail on the head",
    "burning the midnight oil",
    "the ball is in your court",
    "crying over spilled milk",
    "break the ice",
    "costs an arm and a leg",
    "piece of cake",
]

KEY_IDIOMS_FR = [
    "mettre les points sur les i",
    "brûler la chandelle par les deux bouts",
    "la balle est dans ton camp",
    "pleurer sur le lait renversé",
    "briser la glace",
    "coûter les yeux de la tête",
    "c'est du gâteau",
]

# ============================================================
# SEEDING + DEVICE
# ============================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

set_seed(SEED)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Using device: {device}\n")

# ============================================================
# LOAD + SPLIT DATA WITH VALIDATION & LENGTH ANALYSIS
# ============================================================
def load_and_split(csv_file: str, tokenizer=None):
    print(f"Loading CSV: {csv_file}")
    df = pd.read_csv(csv_file)
    df.columns = [c.lower().strip() for c in df.columns]

    if not {"en", "fr"}.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: en, fr. Found: {df.columns.tolist()}")

    df = df.rename(columns={"en": "EN", "fr": "FR"})
    df = df[["EN", "FR"]].dropna()
    
    # Remove duplicates and empty strings
    df = df[df["EN"].str.strip() != ""]
    df = df[df["FR"].str.strip() != ""]
    df = df.drop_duplicates(subset=["EN", "FR"])
    df = df.reset_index(drop=True)

    # Analyze length distribution if tokenizer provided
    if tokenizer:
        print("\nAnalyzing sequence lengths...")
        en_lengths = [len(tokenizer.encode(str(t))) for t in df["EN"][:1000]]  # Sample
        fr_lengths = [len(tokenizer.encode(str(t))) for t in df["FR"][:1000]]
        all_lengths = en_lengths + fr_lengths
        
        p95 = np.percentile(all_lengths, 95)
        p99 = np.percentile(all_lengths, 99)
        max_len = max(all_lengths)
        
        print(f"  Median token length: {np.median(all_lengths):.0f}")
        print(f"  95th percentile: {p95:.0f}")
        print(f"  99th percentile: {p99:.0f}")
        print(f"  Max length (in sample): {max_len:.0f}")
        print(f"  Recommended MAX_LENGTH: {int(p99 * 1.1)}")
        print(f"  Current MAX_LENGTH: {MAX_LENGTH}\n")

    # Shuffle
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    train_df, val_df = train_test_split(df, train_size=TRAIN_RATIO, random_state=SEED)

    print(f"✓ Total pairs: {len(df):,}")
    print(f"✓ Train: {len(train_df):,} | Val: {len(val_df):,}\n")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)

# ============================================================
# IMPROVED DATASET
# ============================================================
class IdiomsDataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, src_texts, tgt_texts, max_length: int):
        self.tokenizer = tokenizer
        self.src = [str(s).strip() for s in src_texts]
        self.tgt = [str(t).strip() for t in tgt_texts]
        self.max_length = max_length

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        src_text = self.src[idx]
        tgt_text = self.tgt[idx]

        # Tokenize with proper target handling
        model_inputs = self.tokenizer(
            src_text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
        )

        # Tokenize targets
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                tgt_text,
                max_length=self.max_length,
                truncation=True,
                padding=False,
            )

        # Replace pad tokens with -100
        labels_ids = [
            (tid if tid != self.tokenizer.pad_token_id else -100)
            for tid in labels["input_ids"]
        ]

        return {
            "input_ids": torch.tensor(model_inputs["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(model_inputs["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(labels_ids, dtype=torch.long),
        }

# ============================================================
# METRICS
# ============================================================
bleu_metric = evaluate.load("sacrebleu")

def make_compute_metrics(tokenizer):
    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]

        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        
        # Properly handle labels
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Format for sacrebleu
        refs = [[label] for label in decoded_labels]

        bleu = bleu_metric.compute(predictions=decoded_preds, references=refs)["score"]
        return {"bleu": bleu}
    return compute_metrics

# ============================================================
# IMPROVED IDIOM EVAL CALLBACK
# ============================================================
class IdiomEvalCallback(TrainerCallback):
    def __init__(self, tokenizer, src_sentences, direction_label: str):
        self.tokenizer = tokenizer
        self.src_sentences = src_sentences
        self.direction_label = direction_label

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
            
        print(f"\n{'='*70}")
        print(f"Idiom samples ({self.direction_label}) — Epoch {state.epoch:.2f}")
        print(f"{'='*70}")
        
        model.eval()
        model_device = next(model.parameters()).device
        
        with torch.no_grad():
            for s in self.src_sentences:
                inputs = self.tokenizer(s, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
                inputs = {k: v.to(model_device) for k, v in inputs.items()}
                
                outputs = model.generate(
                    **inputs,
                    num_beams=4,
                    max_new_tokens=64,
                    early_stopping=True,
                )
                translation = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                print(f"  {s}")
                print(f"  → {translation}\n")
        print(f"{'='*70}\n")

# ============================================================
# IMPROVED TRAINING FUNCTION
# ============================================================
def run_direction(
    base_model: str,
    output_dir: str,
    train_src,
    train_tgt,
    val_src,
    val_tgt,
    key_sentences,
    direction_label: str,
):
    print("\n" + "#" * 70)
    print(f"# Training: {direction_label}")
    print("#" * 70 + "\n")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model)

    # DON'T freeze embeddings - let them adapt to idiomatic usage
    # The original approach was too conservative
    
    model = model.to(device)

    train_ds = IdiomsDataset(tokenizer, train_src, train_tgt, MAX_LENGTH)
    val_ds = IdiomsDataset(tokenizer, val_src, val_tgt, MAX_LENGTH)

    print(f"Train size: {len(train_ds):,} | Val size: {len(val_ds):,}\n")

    # Calculate warmup steps
    steps_per_epoch = len(train_ds) // (BATCH_SIZE * GRAD_ACCUM)
    total_steps = steps_per_epoch * NUM_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_steps=warmup_steps,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,  # Keep only best + last
        predict_with_generate=True,
        generation_num_beams=4,
        generation_max_length=MAX_LENGTH,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        report_to="none",
        logging_steps=50,
        seed=SEED,
        fp16=False,  # MPS doesn't support fp16
        dataloader_num_workers=0,  # MPS compatibility
        label_smoothing_factor=0.1,  # Add label smoothing for better generalization
    )

    # Build callbacks list
    callbacks = [IdiomEvalCallback(tokenizer, key_sentences, direction_label)]
    
    if EARLY_STOPPING_PATIENCE is not None:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE))
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, 
            model=model,
            padding=True,
        ),
        compute_metrics=make_compute_metrics(tokenizer),
        callbacks=callbacks,
    )

    print(f"Starting training ({total_steps:,} total steps, {warmup_steps:,} warmup)...\n")
    if EARLY_STOPPING_PATIENCE is not None:
        print(f"Early stopping: patience={EARLY_STOPPING_PATIENCE} epochs\n")
    else:
        print(f"Early stopping: disabled (will run all {NUM_EPOCHS} epochs)\n")
    
    trainer.train()
    
    # Report why training stopped
    if EARLY_STOPPING_PATIENCE and trainer.state.global_step < total_steps:
        actual_epochs = trainer.state.global_step / steps_per_epoch
        print(f"\n⚠️  Early stopping triggered after {actual_epochs:.2f} epochs")
        print(f"   Best BLEU: {trainer.state.best_metric:.2f}")
    else:
        print(f"\n✓ Completed all {NUM_EPOCHS} epochs")
    
    # Save final model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"✓ Saved {direction_label} model to: {output_dir}\n")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("IMPROVED MARIAN MT IDIOM FINETUNING (DUAL DIRECTION EN↔FR)")
    print("=" * 70 + "\n")

    # Load tokenizer first to analyze data lengths
    temp_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_EN_FR)
    train_df, val_df = load_and_split(CSV_FILE, tokenizer=temp_tokenizer)

    # Train EN → FR
    print("\n" + "🔷" * 35)
    print("PHASE 1: English → French")
    print("🔷" * 35)
    run_direction(
        base_model=BASE_MODEL_EN_FR,
        output_dir=OUTPUT_DIR_EN_FR,
        train_src=train_df["EN"].tolist(),
        train_tgt=train_df["FR"].tolist(),
        val_src=val_df["EN"].tolist(),
        val_tgt=val_df["FR"].tolist(),
        key_sentences=KEY_IDIOMS_EN,
        direction_label="EN → FR",
    )

    # Clean up memory before second training
    torch.mps.empty_cache() if torch.backends.mps.is_available() else None
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Train FR → EN (use correct base model!)
    print("\n" + "🔶" * 35)
    print("PHASE 2: French → English")
    print("🔶" * 35)
    run_direction(
        base_model=BASE_MODEL_FR_EN,  # CRITICAL: Use FR→EN model!
        output_dir=OUTPUT_DIR_FR_EN,
        train_src=train_df["FR"].tolist(),
        train_tgt=train_df["EN"].tolist(),
        val_src=val_df["FR"].tolist(),
        val_tgt=val_df["EN"].tolist(),
        key_sentences=KEY_IDIOMS_FR,
        direction_label="FR → EN",
    )

    print("\n" + "=" * 70)
    print("✅ COMPLETE: Dual-direction idiom finetuning finished")
    print("=" * 70 + "\n")
