import argparse
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)
import torch


def prepare_data(examples, tokenizer, max_input=512, max_output=128):
    inputs = tokenizer(
        examples["source"],
        max_length=max_input,
        truncation=True,
    )
    
    targets = tokenizer(
        examples["target"],  
        max_length=max_output,
        truncation=True,
    )
    
    inputs["labels"] = targets["input_ids"]
    return inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./polish-summarizer-mt5", help="Output directory")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit samples for testing")
    parser.add_argument("--num_epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device batch size")
    args = parser.parse_args()
    
    print("Loading model and tokenizer...")
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    model.gradient_checkpointing_enable()
    
    print("Loading dataset...")
    dataset = load_dataset("allegro/summarization-polish-summaries-corpus")

    if args.max_samples:
        dataset["train"] = dataset["train"].select(range(min(args.max_samples, len(dataset["train"]))))
        if "validation" in dataset:
            dataset["validation"] = dataset["validation"].select(range(min(args.max_samples // 5, len(dataset["validation"]))))
    
    tokenized_dataset = dataset.map(
        lambda x: prepare_data(x, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    
    print("Setting up training...")
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        optim="adafactor",
        fp16=False,
        save_steps=500,
        eval_steps=500,
        logging_steps=100,
        eval_strategy="steps",
        save_total_limit=2,
        predict_with_generate=True,
        load_best_model_at_end=True,
        report_to="none",
    )
    
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset.get("validation"),
        data_collator=data_collator,
        processing_class=tokenizer, 
    )
    
    print("Training started...")
    trainer.train()
    
    print(f"Training complete! Model saved to {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
