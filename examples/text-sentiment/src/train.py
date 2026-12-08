import numpy as np
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments

from src.data import MODEL_ID, get_data


def metrics(output):
    predictions, labels = output
    return {"accuracy": float((predictions.argmax(axis=1) == labels).mean())}


def main():
    tokenizer, encoded, collator = get_data()
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=2,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )
    args = TrainingArguments(
        output_dir="artifacts/text-model",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=2,
        report_to="none",
        seed=42,
        data_seed=42,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=metrics,
    )
    trainer.train()
    test_metrics = trainer.evaluate(encoded["test"])
    print("Test:", test_metrics)

    prediction = trainer.predict(encoded["test"])
    predicted_labels = prediction.predictions.argmax(axis=1)
    errors = 0
    for index, (predicted, expected) in enumerate(zip(predicted_labels, prediction.label_ids)):
        if predicted == expected:
            continue
        logits = prediction.predictions[index]
        probabilities = np.exp(logits - logits.max())
        probabilities = probabilities / probabilities.sum()
        print({
            "text": encoded["test"][index]["text"],
            "expected": int(expected),
            "predicted": int(predicted),
            "confidence": float(probabilities[predicted]),
        })
        errors += 1
        if errors == 20:
            break

    trainer.save_model("artifacts/text-model/best")
    tokenizer.save_pretrained("artifacts/text-model/best")
    # После hf auth login и проверки файлов:
    # model.push_to_hub("ВАШ-ЛОГИН/rubert-review-classifier", private=True)
    # tokenizer.push_to_hub("ВАШ-ЛОГИН/rubert-review-classifier")


if __name__ == "__main__":
    main()
