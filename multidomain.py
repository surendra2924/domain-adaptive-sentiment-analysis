"""Train a BERT + LSTM sentiment classifier on Amazon and IMDb; evaluate on Yelp."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
LABELS = ["Negative", "Positive"]


def load_data(path):
    """Load the two-column UCI dataset without treating review quotes as CSV syntax."""
    df = pd.read_csv(
        path, sep="\t", header=None, names=["text", "label"],
        quoting=csv.QUOTE_NONE, encoding="utf-8"
    )
    if df.isna().any().any() or not df["label"].isin([0, 1]).all():
        raise ValueError(f"Unexpected review or label in {path}")
    return df


def load_domains(dataset_dir=ROOT / "Datasets"):
    return {
        "Amazon": load_data(dataset_dir / "amazon_cells_labelled.txt"),
        "IMDb": load_data(dataset_dir / "imdb_labelled.txt"),
        "Yelp": load_data(dataset_dir / "yelp_labelled.txt"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--data-check", action="store_true",
                        help="Validate and summarize datasets without downloading BERT.")
    args = parser.parse_args()
    domains = load_domains()
    for name, frame in domains.items():
        print(f"{name}: {len(frame)} reviews; label counts {frame.label.value_counts().sort_index().to_dict()}")
    if args.data_check:
        return

    import tensorflow as tf
    from transformers import BertTokenizer, TFBertModel

    tf.keras.utils.set_random_seed(args.seed)
    source = pd.concat([domains["Amazon"], domains["IMDb"]], ignore_index=True)
    train_df, val_df = train_test_split(
        source, test_size=0.1, random_state=args.seed, stratify=source["label"]
    )
    test_df = domains["Yelp"]  # Do not use the target-domain labels for training or validation.

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert_model = TFBertModel.from_pretrained("bert-base-uncased")

    def make_dataset(df, shuffle=False):
        enc = tokenizer(
            df["text"].tolist(), padding="max_length", truncation=True,
            max_length=args.max_length, return_tensors="tf"
        )
        dataset = tf.data.Dataset.from_tensor_slices((
            {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]},
            df["label"].to_numpy(dtype=np.int32),
        ))
        if shuffle:
            dataset = dataset.shuffle(len(df), seed=args.seed)
        return dataset.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds = make_dataset(train_df, shuffle=True)
    val_ds = make_dataset(val_df)
    test_ds = make_dataset(test_df)

    input_ids = tf.keras.layers.Input(shape=(args.max_length,), dtype=tf.int32, name="input_ids")
    attention_mask = tf.keras.layers.Input(shape=(args.max_length,), dtype=tf.int32, name="attention_mask")
    sequence = bert_model(input_ids, attention_mask=attention_mask).last_hidden_state
    mask = tf.cast(attention_mask, tf.bool)
    features = tf.keras.layers.LSTM(64)(sequence, mask=mask)
    features = tf.keras.layers.Dropout(0.3)(features)
    output = tf.keras.layers.Dense(2, activation="softmax")(features)
    model = tf.keras.Model(inputs=[input_ids, attention_mask], outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    print(f"Training: {len(train_df)} | Validation: {len(val_df)} | Yelp test: {len(test_df)}")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(args.output_dir / "bert_lstm.weights.h5"))
    tokenizer.save_pretrained(str(args.output_dir / "tokenizer"))

    probabilities = model.predict(test_ds)
    y_true = test_df["label"].to_numpy(dtype=np.int32)
    y_pred = np.argmax(probabilities, axis=1)
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=LABELS,
                                   zero_division=0, output_dict=True)
    accuracy = float(accuracy_score(y_true, y_pred))
    print(f"Cross-domain test accuracy: {accuracy:.2%}")
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=LABELS, zero_division=0))
    np.save(args.output_dir / "y_true.npy", y_true)
    np.save(args.output_dir / "y_pred.npy", y_pred)
    np.save(args.output_dir / "y_pred_prob.npy", probabilities)
    metrics = {"test_domain": "Yelp", "accuracy": accuracy, "classification_report": report,
               "train_samples": len(train_df), "validation_samples": len(val_df),
               "test_samples": len(test_df), "max_length": args.max_length,
               "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
