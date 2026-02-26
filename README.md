# Word Document Q&A System
### SEG 580S: Software Engineering Deep Learning Systems

A complete Question-Answering system built in Rust using the Burn 0.20.1 deep learning
framework. The system reads CPUT academic calendar Word documents and answers natural
language questions about their content.

## Features

- Loads and processes `.docx` Word documents using `docx-rs`
- Transformer-based neural Q&A model (6-layer encoder, ~6.7M parameters)
- Word-level tokenization with special tokens (`[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`)
- Two-tier inference: neural model + BM25 retrieval fallback
- Command-line interface for training and inference
- Checkpoint saving every 5 epochs
- Configurable hyperparameters (default and small configs)

## Quick Start

### Prerequisites
- Rust 1.75+ (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`)
- Build tools (`sudo apt-get install build-essential -y` on Linux)

### Setup
```bash
git clone https://github.com/[your-username]/word-doc-qa
cd word-doc-qa
```

Place the three calendar documents in the `data/` folder:
```
data/
  calader_2026.docx
  calendar_2025.docx
  calendar_2024.docx
```

### Train the Model
```bash
cargo run --release -- train
```

### Ask a Question
```bash
cargo run --release -- ask "What is the month and date of the 2026 End of Year Graduation Ceremony?"
cargo run --release -- ask "How many times did the HDC hold their meetings in 2024?"
```

### Run All Demo Questions
```bash
cargo run --release -- demo
```

### Extract Document Text
```bash
cargo run --release -- extract
```

## Project Structure

```
word-doc-qa/
├── src/
│   ├── main.rs        # CLI entry point (train/ask/demo/extract commands)
│   ├── config.rs      # ModelConfig and TrainingConfig structs
│   ├── tokenizer.rs   # Word-level vocabulary builder and encoder
│   ├── data.rs        # Document loading, QA pairs, Dataset trait
│   ├── model.rs       # Transformer architecture (embeddings, encoder, SpanHead)
│   ├── training.rs    # Training loop, loss, checkpoints, metrics
│   └── inference.rs   # Two-tier inference (neural + retrieval)
├── data/              # CPUT calendar .docx files (not committed)
├── docs/
│   └── REPORT.md      # Full project report
├── checkpoints/       # Saved model weights (generated after training)
├── Cargo.toml
└── README.md
```

## Model Architecture

```
[CLS] question [SEP] context [PAD]
        │
   Token Embedding (8000 × 256)
        +
Positional Embedding (512 × 256)
        │
 TransformerEncoder × 6 layers
  (MultiHeadAttention + FFN, d_model=256, 8 heads)
        │
   SpanHead: Linear(256 → 2)
        │
  start_logits, end_logits
        │
     ArgMax → Answer Span
```

## Dependencies

```toml
burn = { version = "0.20.1", features = ["train", "wgpu", "autodiff", "ndarray"] }
docx-rs = "0.4"
tokenizers = "0.15"
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
```

## Results

| Config | Train Acc | Val Acc | Parameters | Time |
|--------|-----------|---------|------------|------|
| Default (d=256, 6L) | 88.46% | 60.00% | 6.7M | 45s |
| Small (d=128, 6L) | 80.77% | 53.33% | 1.8M | 22s |

## Example Q&A

```
Q: What is the month and date of the 2026 End of Year Graduation Ceremony?
A: The 2026 End of Year Graduation Ceremony is held in December 2026.

Q: How many times did the HDC hold their meetings in 2024?
A: 7 times

Q: When does Term 1 start in 2026?
A: Term 1 starts on 26 January 2026.
```

## Report

See [docs/REPORT.md](docs/REPORT.md) for the full project report including:
- Architecture details and diagrams
- Training results and loss curves
- Model performance analysis
- Configuration comparisons
- Challenges and solutions

## License

MIT License — see [LICENSE](LICENSE)
