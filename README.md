# DU-OKVS - Delegated Updatable Oblivious Key-Value Stores

Code for the paper *Delegated Updatable Oblivious Key-Value Stores and Application to Multi-Key Searchable Encryption*.

A delegated updatable oblivious key-value store (DU-OKVS) turns a PIR-served map into a private, shared, and updatable one with per-label access control: a single owner inserts and updates entries, and clients read the entries of the labels they were granted. This repository implements DU-OKVS (Cuckoo hashing with invalidation), the dynamic multi-key searchable encryption (MKSE) scheme built from it, and updatable, batched servers for FrodoPIR, Spiral, and YPIR+SP. One encrypted copy of the data serves all clients, without per-client replication.

## Reproducing the paper

The evaluation in the paper is produced by `scripts/eval_all.sh`; [EXPERIMENTS.md](EXPERIMENTS.md) describes each stage, the files it writes, and the configuration knobs. The DU-OKVS core is in `src/uokvs.rs`, the dynamic MKSE in `src/mkse_log.rs`, and the benchmark driver in `src/bin/uokvs_bench.rs`.

## Warning

⚠️ **Research Use Only**

This implementation was built specifically to produce data for our research paper. While it's a decent implementation for other researchers to use in their academic work, it is **not** recommended for production use. The code has not been audited for security vulnerabilities and may not implement all necessary safeguards for real-world applications.

If you plan to do searchable encryption in a production environment, you should seek or create a properly audited implementation. If you create a production-ready version of this code and can verify its security, please let me know and I'll be happy to link to your repository.

## Features of the original static benchmark (`mkse` binary)

- Unkeyed PIR with flexible-sharing mechanisms.
- Oblivious Cuckoo hashing with random walk and BFS for secure, updatable storage.
- Support for large-scale multimaps (tested up to 24M entries).
- Query time of ~0.6s for keywords matching 100 documents. Scales linearly with the number of shards.
- Storage overhead factor of ~3x.

## Requirements

### Rust
1. Install the latest stable version of Rust and Cargo:
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # On Unix/macOS
   # OR visit https://rustup.rs/ for Windows installation
   ```

### Python Dependencies
1. Create and activate a virtual environment:
   ```bash
   python3 -m venv env
   source env/bin/activate  # On Unix/macOS
   env\Scripts\activate     # On Windows
   ```

2. Install required packages:
   ```bash
   pip install nltk numpy tqdm
   ```

3. Download required NLTK data:
   ```python
   python3 -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('words')"
   ```

## Getting Started

1. Generate test data:
   ```bash
   cd data
   python generate_power.py  # For power-law distributed synthetic data
   # OR
   python parse_enron.py     # For processing Enron dataset
   python compress.py data   # Compressing the enron dataset
   ```

2. Build and run:
   ```bash
   rustup override set nightly
   RUSTFLAGS="-C target-cpu=native" cargo build --release
   ./target/release/mkse --data-dir data
   ```

## Running Tests

The project includes several test scenarios:

```bash
# Run all tests
DATA_DIR=<data> USE_EXISTING=false make all

# Run sharding tests
DATA_DIR=<data> USE_EXISTING=true make sharding

# Run subset tests
DATA_DIR=<data> USE_EXISTING=true make subsets

# Run sharding tests with keywords linked to $|$Docs_w$|$ documents
DATA_DIR=<data> USE_EXISTING=true make sharding-with-keywords

# Run documentation mapping tests
DATA_DIR=<data> USE_EXISTING=true make test-docmap

# Run insertion logic tests
DATA_DIR=<data> USE_EXISTING=true make test-inserts
```

## Configuration

Command-line arguments:
- `--data-dir`: Specify the data directory
- `--read-keywords`: Provide a file containing keywords to query
- `--log-trace`: Enable detailed logging

## License

GPLv3.
