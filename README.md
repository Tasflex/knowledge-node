# Sovereign Knowledge Node

A bare-metal, cryptographically secure intelligence vault and publishing engine. Built entirely in Rust, this node acts as a local-first memory layer, utilizing AI to extract, structure, and visually map unstructured thoughts without relying on bloated web frameworks.

## Core Architecture

This project strictly adheres to a zero-cost abstraction philosophy. The stack is designed for maximum concurrency, memory safety, and complete data sovereignty.

* **Backend Engine:** Rust (Axum, Tokio) for high-concurrency, asynchronous data routing.
* **Cryptographic Vault:** SQLite coupled with SQLCipher (AES-256) to ensure physical disk security.
* **Deep Search Engine:** SQLite FTS5 extension for sub-millisecond fuzzy matching and relevance scoring.
* **Intelligence Pipeline:** Gemini 2.5 Flash API for high-speed entity extraction and summarization.
* **Visual Interface:** 100% Vanilla JavaScript and HTML5 Canvas. Zero frontend framework bloat.

##  Features

* **Visual Neural Network:** The frontend utilizes a custom physics engine to map out connected concepts via an interactive, force-directed graph.
* **Dual Ingestion Pipeline:** * Feed the node massive walls of raw text via the terminal interface.
  * Capture spoken thoughts via the browser's MediaRecorder API, converting voice directly into mathematically ranked vault nodes.
* **Military-Grade Security:** The `.db` file is fully encrypted at rest. The Rust server pauses on boot to require a master terminal password, decrypting the data strictly into RAM.
* **Sub-Millisecond Retrieval:** The integrated FTS5 virtual tables keep an inverted index of all ingested knowledge, allowing instantaneous querying across the entire graph.
* **Publishing Compiler:** Select a cluster of related concepts (e.g., compiling chapters for a volume like *As Within*) and the node will automatically stitch the extracted summaries together, exporting a deployable `.md` manuscript directly to the host filesystem.

##  Setup & Installation

### Prerequisites
* Rust toolchain (`cargo`)
* OpenSSL (Required for compiling SQLCipher C-bindings)
* Gemini API Key

### Windows OpenSSL Configuration
If compiling on Windows via MSVC, you must provide the OpenSSL binaries to compile the cryptographic layer.
1. Install [Win64 OpenSSL v3.x.x Light](https://slproweb.com/products/Win32OpenSSL.html).
2. Point your terminal to the installation path before compiling:
   ```powershell
   $env:OPENSSL_DIR="C:\Program Files\OpenSSL-Win64"
Boot Sequence
Clone the repository and navigate to the root directory.

Set your API environment variable:

Bash
export GEMINI_API_KEY="your_api_key_here"
Boot the node:

Bash
cargo run
Enter your Master Password in the terminal when prompted to initialize or unlock the AES-256 SQLite vault.

Access the visual dashboard natively on your local network at http://localhost:3000.

🛡️ The Hardness Filter
This architecture intentionally avoids "easy" bloated solutions (like massive ORMs, external vector databases, or heavy JavaScript UI libraries). It forces the developer to understand memory management, database triggers, and C-bindings to ensure the resulting executable is as fast, secure, and sovereign as physically possible.
