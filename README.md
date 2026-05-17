# Fine-Tuning LittleLamb-ToolCalling: A Compressed Qwen Model for Function Calling

This repository fine-tunes LittleLamb 0.3B, a decoder-only transformer model with tool-calling capabilities. Its architecture is based on Qwen3, and it has a total of 290M parameters.

### Dataset

The dataset used to fine-tune the model is ToolMind, which contains two sources of data: `open_datasets`, derived from public tool-calling repositories, and `graph_syn_datasets`, synthetically generated using function graphs and multi-agent simulations, respectively.

### Training

Training uses the `open_datasets` split with supervised fine-tuning (SFT) and PEFT via LoRA (Low-Rank Adaptation).

### Evaluation

Training and validation loss show the model is learning, but loss and perplexity do not tell you if tool calls are actually correct at inference time.

Common benchmarks are AST matching accuracy (e.g. BFCL) and multi-turn suites like τ-bench and τ²-bench. This repo does not run them.

For a quick check on ToolMind, use tool selection accuracy (correct tool name) or function call accuracy (correct name and arguments) on a held-out test split by generating tool calls and comparing them to the labels.
