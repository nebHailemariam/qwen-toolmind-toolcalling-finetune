# Fine-Tuning LittleLamb-ToolCalling: A Compressed Qwen Model for Function Calling

This repository fine-tunes LittleLamb 0.3B, a decoder-only transformer model with tool-calling capabilities. Its architecture is based on Qwen3, and it has a total of 290M parameters.

### Motivation

I was reading an article about fine-tuning a tool-calling LLM, and I decided to pick up LittleLamb, a Qwen-based compressed model, to train on the ToolMind dataset.

What I found most interesting wasn’t even about the training process, but the evaluation. In the sample trainer I wrote, I used SFT (Supervised Fine-Tuning), which trains a model to predict the next token. RL with reward functions is a better fit for tool-calling; with SFT alone, validation loss and perplexity mainly measure next-token prediction—not whether the model selects the right tool or passes the right arguments.

So the standard evaluation for tool-calling LLMs mainly involves using AST (Abstract Syntax Tree) evaluation. AST simply strips away irrelevant parts of the function call and its arguments to make it easier to test the model's tool call predictions against the ground truth. Berkeley Function Calling Leaderboard (BFCL) is the current industry standard.

### Dataset

The dataset used to fine-tune the model is ToolMind, which contains two sources of data: `open_datasets`, derived from public tool-calling repositories, and `graph_syn_datasets`, synthetically generated using function graphs and multi-agent simulations, respectively.

### Training

Training uses the `open_datasets` split with supervised fine-tuning (SFT) and PEFT via LoRA (Low-Rank Adaptation).

### Evaluation

Training and validation loss show the model is learning, but under SFT they mainly track next-token prediction—so falling loss does not guarantee the right tool or arguments at inference time.

Common benchmarks are AST matching accuracy (e.g. BFCL) and multi-turn suites like τ-bench and τ²-bench. This repo does not run them.

For a quick check on ToolMind, use tool selection accuracy (correct tool name) or function call accuracy (correct name and arguments) on a held-out test split by generating tool calls and comparing them to the labels.
