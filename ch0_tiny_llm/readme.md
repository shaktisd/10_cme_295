# Tiny LLM
- Make a small language model based on https://jalammar.github.io/illustrated-gpt2/

File	Purpose
model.py	GPT architecture — causal self-attention, MLP, transformer blocks, SmallGPT
tokenizer.py	Character-level tokenizer with build_vocab / encode / decode / save/load
train.py	End-to-end training loop — data loading, StoryDataset, AdamW + cosine LR, checkpointing
inference.py	Generator class + CLI (python inference.py --prompt "Once upon")
model_analysis.ipynb	10-section analysis notebook

How to use
Train:
python ch0_tiny_llm/train.py

Checkpoints land in ch0_tiny_llm/checkpoints/. Adjust max_stories in TrainConfig (default 20 000) for speed vs. quality.

Generate text:

python ch0_tiny_llm/inference.py --prompt "Once upon a time" --temperature 0.8
# or interactive mode:
python ch0_tiny_llm/inference.py --interactive

Analyse the model — open model_analysis.ipynb after training. The notebook covers:

Architecture & parameter counts
Token embedding PCA scatter plot
Causal attention heatmaps per head/layer
Weight distribution histograms
Positional embedding cosine-similarity matrix
Per-story perplexity distribution
Generation at different temperatures
Next-token probability bar chart
Layer activation statistics via forward hooks
The notebook is designed to be run after training, but you can also load a checkpoint and run it independently. Adjust the checkpoint path in the notebook as needed.


