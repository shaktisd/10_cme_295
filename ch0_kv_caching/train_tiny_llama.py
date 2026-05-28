import torch
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys

sys.path.append("../src")

# Import custom utilities
from attention_helpers.qkvo_hooks import capture_model_attention_internals
from attention_helpers.gqa import reshape_llama_attention, compute_multihead_attention
from plot_helpers.plotter import (
    plot_single_matrix,
    visualize_gqa_attention,
    plot_attention_matrices,
    get_axis_limits,
    plot_kv_cache_verification,
    plot_hybrid_verification,
)
 
# Create data directory if it doesn't exist
Path("../data").mkdir(exist_ok=True)

    