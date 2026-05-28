# KV Caching in LLMs: A Visual Demonstration
A simple demo of KV caching in LLMs based on following blog post:
- https://sagarsarkale.com/blog/genai/kv-caching-demo/


## What is KV Caching?
KV caching is an optimization technique used during autoregressive text generation to avoid redundant computations. In a typical transformer model:

For each token, we compute Query (Q), Key (K), and Value (V) matrices
During generation, we only add one new token at a time
Previous tokens' K and V values don't change when generating new tokens
KV caching stores these K and V values to avoid recomputing them

