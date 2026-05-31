# Mini GPT Recipes

A small decoder-only Transformer in PyTorch trained on a tiny set of recipes for proof of concept.

- character-level tokenizer
- token and position embeddings
- causal self-attention
- Transformer blocks
- custom training loop
- validation loss estimate
- text generation

## Run

```bash
python3 mini_gpt_recipes.py
```

## Try a Different Prompt

```bash
python3 mini_gpt_recipes.py --prompt "Title: Garlic "
```

## Use Your Own Recipes

Replace `data/recipes.txt` with more recipes in the same general style:

```text
Title: Recipe Name
Ingredients:
- ingredient
- ingredient

Instructions:
Step-by-step cooking instructions.
```
