import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional


class CharacterTokenizer:
    def __init__(self, text):
        # character-level tokenizer: predict the next unique character
        self.characters = sorted(set(text))
        self.character_to_integer = {
            character: integer for integer, character in enumerate(self.characters)
        }
        self.integer_to_character = {
            integer: character for integer, character in enumerate(self.characters)
        }

    @property
    def vocabulary_size(self):
        return len(self.characters)

    def encode(self, text):
        return [self.character_to_integer[character] for character in text]

    def decode(self, integers):
        return "".join(self.integer_to_character[integer] for integer in integers)


class CausalSelfAttention(nn.Module):
    def __init__(self, model_dimension, number_of_attention_heads, context_length, dropout):
        super().__init__()
        if model_dimension % number_of_attention_heads != 0:
            raise ValueError("model_dimension must be divisible by number_of_attention_heads")

        # Multi-head attention: splits model dimension into smaller
        # attention heads for parallelization
        self.number_of_attention_heads = number_of_attention_heads
        self.head_dimension = model_dimension // number_of_attention_heads

        # qkv projection
        self.qkv_projection = nn.Linear(
            model_dimension, 3 * model_dimension
        )
        self.output_projection = nn.Linear(model_dimension, model_dimension)
        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

        # each token may look at earlier tokens but not future tokens (lower triangular mask)
        causal_mask = torch.tril(torch.ones(context_length, context_length))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, context_length, context_length))

    def forward(self, hidden_states):
        batch_size, sequence_length, model_dimension = hidden_states.shape

        # Project current hidden states into query, key, and value vectors
        qkv = self.qkv_projection(hidden_states)
        query, key, value = qkv.chunk(3, dim=-1)

        # Reshape from (batch, sequence, model_dimension)
        # to (batch, attention_heads, sequence, head_dimension)
        # (each attention head can run independently)
        query = query.view( batch_size, sequence_length,
            self.number_of_attention_heads, self.head_dimension,
        ).transpose(1, 2)

        key = key.view(
            batch_size, sequence_length,
            self.number_of_attention_heads, self.head_dimension,
        ).transpose(1, 2)

        value = value.view(
            batch_size, sequence_length,
            self.number_of_attention_heads, self.head_dimension,
        ).transpose(1, 2)

        # Attention scores
        attention_scores = query @ key.transpose(-2, -1)
        attention_scores = attention_scores / math.sqrt(self.head_dimension)

        # Mask future positions (-inf goes to zero probability after softmax)
        attention_scores = attention_scores.masked_fill(
            self.causal_mask[:, :, :sequence_length, :sequence_length] == 0,
            float("-inf"),
        )

        # Softmax
        attention_weights = functional.softmax(attention_scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)

        attended_values = attention_weights @ value
        attended_values = attended_values.transpose(1, 2).contiguous()
        attended_values = attended_values.view(batch_size, sequence_length, model_dimension)

        projected_values = self.output_projection(attended_values)
        return self.residual_dropout(projected_values)


class TransformerBlock(nn.Module):
    def __init__(self, model_dimension, number_of_attention_heads, context_length, dropout):
        super().__init__()
        self.attention_layer_norm = nn.LayerNorm(model_dimension)
        self.self_attention = CausalSelfAttention(
            model_dimension=model_dimension,
            number_of_attention_heads=number_of_attention_heads,
            context_length=context_length,
            dropout=dropout,
        )
        self.feed_forward_layer_norm = nn.LayerNorm(model_dimension)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dimension, 4 * model_dimension),
            nn.GELU(),
            nn.Linear(4 * model_dimension, model_dimension),
            nn.Dropout(dropout),
        )

    def forward(self, hidden_states):
        hidden_states = hidden_states + self.self_attention(
            self.attention_layer_norm(hidden_states)
        )
        hidden_states = hidden_states + self.feed_forward(
            self.feed_forward_layer_norm(hidden_states)
        )
        return hidden_states


class RecipeGPT(nn.Module):
    def __init__(
        self,
        vocabulary_size,
        context_length,
        model_dimension,
        number_of_attention_heads,
        number_of_layers,
        dropout,
    ):
        super().__init__()
        self.context_length = context_length

        # Token embeddings (character IDs), position embeddings (location)
        self.token_embedding = nn.Embedding(vocabulary_size, model_dimension)
        self.position_embedding = nn.Embedding(context_length, model_dimension)

        # model is stack of identical Transformer blocks
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    model_dimension=model_dimension,
                    number_of_attention_heads=number_of_attention_heads,
                    context_length=context_length,
                    dropout=dropout,
                )
                for _ in range(number_of_layers)
            ]
        )
        self.final_layer_norm = nn.LayerNorm(model_dimension)
        self.language_model_head = nn.Linear(model_dimension, vocabulary_size)

    def forward(self, token_indices, target_indices=None):
        batch_size, sequence_length = token_indices.shape
        if sequence_length > self.context_length:
            raise ValueError("Cannot process a sequence longer than context_length")

        # add token and position info to each token before passing through Transformer stack
        position_indices = torch.arange(sequence_length, device=token_indices.device)
        hidden_states = self.token_embedding(token_indices)
        hidden_states = hidden_states + self.position_embedding(position_indices)

        for transformer_block in self.transformer_blocks:
            hidden_states = transformer_block(hidden_states)

        hidden_states = self.final_layer_norm(hidden_states)

        # language-model head converts hidden states to logits (one score
        # for each possible next char)
        logits = self.language_model_head(hidden_states)

        loss = None
        if target_indices is not None:
            # Cross entropy loss
            loss = functional.cross_entropy(
                logits.view(batch_size * sequence_length, -1),
                target_indices.view(batch_size * sequence_length),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_indices,
        maximum_new_tokens,
        temperature=1.0,
        top_k=None,
    ):
        for _ in range(maximum_new_tokens):
            # generation: keep only the most recent context_length tokens
            # (maximum seq length the model was trained on)
            context_indices = token_indices[:, -self.context_length :]
            logits, _ = self(context_indices)

            # want prediction for next token only
            next_token_logits = logits[:, -1, :] / temperature

            if top_k is not None:
                # Top-k sampling (removes all but k most likely next tokens)
                top_values, _ = torch.topk(next_token_logits, top_k)
                minimum_top_value = top_values[:, [-1]]
                next_token_logits = torch.where(
                    next_token_logits < minimum_top_value,
                    torch.full_like(next_token_logits, float("-inf")),
                    next_token_logits,
                )

            probabilities = functional.softmax(next_token_logits, dim=-1)
            next_token_indices = torch.multinomial(probabilities, num_samples=1)

            # Append sampled token, repeat
            token_indices = torch.cat((token_indices, next_token_indices), dim=1)

        return token_indices


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_recipe_text(data_path):
    return Path(data_path).read_text(encoding="utf-8")


def split_data(encoded_text, training_fraction=0.9):
    # validation split
    split_index = int(training_fraction * len(encoded_text))
    training_data = torch.tensor(encoded_text[:split_index], dtype=torch.long)
    validation_data = torch.tensor(encoded_text[split_index:], dtype=torch.long)
    return training_data, validation_data


def get_batch(data, batch_size, context_length, device):
    # Each training example asks model to predict the next char:
    # input:  data[i : i + context_length]
    # target: data[i + 1 : i + context_length + 1]
    maximum_start_index = len(data) - context_length - 1
    start_indices = torch.randint(maximum_start_index, (batch_size,))
    input_batch = torch.stack(
        [data[start_index : start_index + context_length] for start_index in start_indices]
    )
    target_batch = torch.stack(
        [
            data[start_index + 1 : start_index + context_length + 1]
            for start_index in start_indices
        ]
    )
    return input_batch.to(device), target_batch.to(device)


@torch.no_grad()
def estimate_loss(
    model,
    training_data,
    validation_data,
    batch_size,
    context_length,
    evaluation_batches,
    device,
):
    # Evaluation: don't need gradients when measuring loss
    model.eval()
    losses_by_split = {}
    for split_name, split_data_tensor in (
        ("train", training_data),
        ("validation", validation_data),
    ):
        losses = torch.zeros(evaluation_batches)
        for batch_index in range(evaluation_batches):
            input_batch, target_batch = get_batch(
                split_data_tensor, batch_size, context_length, device
            )
            _, loss = model(input_batch, target_batch)
            losses[batch_index] = loss.item()
        losses_by_split[split_name] = losses.mean().item()
    model.train()
    return losses_by_split


def train(args):
    torch.manual_seed(args.random_seed)
    device = choose_device()

    # Load recipe text, build tokenizer from characters, encode as integer token IDs
    recipe_text = load_recipe_text(args.data_path)
    tokenizer = CharacterTokenizer(recipe_text)
    encoded_text = tokenizer.encode(recipe_text)
    training_data, validation_data = split_data(encoded_text)

    model = RecipeGPT(
        vocabulary_size=tokenizer.vocabulary_size,
        context_length=args.context_length,
        model_dimension=args.model_dimension,
        number_of_attention_heads=args.number_of_attention_heads,
        number_of_layers=args.number_of_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"Device: {device}")
    print(f"Vocabulary size: {tokenizer.vocabulary_size}")
    print(f"Training characters: {len(training_data)}")
    print(f"Validation characters: {len(validation_data)}")
    print(f"Model parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")

    for step in range(args.training_steps + 1):
        if step % args.evaluation_interval == 0:
            # periodically estimate train and validation loss on random batches
            losses = estimate_loss(
                model=model,
                training_data=training_data,
                validation_data=validation_data,
                batch_size=args.batch_size,
                context_length=args.context_length,
                evaluation_batches=args.evaluation_batches,
                device=device,
            )
            print(
                f"step {step}: "
                f"train loss {losses['train']:.4f}, "
                f"validation loss {losses['validation']:.4f}"
            )

        # optimization step: sample batch, compute loss, backprop,
        # clip large gradients, update model weights
        input_batch, target_batch = get_batch(
            training_data, args.batch_size, args.context_length, device
        )
        _, loss = model(input_batch, target_batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip_norm)
        optimizer.step()

    # Checkpoint: save weights, vocabulary, architecture settings
    checkpoint_path = Path(args.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "characters": tokenizer.characters,
            "model_arguments": {
                "vocabulary_size": tokenizer.vocabulary_size,
                "context_length": args.context_length,
                "model_dimension": args.model_dimension,
                "number_of_attention_heads": args.number_of_attention_heads,
                "number_of_layers": args.number_of_layers,
                "dropout": args.dropout,
            },
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")

    # Generate one sample at the end
    prompt_indices = torch.tensor(
        [tokenizer.encode(args.prompt)],
        dtype=torch.long,
        device=device,
    )
    generated_indices = model.generate(
        prompt_indices,
        maximum_new_tokens=args.maximum_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print("\nGenerated recipe sample:\n")
    print(tokenizer.decode(generated_indices[0].tolist()))


def parse_args():
    parser = argparse.ArgumentParser(description="Train a tiny GPT on recipe text.")
    parser.add_argument("--data-path", default="data/recipes.txt")
    parser.add_argument("--checkpoint-path", default="checkpoints/recipe_gpt.pt")
    parser.add_argument("--training-steps", type=int, default=300)
    parser.add_argument("--evaluation-interval", type=int, default=100)
    parser.add_argument("--evaluation-batches", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--model-dimension", type=int, default=96)
    parser.add_argument("--number-of-attention-heads", type=int, default=4)
    parser.add_argument("--number-of-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--random-seed", type=int, default=1337)
    parser.add_argument("--prompt", default="Title: ")
    parser.add_argument("--maximum-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
