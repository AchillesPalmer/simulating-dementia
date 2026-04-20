import torch
import torch.nn.functional as F
import torch.nn as nn
import random
import copy
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from contextlib import contextmanager
import pandas as pd
import os


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def add_weight_noise(model, noise_std=1e-3):
    """
    Adds (in-place) Gaussian noise (mean 0, std=noise_std) to all parameters of the model.
    """
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                noise = torch.randn_like(param) * noise_std
                param.add_(noise)
    return model


def downweight_residual_weights(model, weighting=0.5):
    """
    Permanently downweights residual connections by scaling output projections.
    """
    assert 0.0 <= weighting <= 1.0

    for name, param in model.named_parameters():
        # Attention output projection
        if "attn" in name.lower() and "out_proj.weight" in name.lower():
            param.data.mul_(weighting)
        # MLP / FFN output projection
        if any(k in name.lower() for k in ["mlp", "ffn", "feed_forward"]) and "weight" in name.lower():
            param.data.mul_(weighting)

    return model


def zero_out_weights(model, fraction=0.1):
    """
    Sets a fraction of trainable weights in the model to zero, in-place.

    Args:
        model: PyTorch model whose parameters will be modified.
        fraction: Float between 0 and 1 indicating the fraction of weights to zero out.
    """
    assert 0.0 <= fraction <= 1.0

    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                flat_param = param.view(-1)
                num_to_zero = int(fraction * flat_param.numel())

                if num_to_zero > 0:
                    idx = torch.randperm(flat_param.numel())[:num_to_zero]
                    print('idx', idx)
                    flat_param[idx] = 0.0

    return model


def zero_out_nodes(model, fraction=0.1):
    """
    Sets all connections to and from a fraction of nodes in linear layers to zero.

    Args:
        model: PyTorch model (usually a transformer) to modify in-place.
        fraction: Float between 0 and 1, fraction of nodes to zero out.
    """

    assert 0.0 <= fraction <= 1.0, "Fraction must be between 0 and 1."

    with torch.no_grad():
        for name, module in model.named_modules():
            # Only target Linear layers
            if isinstance(module, nn.Linear):
                weight = module.weight  # shape [out_features, in_features]

                out_features, in_features = weight.shape
                num_nodes_out = int(fraction * out_features)
                num_nodes_in = int(fraction * in_features)

                # Randomly select output nodes to zero (rows of weight)
                if num_nodes_out > 0:
                    out_idx = torch.randperm(out_features)[:num_nodes_out]
                    weight[out_idx, :] = 0.0

                # Randomly select input nodes to zero (columns of weight)
                if num_nodes_in > 0:
                    in_idx = torch.randperm(in_features)[:num_nodes_in]
                    weight[:, in_idx] = 0.0

                # Optionally, also zero the bias for output nodes
                if module.bias is not None and num_nodes_out > 0:
                    module.bias[out_idx] = 0.0

    return model


def generate_text(model, tokenizer, prompt="Once upon a time", max_new_tokens=1000, device="cuda"):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.9,
        top_p=0.95
    )

    token_ids = outputs[0].tolist()
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return text, token_ids

def run_chatbot(model, tokenizer, device="cuda", max_new_tokens=1000):
    """
    Launches an interactive shell session with the (damaged) model.
    """
    chat_history = ""
    # chat_history = "System: You are a clear and helpful assistant. Please help the user with their request.\n"
    print("\n--- Chatbot Session Started (type 'exit' or 'quit' to stop) ---")
    print(f"Device: {device}")
    
    while True:
        user_input = input("\nUser: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        elif user_input.lower() == "clear":
            os.system("clear")      # Clear terminal
            chat_history = ""       # Reset chat history
            print("\n--- Chatbot cleared. Start fresh. ---")
            continue

        chat_history += f"User: {user_input}\nAssistant:"

        inputs = tokenizer(chat_history, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        new_tokens = outputs[0][inputs['input_ids'].shape[-1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)

        stop_sequences = ["User:", "Assistant:", "System:"]
        first_stop_idx = len(response)
        for seq in stop_sequences:
            idx = response.find(seq)
            if idx != -1 and idx < first_stop_idx:
                first_stop_idx = idx
        
        clean_response = response[:first_stop_idx].strip()

        print(f"Assistant: {clean_response}")

        chat_history += f" {clean_response}\n"

import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat with a 'damaged' language model.")
    
    parser.add_argument("--model", type=str, default="gpt2", 
                        help="Model name/path from HuggingFace (e.g., gpt2, EleutherAI/pythia-160m)")
    parser.add_argument("--type", type=str, default="noise", 
                        choices=["noise", "zero_weights", "zero_nodes", "residual"],
                        help="Type of damage to apply to the model weights.")
    parser.add_argument("--amount", type=float, default=0.001, 
                        help="The intensity of the damage (noise std, fraction to zero, etc.)")
    parser.add_argument("--seed", type=int, default=42, 
                        help="Random seed for reproducibility.")

    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"\n[1/3] Loading Model: {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, 
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto"
    )

    # Apply Damage
    print(f"[2/3] Applying '{args.type}' damage with intensity {args.amount}...")
    if args.type == "noise":
        model = add_weight_noise(model, noise_std=args.amount)
    elif args.type == "zero_weights":
        model = zero_out_weights(model, fraction=args.amount)
    elif args.type == "zero_nodes":
        model = zero_out_nodes(model, fraction=args.amount)
    elif args.type == "residual":
        model = downweight_residual_weights(model, weighting=args.amount)

    # Launch Chat
    print(f"[3/3] Launching chat on {device}...")
    try:
        run_chatbot(model, tokenizer, device=device)
    except KeyboardInterrupt:
        print("\nSession ended by user.")
        
