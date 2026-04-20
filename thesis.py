import torch
import torch.nn.functional as F
import torch.nn as nn
import random
import copy
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from contextlib import contextmanager
import pandas as pd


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


def generate_text(model, tokenizer, prompt="Once upon a time", max_new_tokens=100, device="cuda"):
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


def generation_experiment(model,
                          model_name,
                          tokenizer,
                          intervention,
                          damage_amount,
                          seed,
                          *,
                          max_generation=500,
                          device="cuda",
                          prompts=['Once upon a time']):

    generated_texts = []
    generated_tokens = []

    for prompt in prompts:
        text, token = generate_text(
            model,
            tokenizer,
            max_new_tokens=max_generation,
            prompt=prompt,
            device=device
        )
        generated_texts.append(text)
        generated_tokens.append(token)

        print(text)

    item = {
        "model_name": model_name,
        "intervention": intervention.__name__,
        "damage_amount": damage_amount,
        "seed": seed,
        "texts": generated_texts,
        "tokens": generated_tokens,
    }

    return item


def main(seeds, model_names, experiments, prompts, max_generation):

    set_seed(seeds[0])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for model_name in model_names:

        print(f"\n=== Loading {model_name} ===")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32 ,# if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )

        for experiment in experiments:

            intervention = experiment[0]
            rows = []

            for damage_amount in experiment[1]:

                for seed in seeds:

                    print("\n\nEXPERIMENT:", intervention.__name__, 'of', damage_amount, 'to', model_name, 'with seed', seed, '\n')

                    model = copy.deepcopy(base_model)
                    model = add_weight_noise(model, noise_std=damage_amount)

                    result = generation_experiment(model,
                                model_name,
                                tokenizer,
                                intervention,
                                damage_amount,
                                seed=seed,
                                max_generation=max_generation,
                                device=device,
                                prompts=prompts)

                    rows.append(result)

                    del model
                    torch.cuda.empty_cache()

            df = pd.DataFrame(rows)
            df.to_csv(f"./output/{model_name.replace('/', '_')}_{intervention.__name__}_output.csv", index=False)

        del base_model
        torch.cuda.empty_cache()


if __name__ == "__main__":

    sds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62]

    maxgen = 500

    models = [
        "allenai/Olmo-3-1025-7B",
        "gpt2",
        "mistralai/Mistral-7B-v0.1",
        # "allenai/OLMo-1B-hf",
        # "allenai/Olmo-3-1125-32B",
        # "allenai/Olmo-3-7B-Instruct",
        # "EleutherAI/pythia-6.9b",
        # "EleutherAI/pythia-12b",
        # "meta-llama/Llama-2-7b-hf",
        # "meta-llama/Meta-Llama-3-8B",
    ]

    noise_stds1 = [
        1.000e-01, 6.310e-02, 3.981e-02, 2.512e-02, 1.585e-02,
        1.000e-02, 6.310e-03, 3.981e-03, 2.512e-03, 1.585e-03,
        1.000e-03, 6.310e-04, 3.981e-04, 2.512e-04, 1.585e-04,
        1.000e-04, 6.310e-05, 3.981e-05, 2.512e-05, 1.585e-05, 0
    ]

    expmnts = [
        # (add_weight_noise, noise_stds1),
        (zero_out_weights, noise_stds1),
        (zero_out_nodes, noise_stds1),
    ]

    myprompts = [
        'Once upon a time ',
        'Butterflies are a species of insect and',
        'The first step in winding a clock is',
        'When arguing on the case of the moral status of animals',
        'The late 1800s marked the start of',
        'Modern approaches to teaching arithmetic',
        'Piano composers have historically',
        'How do you feel about',
        'The days evaporated under heat of the sun, marking the start of',
        'Lights up on an elegant parlor.',
        'I am worried about',
        'My friends told me',
        'I have finally realized that',
        'I was born',
        'In order to get better I have been trying to',
        'When my brain was getting a little different I',
        'Thinking back to a story in my life I',
        'Things that people use for transportation include',
        'In the picture there',
        'I will tell you a bit about my family. They are',
        'A list of animals includes',
        'Some words that begin with the letter f are',
    ]

    main(sds, models, expmnts, myprompts, maxgen)

