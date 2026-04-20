import random
import re
import pickle
from itertools import product
from collections import defaultdict
from collections import Counter
import numpy as np
from contextlib import contextmanager
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib.pyplot as plt
import torch
import math
from scipy.optimize import curve_fit

import nltk
nltk.download('punkt')
nltk.download("punkt_tab")

import spacy
from spacy import displacy
import benepar
nlp = spacy.load('en_core_web_sm')

import pandas as pd
import glob
import os
import ast
import sys


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def measure_repetition(texts, tokens, n=1):
    if tokens is None:
        return np.nan

    values = []

    for seq in tokens:
        if seq is None:
            continue

        n_grams = list(nltk.ngrams(seq, n))

        if len(n_grams) == 0:
            continue

        unique_n_grams = set(n_grams)
        values.append(len(unique_n_grams) / len(n_grams))

    if len(values) == 0:
        return np.nan

    return sum(values) / len(values)


@torch.no_grad()
def measure_perplexity(model, tokens, tokenizer):

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    attention_mask = (tokens != tokenizer.pad_token_id).long()
    outputs = model(tokens, attention_mask=attention_mask)
    logits = outputs.logits

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = tokens[:, 1:].contiguous().clone()

    shift_labels[shift_labels == tokenizer.pad_token_id] = -100

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum"
    )

    num_tokens = (shift_labels != -100).sum()

    if num_tokens == 0:
        return float("nan")

    loss = loss / num_tokens
    return torch.exp(loss).item()

def make_delta_ppl_measure(perturbation, gold_tokenizer, gold_model):

    def measure(texts, tokens=None):
        if not texts:
            return float("nan")

        deltas = []

        for text in texts:

            for item in perturbation(text):
                print('item', item)

                # Original perplexity
                orig_tokens = gold_tokenizer(item[0], return_tensors="pt").input_ids.to(gold_model.device)
                pplo = measure_perplexity(gold_model, orig_tokens, gold_tokenizer)

                # Perturbed perplexity
                pert_tokens = gold_tokenizer(item[1], return_tensors="pt").to(gold_model.device)
                pplp = measure_perplexity(gold_model, pert_tokens.input_ids, gold_tokenizer)

                deltas.append(pplp - pplo)

        valid = [d for d in deltas if not math.isnan(d)]
        return sum(valid) / len(valid) if valid else float("nan")

    return measure


def should_lowercase(word, spacy_token):

    if word == "I":
        return False

    if word.startswith("I'"):
        return False

    if spacy_token.pos_ == "PROPN":
        return False

    return True


def split_custom(text):
    pattern = r"[A-Za-z0-9' ]+|[^A-Za-z0-9' ]+ *"
    parts = re.findall(pattern, text)
    return [p for p in parts if p.strip()]

def group_into_sentences(parts):
    sentences = []
    current = ""
    end_of_sentence = False

    for part in parts:

        is_ascii = re.fullmatch(r"[A-Za-z0-9' ]+", part) is not None
        is_eos_punct = (
            not is_ascii and
            any(p in part for p in ".!?")
        )

        if end_of_sentence and is_ascii:
            sentences.append(current.strip())
            current = ""
            end_of_sentence = False

        current += part

        if is_eos_punct:
            end_of_sentence = True

    if current.strip():
        sentences.append(current.strip())

    return sentences


def syntactic(text, _unused=None):
    parts = split_custom(text)

    original_sentences = group_into_sentences(parts)

    shuffled_parts = []

    for part in parts:

        if re.fullmatch(r"[A-Za-z0-9' ]+", part):

            trailing_spaces = len(part) - len(part.rstrip(" "))
            core = part.rstrip(" ")

            if not core.strip():
                shuffled_parts.append(part)
                continue

            words = core.split()

            if len(words) <= 1:
                shuffled_parts.append(part)
                continue

            doc = nlp(" ".join(words))

            if should_lowercase(words[0], doc[0]):
                words[0] = words[0].lower()

            random.shuffle(words)

            if not shuffled_parts or shuffled_parts[-1].strip()[-1] in ".!?":
                words[0] = words[0][0].upper() + words[0][1:]

            new_part = " ".join(words) + (" " * trailing_spaces)
            shuffled_parts.append(new_part)

        else:
            shuffled_parts.append(part)

    perturbed_sentences = group_into_sentences(shuffled_parts)

    return list(zip(original_sentences, perturbed_sentences))


def discourse(text):
    parts = split_custom(text)

    original_sentences = group_into_sentences(parts)

    orig_text_str = " ".join(s.strip() for s in original_sentences if s.strip())

    shuffled_sentences = original_sentences.copy()
    random.shuffle(shuffled_sentences)

    shuffled_text_str = " ".join(s.strip() for s in shuffled_sentences if s.strip())

    return [(orig_text_str, shuffled_text_str)]

    
nltk.download('brown')

def build_bucketed_pools():
    counters = {
        'NN': Counter(), 'NNS': Counter(),
        'VB': Counter(), 'VBD': Counter(),
        'JJ': Counter(), 'RB': Counter()
    }

    for sentence in nltk.corpus.brown.tagged_sents():
        for word, tag in sentence:
            word_lower = word.lower()
            if tag in ['VB', 'VBP', 'VBZ']:
                counters['VB'][word_lower] += 1
            elif tag in counters:
                counters[tag][word_lower] += 1

    bucketed_pools = defaultdict(lambda: defaultdict(list))
    word_to_freq = {}

    for tag, counts in counters.items():
        for word, freq in counts.items():
            bucket_id = freq.bit_length()
            bucketed_pools[tag][bucket_id].append(word)
            word_to_freq[(word, tag)] = bucket_id

    return bucketed_pools, word_to_freq

BUCKETED_POOLS, WORD_MAP = build_bucketed_pools()

def semantic(text, swap_prob=1.0):
    doc = nlp(text)
    new_tokens = []

    for token in doc:
        tag = token.tag_
        word_lower = token.text.lower()

        pool_key = None
        if tag == "NN": pool_key = "NN"
        elif tag == "NNS": pool_key = "NNS"
        elif tag in ["VB", "VBP", "VBZ"]: pool_key = "VB"
        elif tag == "VBD": pool_key = "VBD"
        elif tag == "JJ": pool_key = "JJ"
        elif tag == "RB": pool_key = "RB"
        current_bucket = WORD_MAP.get((word_lower, pool_key))

        if pool_key and current_bucket and random.random() < swap_prob:
            possible_replacements = BUCKETED_POOLS[pool_key][current_bucket]
            replacement = random.choice(possible_replacements)

            if token.text[0].isupper():
                replacement = replacement.capitalize()
            new_tokens.append(replacement)
        else:
            new_tokens.append(token.text)

    result = ""
    for i, token in enumerate(new_tokens):
        result += token
        if i < len(new_tokens) - 1:
            if new_tokens[i+1] not in [".", ",", "!", "?", ";", ":"]:
                result += " "
    return [(text, result)]


def measure_avg_sentence_length(texts, gold_tokenizer):

    if not texts:
        return float("nan")

    lengths = []

    for corpus in texts:
        for text in corpus:

            parts = split_custom(text)
            sentences = group_into_sentences(parts)

            for sent in sentences:

                sent = sent.strip()
                if not sent:
                    continue

                tokens = gold_tokenizer(
                    sent,
                    return_tensors="pt"
                ).input_ids

                lengths.append(tokens.shape[-1])

    return sum(lengths) / len(lengths) if lengths else float("nan")


def measure_avg_complexity(texts):

    if not texts:
        return float("nan"), float("nan")

    longests = []
    avgs = []

    def chain_length(token):
        length = 0
        current = token
        while current.head != current:
            length += 1
            current = current.head
        return length

    for corpus in texts:
        for text in corpus:

            parts = split_custom(text)
            sentences = group_into_sentences(parts)

            for sent in sentences:

                sent = sent.strip()
                if not sent:
                    continue

                doc = nlp(sent)

                for s in doc.sents:
                    lengths = [chain_length(tok) for tok in s]

                    if lengths:
                        longests.append(max(lengths))
                        avgs.append(sum(lengths) / len(lengths))

    if not longests:
        return float("nan"), float("nan")

    return sum(avgs) / len(avgs) if avgs else float("nan")


def multiplot(data_dict, show_legend=True, max_val=None, min_val=None):

    plt.figure(figsize=(12, 6))

    for key, data in data_dict.items():
        damage_amounts = list(data[0])
        raw_values = list(data[1])

        # Safety check for baseline
        assert(damage_amounts[0] == 0)
        baseline = raw_values[0]

        if baseline == 0:
            continue

        # Normalize all values including the baseline (which becomes 1.0)
        normalized_values = [v / baseline for v in raw_values]

        # Handle filtering for max_val and min_val
        if max_val is not None or min_val is not None:
            filtered_pairs = []
            for i, (d, v) in enumerate(zip(damage_amounts, normalized_values)):
                if i == 0:
                    # Always keep baseline
                    filtered_pairs.append((d, v))
                else:
                    if (max_val is None or v <= max_val) and (min_val is None or v >= min_val):
                        filtered_pairs.append((d, v))

            if len(filtered_pairs) < 2:
                continue

            d_plot, v_plot = zip(*filtered_pairs)
        else:
            d_plot, v_plot = damage_amounts, normalized_values

        # Log scale fix: map 0 to a value slightly smaller than the first noise step
        first_noise_step = min([d for d in damage_amounts if d > 0])
        pseudo_zero = first_noise_step * 0.5
        d_plot_log = [d if d > 0 else pseudo_zero for d in d_plot]

        plt.plot(d_plot_log, v_plot, label=key, marker="o", markersize=4)


def parse_list_string(value):
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            try:
                return ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return value
    return value


def main():

    from tqdm import tqdm
    tqdm.pandas()

    folder_path = "analysis"

    def safe_apply(x, fn, y=None):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return np.nan
        return fn(x, y)

    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    df = pd.concat((pd.read_csv(file) for file in csv_files), ignore_index=True)
    df = df.apply(lambda col: col.map(parse_list_string))

    MODEL_NAMES = [
        "gpt2",
        "mistralai/Mistral-7B-v0.1",
        "allenai/Olmo-3-1025-7B",
    ]

    experiments = [
        "add_weight_noise",
        # "zero_out_weights",
        # "zero_out_nodes"
        ]

    sds = [
        # 42, 43, 44, 45, 46,
        # 47, 48, 49, 50, 51,
        52, 53, 54, 55, 56,
        57, 58, 59, 60, 61,
        ]

    chosen_model_name = "EleutherAI/pythia-410m"

    chosen_tokenizer = AutoTokenizer.from_pretrained(chosen_model_name)
    chosen_model = AutoModelForCausalLM.from_pretrained(
        chosen_model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    chosen_model.eval()

    measures = {
        # "Sent Length (avg)": lambda x, y: measure_avg_sentence_length(x, chosen_tokenizer),
        # "Sent Complexity (avg)": lambda x, y: measure_avg_complexity(x),
        # "Perplexity (avg)": lambda x, y: measure_avg_perplexity(x, chosen_tokenizer, chosen_model),
        "Repetition (n=4)": lambda x, y: measure_repetition(x, y, 4),
        "Syntactic Delta PPL": make_delta_ppl_measure(syntactic, chosen_tokenizer, chosen_model),
        "Semantic Delta PPL": make_delta_ppl_measure(semantic, chosen_tokenizer, chosen_model),
        "Discourse Delta PPL": make_delta_ppl_measure(discourse, chosen_tokenizer, chosen_model),
    }

    for name, fn in measures.items():
        df[name] = df["texts"].progress_apply(lambda x: safe_apply(x, fn, None))

    df.to_csv("analysis_results.csv", index=False)

    cols_to_norm = [
        "Repetition (n=4)",
        "Syntactic Delta PPL",
        "Semantic Delta PPL",
        "Discourse Delta PPL"
    ]

    def normalize_group(g):
        baseline_row = g[g["damage amount"] == 0]

        if baseline_row.empty:
            return None  

        baseline = baseline_row.iloc[0][cols_to_norm]

        # avoid division by zero
        if (baseline == 0).any():
            return None

        g = g.copy()

        for c in cols_to_norm:
            g[c] = g[c] / baseline[c]

        return g


    df_norm = (
        df.groupby(["model_name", "intervention", "seed"], group_keys=False)
        .apply(normalize_group)
        .dropna()
    )

    from scipy.optimize import curve_fit
    from scipy.stats import r2_score

    def logistic(x, L, k, x0):
        return L / (1 + np.exp(-k * (x - x0)))

    results = []

    metrics = cols_to_norm

    for metric in metrics:
        x = df_norm["damage amount"].values
        y = df_norm[metric].values

        # initial guesses help stability
        p0 = [
            max(y),      # L
            0.1,         # k
            np.median(x) # x0
        ]

        try:
            popt, pcov = curve_fit(logistic, x, y, p0=p0, maxfev=10000)

            L, k, x0 = popt
            y_pred = logistic(x, *popt)

            r2 = r2_score(y, y_pred)

            result = {
                "metric": metric,
                "L (asymptote)": L,
                "k (steepness)": k,
                "x0 (midpoint)": x0,
                "r2": r2
            }

            results.append(result)

            print(f"\nMetric: {metric}")
            print(result)

        except Exception as e:
            print(f"Failed for {metric}: {e}")

    out_df = pd.DataFrame(results)

    os.makedirs("output", exist_ok=True)

    out_df.to_csv("output/logistic_fit_results.csv", index=False)


if __name__ == "__main__":
    main()