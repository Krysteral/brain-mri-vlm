"""Decode-free classification: score the four labels from the prefill logits.

The fine-tuned model answers with " <label>" followed by <end_of_utterance>, and the four
answers start with four different tokens (" gli", " mening", " not", " pituitary"). Greedy
generation therefore fixes the label at its first token. Restricting that first-token argmax
to the four label tokens returns the same label whenever the unrestricted argmax is a label
token, and skips every cached decoding step. Each prediction records whether the
unrestricted argmax was a label token, so any image where this differs from greedy
generation stays visible.
"""
from mri_vlm.inference.evaluate import LABELS


def label_token_ids(tokenizer, labels=LABELS):
    """First token of " <label>" for each label, the form the fine-tuned model generates."""
    ids = {}
    for label in labels:
        tokens = tokenizer(' ' + label, add_special_tokens=False).input_ids
        if not tokens:
            raise ValueError(f'Label {label!r} has no tokens')
        ids[label] = tokens[0]
    if len(set(ids.values())) != len(ids):
        raise ValueError('Labels must start with distinct tokens for first-token scoring')
    return ids


def generation_position_ids(attention_mask):
    """The position ids ``generate`` builds for a left-padded prompt."""
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    return position_ids


def pick_labels(last_logits, token_ids):
    """Choose a label per row from next-token logits of shape [batch, vocab]."""
    labels = list(token_ids)
    columns = [token_ids[label] for label in labels]
    scores = last_logits.float()[:, columns]
    top = last_logits.argmax(dim=-1).tolist()
    chosen = scores.argmax(dim=-1).tolist()
    results = []
    for row, index in enumerate(chosen):
        values = scores[row].tolist()
        runner_up = max(v for i, v in enumerate(values) if i != index)
        results.append(dict(prediction=labels[index], token_id=columns[index],
                            label_logits=dict(zip(labels, values)), margin=values[index] - runner_up,
                            top_token_id=top[row], top_token_is_label=top[row] in columns))
    return results


def score_batch(model, inputs, token_ids):
    """One prefill forward pass; no cache, no decoding steps."""
    import torch
    with torch.inference_mode():
        output = model(**inputs, position_ids=generation_position_ids(inputs['attention_mask']),
                       use_cache=False, logits_to_keep=1)
    return pick_labels(output.logits[:, -1, :], token_ids)
