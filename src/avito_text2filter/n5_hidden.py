"""BIO tagging of text evidence for conditions outside the supplied filter catalog."""

import random

from .n5 import HIDDEN_TYPES, hidden_key


LABELS = ("O", *(f"{prefix}-{kind}" for kind in HIDDEN_TYPES for prefix in ("B", "I")))


def _token_labels(offsets, spans):
    seen = set()
    indices = []
    for start, end in offsets:
        if start == end:
            indices.append(-100)
            continue
        evidence = next((span for span in spans if span[0] <= start and end <= span[1]), None)
        if evidence is None:
            indices.append(0)
            continue
        prefix = "I" if evidence in seen else "B"
        indices.append(LABELS.index(prefix + "-" + evidence[2]))
        seen.add(evidence)
    return indices


def _decode(offsets, labels, probabilities, threshold):
    output = []
    active = False
    for (start, end), label, score in zip(offsets, labels, probabilities, strict=True):
        prefix, _, kind = label.partition("-")
        if end <= start or score < threshold or not kind:
            active = False
            continue
        if prefix == "I" and active and output[-1][-1] == kind:
            output[-1] = (output[-1][0], end, kind)
        elif prefix == "B":
            output.append((start, end, kind))
        else:
            active = False
            continue
        active = True
    return output


def train_hidden(rows, base, out, *, steps=200):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.manual_seed(26120219)
    torch.set_num_threads(4)
    lookup = dict(enumerate(LABELS))
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(
        base, local_files_only=True, id2label=lookup,
        label2id={label: i for i, label in lookup.items()}, num_labels=len(LABELS),
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    positives, negatives = [], []
    for row in rows:
        spans = [hidden_key(item) for item in row["unresolved"] if item["reason"] == "hidden"]
        (positives if spans else negatives).append((row["query"], spans))
    if not positives or not negatives:
        raise ValueError("BIO training requires positive and negative queries")
    rng = random.Random(26120219)
    for _ in range(steps):
        queries, spans = zip(*rng.choices(positives, k=8), *rng.choices(negatives, k=8), strict=True)
        encoded = tokenizer(list(queries), padding=True, max_length=128, truncation=True,
                            return_tensors="pt", return_offsets_mapping=True)
        offsets = encoded.pop("offset_mapping").tolist()
        targets = torch.tensor([_token_labels(layout, gold) for layout, gold in zip(offsets, spans, strict=True)])
        loss = model(**encoded.to(device), labels=targets.to(device)).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return {"positive_queries": len(positives), "negative_queries": len(negatives),
            "steps": steps, "device": device}


def hidden_runner(path):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    model = AutoModelForTokenClassification.from_pretrained(path, local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def infer_batch(queries, threshold):
        encoded = tokenizer(list(queries), return_tensors="pt", truncation=True, padding=True,
                            max_length=128, return_offsets_mapping=True)
        offsets = encoded.pop("offset_mapping").tolist()
        with torch.inference_mode():
            scores, labels = model(**encoded).logits.softmax(dim=-1).max(dim=-1)
        return [
            _decode(layout, [LABELS[i] for i in indices], probabilities, threshold)
            for layout, indices, probabilities in zip(offsets, labels.tolist(), scores.tolist(), strict=True)
        ]

    def infer(query, threshold):
        return infer_batch([query], threshold)[0]

    infer.batch = infer_batch
    return infer
