"""Independent single-rank OPCD baseline for the public Miles starter.

Megatron calls this through its standard custom-loss interface. We use the
pre-update training logits in the backward pass and a separate, frozen HF
model for the context-prefixed teacher. Nothing is requested from SGLang
besides the normal student completions.
"""
from functools import lru_cache
import json
import os
from pathlib import Path

import torch


def context_tokens(tokenizer, context, template):
    """Verify that adding the system message prepends a fixed token prefix."""
    user = {"role": "user", "content": "Hello"}
    system = {"role": "system", "content": context}

    def render(messages):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template)
        return tokenizer.encode(text, add_special_tokens=False)

    student = render([user])
    teacher = render([system, user])
    size = len(teacher) - len(student)
    if size <= 0 or teacher[size:] != student:
        raise ValueError("The template does not produce a context prefix")
    return teacher[:size]


@lru_cache(maxsize=1)
def load_teacher(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    settings = json.loads(os.environ["HARBOR_OPCD"])
    model_path = settings["teacher_hf"]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    context = Path(settings["context_file"]).read_text(encoding="utf-8").strip()
    prefix = context_tokens(tok, context, settings["template_kwargs"])
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).requires_grad_(False).eval().to(device)
    return model, torch.tensor(prefix, device=device, dtype=torch.long), settings


@torch.no_grad()
def teacher_rows(model, prefix, sequences, lengths):
    """Return hidden states predicting response tokens, excluding right padding."""
    inputs = [torch.cat((prefix, tokens.long())) for tokens in sequences]
    padded = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=0)
    # Right padding follows all selected rows. Causal attention cannot see it.
    hidden = model.model(input_ids=padded, use_cache=False).last_hidden_state
    return torch.cat([hidden[i, ids.numel() - r - 1:ids.numel() - 1]
                      for i, (ids, r) in enumerate(zip(inputs, lengths, strict=True))])


def topk_terms(student_logits, teacher_logits, top_k):
    """Differentiate p and log p, keeping the teacher and selected support fixed."""
    if student_logits.shape != teacher_logits.shape or not 0 < top_k <= student_logits.shape[-1]:
        raise ValueError("Incompatible OPCD vocabulary or top-k")
    logits = student_logits.float()
    indices = logits.detach().topk(top_k, dim=-1).indices
    log_p = logits.log_softmax(-1).gather(-1, indices)
    with torch.no_grad():
        log_q = teacher_logits.float().log_softmax(-1).gather(-1, indices)
    terms = (log_p.exp() * (log_p - log_q)).sum(-1)
    return terms, indices, log_p.detach(), log_q


class StepRecords:
    """Accumulate the actual training rows across dynamic microbatches."""

    def __init__(self):
        self.step = 0
        self.rows = []

    def add(self, sequences, masks, lengths, ids, log_p, log_q, batch_size, directory):
        pieces = [t.detach().cpu().split(lengths) for t in (ids, log_p, log_q)]
        for tokens, mask, length, support, old, teacher in zip(sequences, masks, lengths, *pieces, strict=True):
            self.rows.append(dict(
                tokens=tokens.detach().long().cpu(), loss_masks=mask.detach().cpu(),
                response_lengths=length, opcd_topk_ids=support,
                opcd_old_topk_logprobs=old, opcd_teacher_topk_logprobs=teacher,
            ))
        if len(self.rows) < batch_size:
            return
        if len(self.rows) != batch_size:
            raise RuntimeError("A microbatch crossed an optimizer step")
        numerator, denominator = 0.0, 0
        for row in self.rows:
            p = row["opcd_old_topk_logprobs"].double()
            q = row["opcd_teacher_topk_logprobs"].double()
            mask = row["loss_masks"].double()
            numerator += float(((p.exp() * (p - q)).sum(-1) * mask).sum())
            denominator += int(mask.sum())
        payload = {k: [row[k] for row in self.rows] for k in self.rows[0]}
        payload.update(step=self.step, loss=numerator / denominator)
        directory.mkdir(exist_ok=True, parents=True)
        file = directory / f"step_{self.step:03d}_rank_0.pt"
        partial = file.with_suffix(".tmp")
        torch.save(payload, partial)
        partial.replace(file)
        self.rows.clear()
        self.step += 1


_records = StepRecords()


def loss_function(args, batch, logits, sum_of_sample_mean):
    from miles.backends.training_utils.loss_hub.logit_processors import get_responses
    from miles.backends.training_utils.parallel import get_parallel_state

    ps = get_parallel_state()
    if not args.calculate_per_token_loss or any(axis.size != 1 for axis in (ps.cp, ps.tp, ps.intra_dp)):
        raise ValueError("This baseline requires token normalization and a single training rank")
    model, prefix, settings = load_teacher(logits.device)
    sequences = batch["unconcat_tokens"]
    lengths = [int(n) for n in batch["response_lengths"]]
    if any(n <= 0 or n >= s.numel() for n, s in zip(lengths, sequences, strict=True)):
        raise ValueError("Empty response or missing student prompt")
    masks = batch["loss_masks"]
    hidden = teacher_rows(model, prefix, sequences, lengths)
    responses = get_responses(
        logits, args=args, unconcat_tokens=sequences, total_lengths=batch["total_lengths"],
        response_lengths=lengths, max_seq_lens=batch.get("max_seq_lens"),
    )
    student = torch.cat([chunk for chunk, _ in responses])
    if len(student) != sum(lengths):
        raise RuntimeError("Missing response logits")
    head = model.get_output_embeddings()
    parts = []
    # Bound the extra teacher logits buffer even for a large microbatch.
    for i in range(0, len(student), 256):
        with torch.no_grad():
            q = head(hidden[i:i + 256])
        parts.append(topk_terms(student[i:i + 256, :q.shape[-1]], q, settings["top_k"]))
    terms, indices, log_p, log_q = [torch.cat(col) for col in zip(*parts, strict=True)]
    # Miles computes the global loss-token count and Megatron divides the
    # accumulated gradients by it once, after the last microbatch.
    loss = sum_of_sample_mean(terms)
    _records.add(sequences, masks, lengths, indices, log_p, log_q, args.global_batch_size,
                 Path(settings["steps"]))
    return loss, {"loss": loss.detach().clone()}
