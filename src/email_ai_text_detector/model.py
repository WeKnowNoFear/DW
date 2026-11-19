"""Архитектура Full Union: DANN mDeBERTa + BiGRU + BIO-CRF + SentenceAux.

"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import DebertaV2ForSequenceClassification
from transformers.utils import ModelOutput


@dataclass
class BoundaryDANNOutput(ModelOutput):
    logits: torch.Tensor = None
    token_logits: torch.Tensor = None  # BIO emissions from BiGRU, before CRF
    sentence_logits: torch.Tensor = None  # sentence-level Human/AI auxiliary logits
    domain_logits: torch.Tensor = None


class LinearChainCRF(nn.Module):
    """Batched linear-chain CRF. transition[i, j] means tag i -> tag j."""

    def __init__(self, num_tags: int, constrain_o_to_i: bool = True):
        super().__init__()
        self.num_tags = int(num_tags)
        self.constrain_o_to_i = bool(constrain_o_to_i and self.num_tags == 3)
        self.start_transitions = nn.Parameter(torch.zeros(self.num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(self.num_tags))
        self.transitions = nn.Parameter(torch.zeros(self.num_tags, self.num_tags))

        # For BIO labels [O, B-AI, I-AI], O -> I-AI is invalid.
        # Do NOT prohibit I-AI as the first tag: a window may start inside an AI span.
        invalid = torch.zeros(self.num_tags, self.num_tags, dtype=torch.bool)
        if self.constrain_o_to_i:
            invalid[0, 2] = True
        self.register_buffer("invalid_transition_mask", invalid, persistent=False)

    def _check(self, emissions, tags=None, mask=None):
        if emissions.ndim != 3 or emissions.shape[-1] != self.num_tags:
            raise ValueError(f"emissions must be [batch, seq, {self.num_tags}]")
        if emissions.shape[1] < 1:
            raise ValueError("CRF sequence length must be at least one")
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)
        else:
            mask = mask.to(device=emissions.device, dtype=torch.bool)
        if mask.shape != emissions.shape[:2]:
            raise ValueError("mask shape must match emissions [batch, seq]")
        if tags is not None and tags.shape != emissions.shape[:2]:
            raise ValueError("tags shape must match emissions [batch, seq]")
        return mask

    def _transition_scores(self):
        scores = self.transitions.float()
        if self.constrain_o_to_i:
            scores = scores.masked_fill(self.invalid_transition_mask, -10000.0)
        return scores

    def _log_partition(self, emissions, mask):
        emissions = emissions.float()
        transitions = self._transition_scores().unsqueeze(0)
        alpha = self.start_transitions.float().unsqueeze(0) + emissions[:, 0]
        for t in range(1, emissions.shape[1]):
            scores = alpha.unsqueeze(2) + transitions + emissions[:, t].unsqueeze(1)
            next_alpha = torch.logsumexp(scores, dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), next_alpha, alpha)
        return torch.logsumexp(alpha + self.end_transitions.float().unsqueeze(0), dim=1)

    def neg_log_likelihood(self, emissions, tags, mask):
        mask = self._check(emissions, tags, mask)
        emissions = emissions.float()
        tags = tags.long().clone()
        tags[~mask] = 0
        lengths = mask.long().sum(dim=1).clamp_min(1)

        # Vectorized gold-path score (avoids a Python loop over all tokens).
        emission_scores = emissions.gather(2, tags.unsqueeze(-1)).squeeze(-1)
        gold = self.start_transitions.float()[tags[:, 0]] + emission_scores[:, 0]
        if emissions.shape[1] > 1:
            transitions = self._transition_scores()
            transition_scores = transitions[tags[:, :-1], tags[:, 1:]]
            active = mask[:, 1:].float()
            gold = gold + ((transition_scores + emission_scores[:, 1:]) * active).sum(dim=1)

        last_tags = tags.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)
        gold = gold + self.end_transitions.float()[last_tags]
        log_z = self._log_partition(emissions, mask)
        return ((log_z - gold) / lengths.float()).mean()

    @torch.no_grad()
    def marginals(self, emissions, mask):
        """Return normalized P(tag_t | full sequence), shape [B, L, K]."""
        mask = self._check(emissions, mask=mask)
        emissions = emissions.float()
        batch_size, seq_len, _ = emissions.shape
        transitions = self._transition_scores().unsqueeze(0)

        alpha = self.start_transitions.float().unsqueeze(0) + emissions[:, 0]
        forward = [alpha]
        for t in range(1, seq_len):
            scores = alpha.unsqueeze(2) + transitions + emissions[:, t].unsqueeze(1)
            candidate = torch.logsumexp(scores, dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), candidate, alpha)
            forward.append(alpha)
        log_z = torch.logsumexp(alpha + self.end_transitions.float().unsqueeze(0), dim=1)

        beta = self.end_transitions.float().unsqueeze(0).expand(batch_size, -1)
        backward = [None] * seq_len
        backward[-1] = beta
        for t in range(seq_len - 2, -1, -1):
            scores = transitions + emissions[:, t + 1].unsqueeze(1) + beta.unsqueeze(1)
            candidate = torch.logsumexp(scores, dim=2)
            beta = torch.where(mask[:, t + 1].unsqueeze(1), candidate, beta)
            backward[t] = beta

        log_probs = torch.stack(
            [forward[t] + backward[t] - log_z.unsqueeze(1) for t in range(seq_len)],
            dim=1,
        )
        probs = torch.exp(log_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pad_probs = torch.zeros_like(probs)
        pad_probs[..., 0] = 1.0
        return torch.where(mask.unsqueeze(-1), probs, pad_probs)

    @torch.no_grad()
    def decode(self, emissions, mask):
        """Viterbi decode; returns a list of variable-length tag-id lists."""
        mask = self._check(emissions, mask=mask)
        emissions = emissions.float()
        batch_size, seq_len, _ = emissions.shape
        lengths = mask.long().sum(dim=1)
        transitions = self._transition_scores().unsqueeze(0)
        score = self.start_transitions.float().unsqueeze(0) + emissions[:, 0]
        backpointers = []
        for t in range(1, seq_len):
            candidate = score.unsqueeze(2) + transitions
            best_score, best_previous = candidate.max(dim=1)
            next_score = best_score + emissions[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), next_score, score)
            backpointers.append(best_previous)
        score = score + self.end_transitions.float().unsqueeze(0)
        best_tags = score.argmax(dim=1)
        decoded = torch.zeros((batch_size, seq_len), dtype=torch.long, device=emissions.device)
        for t in range(seq_len - 1, -1, -1):
            valid_at_t = lengths > t
            decoded[:, t] = torch.where(valid_at_t, best_tags, torch.zeros_like(best_tags))
            if t > 0:
                previous = backpointers[t - 1].gather(1, best_tags.unsqueeze(1)).squeeze(1)
                best_tags = torch.where(valid_at_t, previous, best_tags)
        decoded_cpu = decoded.cpu().tolist()
        lengths_cpu = lengths.cpu().tolist()
        return [decoded_cpu[i][:int(length)] for i, length in enumerate(lengths_cpu)]


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class DANNBoundaryBiGRUCRF(DebertaV2ForSequenceClassification):
    def __init__(
            self, config, num_domains=43, num_bio_labels=3,
            bigru_hidden_size=256, bigru_num_layers=2, bigru_dropout=0.10,
            crf_constrain_o_to_i=True,
    ):
        super().__init__(config)
        self.bigru_hidden_size = int(bigru_hidden_size)
        self.bigru_num_layers = int(bigru_num_layers)
        self.bigru_dropout = float(bigru_dropout)
        config.bigru_hidden_size = self.bigru_hidden_size
        config.bigru_num_layers = self.bigru_num_layers
        config.bigru_dropout = self.bigru_dropout
        config.num_bio_labels = int(num_bio_labels)
        config.num_domains = int(num_domains)
        config.crf_constrain_o_to_i = bool(crf_constrain_o_to_i)
        config.sentence_aux_classes = 2

        self.bigru = nn.GRU(
            input_size=config.hidden_size,
            hidden_size=self.bigru_hidden_size,
            num_layers=self.bigru_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.bigru_dropout if self.bigru_num_layers > 1 else 0.0,
        )
        self.bio_classifier = nn.Linear(self.bigru_hidden_size * 2, num_bio_labels)
        self.sentence_classifier = nn.Linear(self.bigru_hidden_size * 2, 2)
        self.bio_crf = LinearChainCRF(num_bio_labels, constrain_o_to_i=crf_constrain_o_to_i)
        self.domain_head = nn.Linear(config.hidden_size, num_domains)
        self.grl_alpha = 0.0

        # Stable initialization for the added sequence-labeling layers.
        for name, param in self.bigru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        nn.init.xavier_uniform_(self.bio_classifier.weight)
        nn.init.zeros_(self.bio_classifier.bias)

    def forward(
            self, input_ids=None, attention_mask=None, sequence_lengths=None,
            sentence_ids=None, num_sentence_slots=None, **kwargs
    ):
        encoded = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = encoded.last_hidden_state
        pooled_output = self.pooler(sequence_output)

        # Pack sequences so padding tokens do not contaminate backward GRU states.
        if sequence_lengths is None:
            lengths_cpu = attention_mask.long().sum(dim=1).detach().cpu()
        else:
            lengths_cpu = sequence_lengths.detach().to(device="cpu", dtype=torch.long)
        packed = pack_padded_sequence(
            self.dropout(sequence_output), lengths_cpu,
            batch_first=True, enforce_sorted=False,
        )
        packed_gru, _ = self.bigru(packed)
        gru_output, _ = pad_packed_sequence(
            packed_gru, batch_first=True, total_length=sequence_output.shape[1]
        )

        doc_logits = self.classifier(self.dropout(pooled_output))
        dropped_gru = self.dropout(gru_output)
        token_logits = self.bio_classifier(dropped_gru)

        sentence_logits = None
        if sentence_ids is not None:
            sentence_ids = sentence_ids.to(device=gru_output.device, dtype=torch.long)
            if sentence_ids.shape != input_ids.shape:
                raise ValueError("sentence_ids must have the same [batch, sequence] shape as input_ids")
            if num_sentence_slots is None:
                raise ValueError("num_sentence_slots is required when sentence_ids are provided")
            num_sentence_slots = int(num_sentence_slots)
            if num_sentence_slots < 1:
                raise ValueError("num_sentence_slots must be >= 1")

            valid_sentence_token = sentence_ids >= 0
            safe_sentence_ids = sentence_ids.clamp_min(0)
            hidden_size = dropped_gru.shape[-1]
            sentence_features = dropped_gru.new_zeros(
                (dropped_gru.shape[0], num_sentence_slots, hidden_size)
            )
            sentence_features.scatter_add_(
                1,
                safe_sentence_ids.unsqueeze(-1).expand(-1, -1, hidden_size),
                dropped_gru * valid_sentence_token.unsqueeze(-1).to(dropped_gru.dtype),
            )
            sentence_counts = dropped_gru.new_zeros(
                (dropped_gru.shape[0], num_sentence_slots)
            )
            sentence_counts.scatter_add_(
                1, safe_sentence_ids, valid_sentence_token.to(dropped_gru.dtype)
            )
            sentence_features = sentence_features / sentence_counts.clamp_min(1.0).unsqueeze(-1)
            sentence_logits = self.sentence_classifier(self.dropout(sentence_features))

        reversed_features = _GradientReversal.apply(pooled_output, self.grl_alpha)
        domain_logits = self.domain_head(reversed_features)
        return BoundaryDANNOutput(
            logits=doc_logits,
            token_logits=token_logits,
            sentence_logits=sentence_logits,
            domain_logits=domain_logits,
        )
