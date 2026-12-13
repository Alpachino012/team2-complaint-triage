"""Shared-encoder multi-task classifier for product / issue / sub-issue.

mode="flat"          independent heads on one encoder:  p(product|x), p(issue|x), p(sub-issue|x)
                     (E2 BERT/RoBERTa, E3 DeBERTa; a single-task model is the same with one head)
mode="hierarchical"  chain rule, as in guide section 3.4 (E4):
                       p(product, issue, sub-issue | x) = p(product|x) p(issue|product,x) p(sub-issue|product,issue,x)
                     The issue head sees the text plus a learned embedding of the product; the
                     sub-issue head sees the text plus embeddings of product and issue. Each
                     conditional may only choose children observed with that parent in train, so
                     every combination the model can output is valid. Training uses the gold
                     parents (teacher forcing), which is exactly the joint log-likelihood. At
                     inference the parents are marginalised out rather than hard-decided.

Optional hierarchy-aware loss for flat mode (guide 3.4, option 3): -log P(the independently
predicted labels form a valid triple), weighted by loss.consistency_weight.

All heads: Linear(H, k) -> GELU -> dropout -> Linear(k, C), so flat and hierarchical differ only
in the conditioning.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from ..eval.hierarchy import TASKS, Hierarchy

NEG = -1e9  # logit for children that are invalid under a parent


def nll(logp: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None = None, gamma: float = 0.0) -> torch.Tensor:
    """Cross-entropy from log-probabilities; optional class weights and focal term (1 - p_y)^gamma."""
    lpy = logp.gather(1, y[:, None]).squeeze(1)
    loss = -lpy
    if gamma:
        loss = loss * (1.0 - lpy.exp()).clamp_min(0.0).pow(gamma)
    if weight is not None:
        w = weight[y]
        return (loss * w).sum() / w.sum().clamp_min(1e-12)
    return loss.mean()


def _log_group_sum(logv: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """log sum_{j: index[j]=c} exp(logv[:, j]) for every class c."""
    p = torch.zeros(logv.shape[0], n, device=logv.device, dtype=logv.dtype).index_add_(1, index, logv.exp())
    return p.clamp_min(1e-30).log()


class ComplaintClassifier(nn.Module):
    def __init__(self, mcfg: dict, n_classes: dict[str, int], tasks: list[str], hierarchy: Hierarchy):
        super().__init__()
        self.mode, self.pooling, self.tasks, self.n_classes = mcfg["mode"], mcfg["pooling"], list(tasks), n_classes
        if self.mode not in ("flat", "hierarchical"):
            raise ValueError(f"model.mode must be flat or hierarchical, got {self.mode}")
        if self.mode == "hierarchical" and self.tasks != list(TASKS):
            raise ValueError("hierarchical mode needs all three tasks")
        if mcfg.get("encoder_config"):  # deploy bundle: architecture only, weights come from the checkpoint
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(mcfg["encoder_config"]))
        else:
            self.encoder = AutoModel.from_pretrained(mcfg["name"], dtype=torch.float32)
        if mcfg.get("grad_checkpointing"):
            self.encoder.gradient_checkpointing_enable()
        H, k = self.encoder.config.hidden_size, mcfg["head_hidden"]
        self.drop = nn.Dropout(mcfg["dropout"])
        self.proj = nn.ModuleDict({t: nn.Linear(H, k) for t in self.tasks})
        self.out = nn.ModuleDict({t: nn.Linear(k, n_classes[t]) for t in self.tasks})
        if self.mode == "hierarchical":
            self.parent_issue = nn.Embedding(n_classes["product"], k)   # product   -> issue head
            self.parent_sub_p = nn.Embedding(n_classes["product"], k)   # product   -> sub-issue head
            self.parent_sub_i = nn.Embedding(n_classes["issue"], k)     # issue     -> sub-issue head
            for e in (self.parent_issue, self.parent_sub_p, self.parent_sub_i):
                nn.init.normal_(e.weight, std=0.02)
        h = hierarchy
        buffers = {"issue_mask": h.issue_mask, "sub_mask": h.sub_mask, "pair_lookup": h.pair_lookup,
                   "pair_p": h.pairs[:, 0], "pair_i": h.pairs[:, 1], "trip_pair": h.triple_pair,
                   "trip_p": h.triples[:, 0], "trip_i": h.triples[:, 1], "trip_s": h.triples[:, 2]}
        for name, arr in buffers.items():  # rebuilt from label_maps, so not saved in checkpoints
            self.register_buffer(name, torch.as_tensor(arr), persistent=False)

    def _pool(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return hidden[:, 0]
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(1) / m.sum(1).clamp_min(1.0)

    def _hidden(self, t: str, z: torch.Tensor, parent: torch.Tensor | None = None) -> torch.Tensor:
        a = self.proj[t](z)                                   # (B, k)
        if parent is not None:                                # one row per candidate parent
            a = a.unsqueeze(1) + parent.unsqueeze(0)          # (B, n_parents, k)
        return self.drop(F.gelu(a))

    def forward(self, input_ids: torch.Tensor | None, attention_mask: torch.Tensor, return_embedding: bool = False,
                inputs_embeds: torch.Tensor | None = None) -> dict:
        """`inputs_embeds` replaces `input_ids` (integrated gradients interpolates in embedding space).
        out["lse"][t] = logsumexp of the raw logits of each unconditional head, for the energy OOD score."""
        if inputs_embeds is not None:
            hs = self.encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask).last_hidden_state
        else:
            hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        emb = self._pool(hs, attention_mask)
        z = self.drop(emb)
        out: dict = {"lse": {}}
        if self.mode == "flat":
            out["logp"] = {}
            for t in self.tasks:
                logits = self.out[t](self._hidden(t, z)).float()
                out["lse"][t] = torch.logsumexp(logits, -1)
                out["logp"][t] = F.log_softmax(logits, -1)
        else:
            logits_p = self.out["product"](self._hidden("product", z)).float()
            out["lse"]["product"] = torch.logsumexp(logits_p, -1)
            lp = F.log_softmax(logits_p, -1)                                                           # (B, P)
            li = self.out["issue"](self._hidden("issue", z, self.parent_issue.weight)).float()         # (B, P, I)
            li = F.log_softmax(li.masked_fill(~self.issue_mask, NEG), -1)
            pair_emb = self.parent_sub_p.weight[self.pair_p] + self.parent_sub_i.weight[self.pair_i]   # (Np, k)
            ls = self.out["subissue"](self._hidden("subissue", z, pair_emb)).float()                   # (B, Np, S)
            ls = F.log_softmax(ls.masked_fill(~self.sub_mask, NEG), -1)
            l_pair = lp[:, self.pair_p] + li[:, self.pair_p, self.pair_i]                              # log p(p, i)
            l_trip = l_pair[:, self.trip_pair] + ls[:, self.trip_pair, self.trip_s]                    # log p(p, i, s)
            out["cond"] = {"product": lp, "issue": li, "subissue": ls}
            out["logp"] = {"product": lp,
                           "issue": _log_group_sum(l_pair, self.pair_i, self.n_classes["issue"]),
                           "subissue": _log_group_sum(l_trip, self.trip_s, self.n_classes["subissue"])}
            out["joint_logp"] = {"pair": l_pair, "triple": l_trip}  # over Hierarchy.pairs / .triples
        if return_embedding:
            out["embedding"] = emb.float()
        return out

    def compute_loss(self, out: dict, y: dict, lcfg: dict, class_weights: dict) -> tuple[torch.Tensor, dict]:
        w, gamma = lcfg["weights"], float(lcfg.get("focal_gamma") or 0.0)
        parts: dict[str, torch.Tensor] = {}
        if self.mode == "flat":
            for t in self.tasks:
                parts[t] = nll(out["logp"][t], y[t], class_weights.get(t), gamma)
        else:
            c, yp, yi, ys = out["cond"], y["product"], y["issue"], y["subissue"]
            b = torch.arange(len(yp), device=yp.device)
            parts["product"] = nll(c["product"], yp, class_weights.get("product"), gamma)
            parts["issue"] = nll(c["issue"][b, yp], yi, class_weights.get("issue"), gamma)
            pair = self.pair_lookup[yp, yi]
            ok = pair >= 0  # always true on train; a pair unseen in train cannot be scored
            parts["subissue"] = (nll(c["subissue"][b[ok], pair[ok]], ys[ok], class_weights.get("subissue"), gamma)
                                 if ok.any() else c["product"].new_zeros(()))
        total = sum(float(w[t]) * parts[t] for t in self.tasks)
        cw = float(lcfg.get("consistency_weight") or 0.0)
        if cw > 0:
            lp = out["logp"]
            log_valid = torch.logsumexp(lp["product"][:, self.trip_p] + lp["issue"][:, self.trip_i]
                                        + lp["subissue"][:, self.trip_s], dim=1)
            parts["consistency"] = -log_valid.mean()
            total = total + cw * parts["consistency"]
        return total, parts


def param_groups(model: nn.Module, ocfg: dict) -> list[dict]:
    """Encoder and heads get separate learning rates; biases and norm weights get no weight decay."""
    groups: dict[tuple[bool, bool], list] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups.setdefault((name.startswith("encoder."), p.ndim >= 2), []).append(p)
    return [{"params": ps, "lr": ocfg["lr_encoder"] if enc else ocfg["lr_head"],
             "weight_decay": ocfg["weight_decay"] if decay else 0.0}
            for (enc, decay), ps in groups.items()]
