"""Optional causal-language-model reranking for grouped oronym candidates.

The deterministic searcher remains independent of this module. Model weights
and runtime dependencies are loaded only when a caller explicitly instantiates
this adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LMScore:
    total_nll: float
    mean_token_nll: float
    token_count: int


class CausalLMReranker:
    """Small optional reranker using a Hugging Face causal language model."""

    def __init__(self, model_name: str = "distilgpt2", device: str = "cpu"):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("transformers and torch are required for LM reranking") from exc
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        self.model_name = model_name
        self._score_cache: dict[str, LMScore] = {}

    def score_text(self, text: str) -> LMScore:
        if text in self._score_cache:
            return self._score_cache[text]
        # Lowercase lexical fragments are scored as continuations rather than
        # complete punctuated sentences. That is the correct fluency question
        # for candidate oronym readings embedded in a larger lyric.
        encoded = self.tokenizer(text, return_tensors="pt")
        ids = encoded["input_ids"]
        bos = self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
        if bos is not None:
            ids = self.torch.cat([self.torch.tensor([[bos]], dtype=ids.dtype), ids], dim=1)
        input_ids = ids.to(self.device)
        if input_ids.shape[1] < 2:
            return LMScore(999.0, 999.0, int(input_ids.shape[1]))
        with self.torch.no_grad():
            output = self.model(input_ids=input_ids, labels=input_ids)
        token_count = int(input_ids.shape[1] - 1)
        total = float(output.loss.item()) * token_count
        result = LMScore(total_nll=total, mean_token_nll=total / max(token_count, 1), token_count=token_count)
        self._score_cache[text] = result
        return result

    def score_texts(self, texts: list[str]) -> list[LMScore]:
        return [self.score_text(text) for text in texts]

    def rerank_output(
        self,
        output: dict,
        lm_weight: float = 0.70,
        max_members_per_group: int = 3,
    ) -> dict:
        """Rerank the groups already present in a search output.

        Resegmented groups remain before seam-preserving groups. Within those
        classes, ordering combines the deterministic cost with mean token NLL.
        The best-scoring orthographic member can become the group
        representative because homophone spellings often have very different
        surface fluency.
        """
        reranked_groups = []
        for item in output.get("results", []):
            members = [item] + [member for member in item.get("members", []) if member["reading"] != item["reading"]]
            scored_members = []
            for member in members[:max_members_per_group]:
                lm = self.score_text(member["reading"].lower())
                deterministic = float(member["cost"])
                combined = lm_weight * lm.mean_token_nll + (1.0 - lm_weight) * deterministic
                scored_members.append((combined, lm, member))
            if not scored_members:
                continue
            combined, lm, representative_member = min(scored_members, key=lambda part: (part[0], part[2]["cost"]))
            group = dict(item)
            if tuple(representative_member["words"]) != tuple(item["words"]):
                group["reading"] = representative_member["reading"]
                group["words"] = representative_member["words"]
            group["lm_score"] = {
                "model": self.model_name,
                "mean_token_nll": round(lm.mean_token_nll, 6),
                "total_nll": round(lm.total_nll, 6),
                "token_count": lm.token_count,
                "lm_weight": lm_weight,
                "combined_cost": round(combined, 6),
            }
            reranked_groups.append(group)

        reranked_groups.sort(
            key=lambda item: (
                0 if item.get("boundary_relation") == "resegmented" else 1,
                item["lm_score"]["combined_cost"],
            )
        )
        for rank, item in enumerate(reranked_groups, 1):
            item["rank"] = rank
        result = dict(output)
        result["results"] = reranked_groups
        result["result_count"] = len(reranked_groups)
        result["lm_reranking"] = {"model": self.model_name, "lm_weight": lm_weight, "max_members_per_group": max_members_per_group}
        return result
