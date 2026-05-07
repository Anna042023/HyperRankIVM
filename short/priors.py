from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoModel, AutoTokenizer, GPT2Model, GPT2Tokenizer
    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False


@dataclass
class PriorOutput:
    ontology_embeddings: torch.Tensor
    bert_embeddings: torch.Tensor
    gpt2_embeddings: torch.Tensor
    fused_prior: torch.Tensor


class SimpleGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        deg = adj.sum(-1, keepdim=True).clamp_min(1.0)
        x = adj @ x / deg
        return self.linear(x)


class OntologyGCN(nn.Module):
    def __init__(self, num_nodes: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        self.node_embed = nn.Parameter(torch.randn(num_nodes, hidden_dim) * 0.02)
        self.layers = nn.ModuleList([SimpleGCNLayer(hidden_dim, hidden_dim) for _ in range(num_layers)])

    def forward(self, adj: torch.Tensor) -> torch.Tensor:
        x = self.node_embed
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


class FrozenTextEncoder:
    def __init__(
        self,
        bert_model_name: str,
        gpt2_model_name: str,
        device: str,
        use_bert: bool = True,
        use_gpt2: bool = True,
        bert_local_path: Optional[str] = None,
        gpt2_local_path: Optional[str] = None,
        local_files_only: bool = True,
    ):
        self.device = device
        self.use_bert = use_bert
        self.use_gpt2 = use_gpt2
        self.bert_loaded = False
        self.gpt2_loaded = False
        self.bert_tokenizer = None
        self.bert_model = None
        self.gpt2_tokenizer = None
        self.gpt2_model = None

        if _HAS_TRANSFORMERS and use_bert:
            try:
                src = bert_local_path or bert_model_name
                self.bert_tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=local_files_only)
                self.bert_model = AutoModel.from_pretrained(src, output_hidden_states=True, local_files_only=local_files_only).to(device)
                self.bert_model.eval()
                for p in self.bert_model.parameters():
                    p.requires_grad = False
                self.bert_loaded = True
            except Exception:
                pass

        if _HAS_TRANSFORMERS and use_gpt2:
            try:
                src = gpt2_local_path or gpt2_model_name
                self.gpt2_tokenizer = GPT2Tokenizer.from_pretrained(src, local_files_only=local_files_only)
                if self.gpt2_tokenizer.pad_token is None:
                    self.gpt2_tokenizer.pad_token = self.gpt2_tokenizer.eos_token
                self.gpt2_model = GPT2Model.from_pretrained(src, output_hidden_states=True, local_files_only=local_files_only).to(device)
                self.gpt2_model.eval()
                for p in self.gpt2_model.parameters():
                    p.requires_grad = False
                self.gpt2_loaded = True
            except Exception:
                pass

    @staticmethod
    def _hashed_embed(text: str, dim: int, salt: str) -> np.ndarray:
        raw = (salt + "::" + text).encode("utf-8")
        digest = hashlib.sha256(raw).digest()
        seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(dim).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-6)

    def encode_bert(self, texts: List[str]) -> torch.Tensor:
        if not self.use_bert or not self.bert_loaded:
            arr = np.stack([self._hashed_embed(t, 768, "bert") for t in texts], axis=0)
            return torch.tensor(arr, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            toks = self.bert_tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            out = self.bert_model(**toks)
            hs = out.hidden_states[-4:]
            stacked = torch.stack(hs, dim=0).mean(0)
            mask = toks["attention_mask"].unsqueeze(-1)
            return ((stacked * mask).sum(1) / mask.sum(1).clamp_min(1)).detach()

    def encode_gpt2(self, texts: List[str]) -> torch.Tensor:
        if not self.use_gpt2 or not self.gpt2_loaded:
            arr = np.stack([self._hashed_embed(t, 768, "gpt2") for t in texts], axis=0)
            return torch.tensor(arr, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            toks = self.gpt2_tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            out = self.gpt2_model(**toks)
            hs = out.hidden_states[:7]
            hs = hs[1:7] if len(hs) >= 7 else hs
            stacked = torch.stack(hs, dim=0).mean(0)
            mask = toks["attention_mask"].unsqueeze(-1)
            return ((stacked * mask).sum(1) / mask.sum(1).clamp_min(1)).detach()


class PriorFusion(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, ontology_emb: torch.Tensor, bert_emb: torch.Tensor, gpt2_emb: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([ontology_emb, bert_emb, gpt2_emb], dim=-1))


class PriorBuilder(nn.Module):
    def __init__(
        self,
        num_vars: int,
        ontology_hidden_dim: int,
        ontology_layers: int,
        prior_proj_dim: int,
        bert_model_name: str,
        gpt2_model_name: str,
        device: str,
        use_frozen_bert: bool = True,
        use_frozen_gpt2: bool = True,
        bert_local_path: Optional[str] = None,
        gpt2_local_path: Optional[str] = None,
        local_files_only: bool = True,
    ):
        super().__init__()
        self.device = device
        self.ontology_gcn = OntologyGCN(num_vars, ontology_hidden_dim, ontology_layers)
        self.text_encoder = FrozenTextEncoder(
            bert_model_name=bert_model_name,
            gpt2_model_name=gpt2_model_name,
            device=device,
            use_bert=use_frozen_bert,
            use_gpt2=use_frozen_gpt2,
            bert_local_path=bert_local_path,
            gpt2_local_path=gpt2_local_path,
            local_files_only=local_files_only,
        )
        self.fusion = PriorFusion(ontology_hidden_dim + 768 + 768, prior_proj_dim)

    def forward(self, descriptions: Dict[str, str], adj: np.ndarray, variable_names: List[str]) -> PriorOutput:
        adj_t = torch.tensor(adj, dtype=torch.float32, device=self.device)
        ontology_emb = self.ontology_gcn(adj_t)
        texts = [descriptions[v] for v in variable_names]
        bert_emb = self.text_encoder.encode_bert(texts)
        gpt2_emb = self.text_encoder.encode_gpt2(texts)
        fused = self.fusion(ontology_emb, bert_emb, gpt2_emb)
        return PriorOutput(ontology_emb, bert_emb, gpt2_emb, fused)
