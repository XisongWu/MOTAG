"""GCN encoders, per-omics knowledge retrieval, optional PPI gate and classifier."""
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
"""Per-gene, per-omics retrieval from category embeddings. PyTorch 1.8+."""
import math
import torch
from torch import nn


class OmicsKnowledgeAttention(nn.Module):
    def __init__(self, hidden_dim, text_dim=768, num_blocks=5,
                 active_codes=('mut', 'meth', 'exp', 'cnv'), query_mode='specific', use_block_embedding=True,
                 text_fusion='additive', modulation_strength=0.5,
                 node_text_modulation=True, omics_gate=True,
                 omics_fusion='adaptive'):
        super().__init__()
        self.active_codes = tuple(active_codes)
        self.num_blocks = num_blocks
        self.hidden_dim = hidden_dim
        if query_mode not in ('specific','shared','uniform','residual_text_to_omics','shared_equal_gate'):
            raise ValueError('Invalid query_mode')
        self.query_mode = query_mode
        self.use_block_embedding = use_block_embedding
        if text_fusion not in ('additive','normalized_additive','scale','film'):
            raise ValueError('Invalid text_fusion')
        if not 0 < modulation_strength <= 1:
            raise ValueError('modulation_strength must be in (0,1]')
        self.text_fusion = text_fusion
        self.modulation_strength = modulation_strength
        if omics_fusion not in ('adaptive', 'uniform'):
            raise ValueError('omics_fusion must be adaptive or uniform')
        self.node_text_modulation = bool(node_text_modulation)
        self.omics_gate = bool(omics_gate)
        self.omics_fusion = omics_fusion
        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.block_embedding = nn.Parameter(torch.empty(num_blocks, hidden_dim))
        nn.init.normal_(self.block_embedding, std=0.02)
        self.queries = nn.ModuleDict({c: nn.Linear(hidden_dim, hidden_dim)
                                      for c in self.active_codes})
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.outputs = nn.ModuleDict({c: nn.Linear(hidden_dim, hidden_dim, bias=False)
                                      for c in self.active_codes})
        self.gates = nn.ModuleDict({c: nn.Linear(hidden_dim * 2, hidden_dim)
                                    for c in self.active_codes})
        self.view_score = (nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                         nn.Tanh(), nn.Linear(hidden_dim, 1))
                           if omics_fusion == 'adaptive' else None)
        if query_mode == 'residual_text_to_omics':
            if text_fusion != 'normalized_additive':
                raise ValueError('Residual text Query requires normalized_additive')
            # Preserve the RNG stream for all common modules, including classifier.
            with torch.random.fork_rng(devices=[]):
                self.text_view_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.text_view_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.last_text_omics_weights = None
        if text_fusion in ('scale','film'):
            self.modulators = nn.ModuleDict({c: nn.Linear(hidden_dim,
                hidden_dim * (2 if text_fusion == 'film' else 1)) for c in self.active_codes})
            for layer in self.modulators.values():
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

        if query_mode == 'shared_equal_gate':
            if num_blocks < 3:
                raise ValueError('shared_equal_gate requires at least three text blocks')
            # One shared projection is applied independently to each of the three
            # core text blocks, then valid projected blocks are averaged equally.
            self.equal_text_projection = nn.Sequential(
                nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim))
            if self.node_text_modulation:
                self.equal_text_outputs = nn.ModuleDict({c: nn.Linear(hidden_dim, hidden_dim, bias=False)
                                                         for c in self.active_codes})
                self.equal_text_gates = (nn.ModuleDict({c: nn.Linear(hidden_dim * 2, hidden_dim)
                                                        for c in self.active_codes})
                                         if self.omics_gate else None)

    def forward(self, h_stack, text_blocks, text_mask):
        """Inputs [N,M,H], [N,C,D], [N,C]; True means a valid text block.

        Returns fused [N,H], block attention [N,M,C], view attention [N,M].
        All-missing text gives zero retrieval and exactly preserves each view.
        Attention is within each gene, never across genes in the batch.
        """
        n, m, h = h_stack.shape
        if (m, h) != (len(self.active_codes), self.hidden_dim):
            raise ValueError('h_stack must follow active_codes and hidden_dim')
        if text_blocks.shape[:2] != (n, self.num_blocks):
            raise ValueError('Unexpected text block shape')
        if text_mask.shape != (n, self.num_blocks):
            raise ValueError('Unexpected text mask shape')
        mask = text_mask.bool()
        if self.query_mode == 'shared_equal_gate':
            shared_text, has_text = self.project_equal_text(text_blocks, mask)
            if not self.node_text_modulation:
                enhanced = h_stack
            else:
                enhanced = []
                for i, code in enumerate(self.active_codes):
                    base = h_stack[:, i]
                    residual = self.equal_text_outputs[code](shared_text)
                    if self.equal_text_gates is not None:
                        gate = torch.sigmoid(self.equal_text_gates[code](torch.cat([base, shared_text], -1)))
                        residual = gate * residual
                    if self.text_fusion == 'normalized_additive':
                        value = F.layer_norm(base, (h,)) + F.layer_norm(residual, (h,))
                        enhanced.append(torch.where(has_text, value, base))
                    elif self.text_fusion == 'additive':
                        enhanced.append(torch.where(has_text, base + residual, base))
                    else:
                        raise ValueError('shared_equal_gate supports additive or normalized_additive')
                enhanced = torch.stack(enhanced, dim=1)
            if self.omics_fusion == 'adaptive':
                view_weights = torch.softmax(self.view_score(enhanced).squeeze(-1), dim=1)
            else:
                view_weights = enhanced.new_full((n, m), 1.0 / m)
            fused = (enhanced * view_weights.unsqueeze(-1)).sum(1)
            # Equal aggregation has no per-block attention; return [N,M,C] zeros
            # for a shape-compatible artifact, with the actual shared vector
            # available via the model method for diagnostics if needed.
            return fused, h_stack.new_zeros((n, m, self.num_blocks)), view_weights
        # Mask before projection so invalid payloads (including NaN) cannot leak.
        clean = text_blocks.masked_fill(~mask.unsqueeze(-1), 0)
        tokens = self.text_projection(clean)
        if self.use_block_embedding:
            tokens = tokens + self.block_embedding.unsqueeze(0)
        values = self.value(tokens)
        if self.query_mode in ('uniform', 'residual_text_to_omics'):
            # Keep parameter names/initialization for historical checkpoints,
            # but skip unused Q/K projections in the uniform main model.
            scores = values.new_zeros((n, m, self.num_blocks))
        else:
            keys = self.key(tokens)
            queries = torch.stack([self.queries[self.active_codes[0] if self.query_mode == 'shared' else c](h_stack[:, i])
                                   for i, c in enumerate(self.active_codes)], dim=1)
            scores = torch.einsum('nmh,nch->nmc', queries, keys) / math.sqrt(h)
        valid = mask.unsqueeze(1)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1) * valid.to(scores.dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        context = torch.einsum('nmc,nch->nmh', weights, values)
        enhanced = []
        for i, code in enumerate(self.active_codes):
            base, retrieved = h_stack[:, i], context[:, i]
            if self.text_fusion in ('additive','normalized_additive'):
                gate = torch.sigmoid(self.gates[code](torch.cat([base, retrieved], -1)))
                residual = gate * self.outputs[code](retrieved)
                if self.text_fusion == 'normalized_additive':
                    # No affine parameters: test scale alignment without added capacity.
                    normalized = F.layer_norm(base,(h,)) + F.layer_norm(residual,(h,))
                    enhanced.append(torch.where(mask.any(1,keepdim=True),normalized,base))
                else:
                    enhanced.append(base + residual)
            else:
                parameters = self.modulators[code](retrieved)
                gamma = parameters[:, :h]
                has_text = mask.any(dim=1,keepdim=True).to(base.dtype)
                scale = self.modulation_strength * torch.tanh(gamma) * has_text
                adjusted = base * (1 + scale)
                if self.text_fusion == 'film':
                    beta = parameters[:, h:]
                    adjusted = adjusted + self.modulation_strength * torch.tanh(beta) * has_text
                enhanced.append(adjusted)
        enhanced = torch.stack(enhanced, dim=1)
        if self.omics_fusion == 'adaptive':
            view_weights = torch.softmax(self.view_score(enhanced).squeeze(-1), dim=1)
        else:
            view_weights = enhanced.new_full((n, m), 1.0 / m)
        if self.query_mode == 'residual_text_to_omics':
            # Only replace the final scorer. Values are the unchanged enhanced views.
            logits = torch.einsum('nch,nmh->ncm', self.text_view_query(tokens),
                                  self.text_view_key(enhanced)) / math.sqrt(h)
            text_weights = torch.softmax(logits, dim=-1) * mask.unsqueeze(-1).to(logits.dtype)
            count = mask.sum(1, keepdim=True)
            beta = text_weights.sum(1) / count.clamp_min(1).to(logits.dtype)
            # Preserve the original scorer for genes without any valid core text.
            view_weights = torch.where(count > 0, beta, view_weights)
            self.last_text_omics_weights = text_weights.detach()
        fused = (enhanced * view_weights.unsqueeze(-1)).sum(1)
        return fused, weights, view_weights

    def project_equal_text(self, text_blocks, text_mask):
        """Project core text blocks with the shared map and average valid blocks equally."""
        if self.query_mode != 'shared_equal_gate':
            raise ValueError('Equal text projection is available only for shared_equal_gate')
        core_mask = text_mask[:, :3].bool()
        clean_core = text_blocks[:, :3].masked_fill(~core_mask.unsqueeze(-1), 0)
        projected = self.equal_text_projection(clean_core)
        projected = projected * core_mask.unsqueeze(-1).to(projected.dtype)
        count = core_mask.sum(1, keepdim=True).clamp_min(1).to(projected.dtype)
        shared_text = projected.sum(1) / count
        has_text = core_mask.any(1, keepdim=True)
        return shared_text, has_text



class TextQueriesOmics(nn.Module):
    """Text Q -> normalized omics K/V. No additive text value branch.

    Last weights [N,C,M] are exported separately from legacy [N,M,C].
    """
    def __init__(self, hidden, num_blocks=5):
        super().__init__()
        self.text_projection = nn.Sequential(nn.Linear(768, hidden), nn.LayerNorm(hidden))
        self.block_embedding = nn.Parameter(torch.empty(num_blocks, hidden))
        nn.init.normal_(self.block_embedding, std=0.02)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.hidden = hidden
        self.last_text_omics_weights = None

    def forward(self, h_stack, text_blocks, text_mask):
        mask = text_mask.bool()
        clean = text_blocks.masked_fill(~mask.unsqueeze(-1), 0)
        tokens = self.text_projection(clean) + self.block_embedding.unsqueeze(0)
        values = F.layer_norm(h_stack, (self.hidden,))
        scores = torch.einsum('nch,nmh->ncm', self.query(tokens), self.key(values)) / math.sqrt(self.hidden)
        weights = torch.softmax(scores, dim=-1) * mask.unsqueeze(-1).to(scores.dtype)
        count = mask.sum(1, keepdim=True)
        beta = weights.sum(1) / count.clamp_min(1).to(weights.dtype)
        # Missing text: use an equal mixture of the normalized omics values.
        beta = torch.where(count > 0, beta, torch.full_like(beta, 1.0 / h_stack.shape[1]))
        fused = (values * beta.unsqueeze(-1)).sum(1)
        self.last_text_omics_weights = weights.detach()
        return fused, None, beta


class GCNEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, use_graph=True):
        super().__init__()
        self.conv = GCNConv(in_dim, out_dim, add_self_loops=False) if use_graph else None
        self.residual = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        residual = F.relu(self.residual(x))
        return residual if self.conv is None else residual + self.conv(x, adj)


class EdgeGate(nn.Module):
    """Symmetric residual edge weights; starts at exact identity.

    Uses pooled valid text plus omics. Chunking limits pair-feature temporary size.
    Enabled only explicitly; dense PPI training can still require substantial VRAM.
    """
    def __init__(self, omics_dim, hidden=16, strength=0.5):
        super().__init__()
        self.strength = strength
        self.node = nn.Sequential(nn.Linear(omics_dim+768, hidden), nn.Tanh())
        self.score = nn.Linear(hidden*2, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, x, text, mask, adj):
        text = text.masked_fill(~mask.unsqueeze(-1), 0)
        pooled = text.sum(1) / mask.sum(1,keepdim=True).clamp_min(1).to(text.dtype)
        z = self.node(torch.cat([x, pooled], -1))
        row,col,weights = adj.coo()
        factors = []
        for start in range(0,row.numel(),65536):
            a,b = z[row[start:start+65536]],z[col[start:start+65536]]
            factors.append(1 + self.strength * torch.tanh(
                self.score(torch.cat([a*b, torch.abs(a-b)], -1)).squeeze(-1)))
        factor = torch.cat(factors) if factors else x.new_empty(0)
        return adj.set_value(weights*factor, layout='coo')


class SemanticEdgeReweighting(nn.Module):
    """Reweight PPI edges from endpoint text semantics; starts at exact identity.

    Edges are scored symmetrically from shared semantic embeddings. Edges touching
    a node with no valid core text retain their original weight. Factors are bounded
    in [1-strength, 1+strength], preserving nonnegative GCN edge weights.
    """
    def __init__(self, hidden_dim, edge_hidden=32, strength=0.5):
        super().__init__()
        if not 0 < strength <= 1:
            raise ValueError('semantic edge strength must be in (0,1]')
        self.strength = float(strength)
        self.score = nn.Sequential(nn.Linear(hidden_dim * 2, edge_hidden), nn.Tanh(),
                                   nn.Linear(edge_hidden, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        self.last_factor = None
        self.last_row = None
        self.last_col = None
        self.last_base_weight = None

    def forward(self, semantic, has_text, adj):
        row, col, weights = adj.coo()
        factors = []
        for start in range(0, row.numel(), 65536):
            r = row[start:start + 65536]
            c = col[start:start + 65536]
            # Bind each chunk's indices so backward recomputation uses that chunk.
            def chunk_score(z, r=r, c=c):
                pair = torch.cat([z[r] * z[c], torch.abs(z[r] - z[c])], dim=-1)
                delta = self.strength * torch.tanh(self.score(pair).squeeze(-1))
                valid = (has_text[r].squeeze(-1) & has_text[c].squeeze(-1)).to(delta.dtype)
                return 1.0 + delta * valid
            if getattr(self, 'memory_efficient', False) and self.training and semantic.requires_grad:
                from torch.utils.checkpoint import checkpoint
                factors.append(checkpoint(chunk_score, semantic))
            else:
                factors.append(chunk_score(semantic))
        factor = torch.cat(factors) if factors else weights.new_empty(0)
        self.last_factor = factor.detach()
        self.last_row, self.last_col = row.detach(), col.detach()
        self.last_base_weight = weights.detach()
        return adj.set_value(weights * factor, layout='coo')


class Classifier(nn.Module):
    def __init__(self, hidden, classifier_hidden, dropout, use_graph=True):
        super().__init__()
        self.project = GCNEncoder(hidden, classifier_hidden, use_graph=use_graph)
        self.conv = GCNConv(classifier_hidden,1,add_self_loops=False) if use_graph else None
        self.linear = nn.Linear(classifier_hidden,1)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.dropout(F.relu(self.project(x,adj)), self.dropout, self.training)
        graph_logits = self.conv(x,adj) if self.conv is not None else 0.0
        return (graph_logits + self.linear(x)).squeeze(-1)


class Net(nn.Module):
    def __init__(self, omics_dim=16, active_codes=('mut','meth','exp','cnv'),
                 hidden=48, classifier_hidden=64, dropout=0.3,
                 edge_gate=False, fusion='knowledge', query_mode='specific',
                 use_block_embedding=True, drop_text_blocks=(), text_fusion='additive',
                 modulation_strength=0.5, semantic_edge_gate=False,
                 semantic_edge_strength=0.5, node_text_modulation=True,
                 omics_gate=True, omics_fusion='adaptive',
                 omics_gcn=True, classifier_gcn=True):
        super().__init__()
        self.omics_dim = omics_dim
        self.active_codes = tuple(active_codes)
        self.dropout = dropout
        self.fusion = fusion
        self.semantic_edge_gate_enabled = bool(semantic_edge_gate)
        self.node_text_modulation = bool(node_text_modulation)
        self.omics_gate_enabled = bool(omics_gate)
        self.omics_fusion_mode = omics_fusion
        self.omics_gcn_enabled = bool(omics_gcn)
        self.classifier_gcn_enabled = bool(classifier_gcn)
        self.semantic_edge_gate = None
        self.drop_text_blocks = tuple(drop_text_blocks)
        if any(i not in range(5) for i in self.drop_text_blocks):
            raise ValueError('Invalid knowledge block index')
        if fusion == 'text_only':
            if edge_gate:
                raise ValueError('text_only requires edge_gate=False (gate uses omics)')
            self.text_encoder = nn.Sequential(nn.Linear(768,hidden),nn.LayerNorm(hidden),nn.ReLU())
            self.classifier = Classifier(hidden,classifier_hidden,dropout,
                                         use_graph=self.classifier_gcn_enabled)
            self.edge_gate = None
            return
        self.encoders = nn.ModuleDict({c: GCNEncoder(omics_dim,hidden,use_graph=self.omics_gcn_enabled)
                                       for c in active_codes})
        if query_mode == 'text_to_omics':
            if edge_gate or fusion != 'knowledge' or not use_block_embedding or text_fusion != 'normalized_additive':
                raise ValueError('text_to_omics requires knowledge, category embeddings, normalized_additive configuration and no edge gate')
            self.attention = TextQueriesOmics(hidden)
        else:
            self.attention = OmicsKnowledgeAttention(hidden, active_codes=active_codes,
                query_mode=query_mode,use_block_embedding=use_block_embedding,
                text_fusion=text_fusion,modulation_strength=modulation_strength,
                node_text_modulation=self.node_text_modulation,
                omics_gate=self.omics_gate_enabled,omics_fusion=self.omics_fusion_mode)
        self.classifier = Classifier(hidden,classifier_hidden,dropout,
                                     use_graph=self.classifier_gcn_enabled)
        self.edge_gate = EdgeGate(omics_dim*len(active_codes)) if edge_gate else None
        if semantic_edge_gate:
            if query_mode != 'shared_equal_gate' or fusion != 'knowledge':
                raise ValueError('semantic_edge_gate requires knowledge fusion and shared_equal_gate query mode')
            self.semantic_edge_gate = SemanticEdgeReweighting(hidden, strength=semantic_edge_strength)
        else:
            self.semantic_edge_gate = None

    def knowledge_mask(self, data):
        mask = data.text_mask.clone()
        if self.drop_text_blocks:
            mask[:,list(self.drop_text_blocks)] = False
        if self.fusion == 'no_text':
            mask[:] = False
        return mask

    def forward(self, data):
        adj = data.adj
        mask = self.knowledge_mask(data)
        if self.fusion == 'text_only':
            clean = data.text.masked_fill(~mask.unsqueeze(-1),0)
            pooled = clean.sum(1)/mask.sum(1,keepdim=True).clamp_min(1).to(clean.dtype)
            features = self.text_encoder(pooled)
            features = features * mask.any(1,keepdim=True).to(features.dtype)
            features = F.dropout(features,self.dropout,self.training)
            return self.classifier(features,adj), None, None
        if self.edge_gate is not None:
            adj = self.edge_gate(data.x,data.text,mask,adj)
        if self.semantic_edge_gate is not None:
            semantic, has_text = self.attention.project_equal_text(data.text, mask)
            adj = self.semantic_edge_gate(semantic, has_text, adj)
        views = torch.stack([self.encoders[c](
            data.x[:,i*self.omics_dim:(i+1)*self.omics_dim],adj)
            for i,c in enumerate(self.active_codes)],dim=1)
        views = F.dropout(views,self.dropout,self.training)
        fused, knowledge, omics = self.attention(views,data.text,mask)
        return self.classifier(fused,adj), knowledge, omics

