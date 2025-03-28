import torch.nn.functional as F
import torch
from torch import Tensor
from transformers import AutoTokenizer, AutoModel

class E5Ranker(torch.nn.Module):
    def __init__(self,device=None, params=None):
        super(E5Ranker, self).__init__()
        self.model = AutoModel.from_pretrained('intfloat/e5-base-v2')
        self.params = params
        #self.loss_fn = InfoNCE()
        if device==None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device=device
    def average_pool(self,last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
        last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    def encode(self,batch):
        return self.model(**batch)

    def encode_context(self,batch):
        return self.encode_candidate(batch)
    def encode_candidate(self,batch):
        outputs = self.encode(batch)
        embeddings = self.average_pool(outputs.last_hidden_state, batch['attention_mask'])
        return embeddings.cpu().detach()

    def forward_diag(self,input):
        #model_input=torch.cat((context_input,document_input),0)
        outputs = self.encode(input)
        embeddings = self.average_pool(outputs.last_hidden_state, input['attention_mask'])
        context_embed,document_embed=torch.split(embeddings,int(embeddings.size(0)/2))
        scores = (context_embed @ document_embed.T)
        bs = scores.size(0)
        target = torch.LongTensor(torch.arange(bs))
        target = target.to(self.device)
        loss = F.cross_entropy(scores, target, reduction="mean")
        return loss,scores

    def forward(self,doc_input,context_len=None,target=None):

        if context_len is None:
            return self.forward_diag(doc_input)
        output = self.encode(doc_input)
        embeddings = self.average_pool(output.last_hidden_state, doc_input['attention_mask'])
        context_embeddings, candidate_embeddings = torch.split(embeddings, [context_len,embeddings.size(0)-context_len])
        scores = (context_embeddings @ candidate_embeddings.T)
        if target is None:
            bs = scores.size(0)
            target = torch.LongTensor(torch.arange(bs))
            target = target.to(self.device)



        #if self.params['listwise_loss'] == 'yes':
        #    return self.forward_pairwise(scores, target)
        #if self.params['pairwise_loss'] == 'yes':
        #    return self.forward_pairwise(context_embeddings, candidate_embeddings, target)
        print(f"scores.shape: {scores.shape}")  # should be [B, N]
        print(f"targets.shape: {targets.shape}")  # should be [B] before unsqueeze
        loss = F.cross_entropy(scores, target, reduction="mean")
        return loss, scores

        # --- Pairwise Ranking Loss ---

    def forward_pairwise(self, scores, targets, margin=1.0):
        """
        scores: [B, N] - similarity scores between contexts and all candidates
        targets: [B] - index of the correct document per context
        """
        B, N = scores.shape

        print(f"scores.shape: {scores.shape}")  # should be [B, N]
        print(f"targets.shape: {targets.shape}")  # should be [B] before unsqueeze
        if targets.dim() != 1:
            targets = targets.squeeze()  # flatten if needed

        targets = targets.long().squeeze()  # cast to int64


        print(f"scores.shape: {scores.shape}")  # should be [B, N]
        print(f"targets.shape: {targets.shape}")  # should be [B] before unsqueeze

        # Get positive scores: [B, 1]
        pos_scores = scores.gather(1, targets.unsqueeze(1))  # [B, 1]
        pos_scores_exp = pos_scores.expand(-1, N)  # [B, N]

        # Create mask to ignore the positive candidate
        neg_mask = torch.ones_like(scores, dtype=torch.bool)
        neg_mask.scatter_(1, targets.unsqueeze(1), False)  # [B, N], False at positive positions

        # Flatten scores for margin ranking loss
        pos_scores_flat = pos_scores_exp[neg_mask]  # [B * (N - 1)]
        neg_scores_flat = scores[neg_mask]  # same shape

        # Targets: 1 → pos should be ranked higher than neg
        ranking_targets = torch.ones_like(pos_scores_flat)

        # Compute margin ranking loss
        loss = F.margin_ranking_loss(pos_scores_flat, neg_scores_flat, ranking_targets, margin=margin)

        return loss, scores

    # --- Listwise Ranking Loss ---
    def forward_listwise(self, context_embeds, candidate_embeds, labels=None):
        # context_embeds: [B, D]
        # candidate_embeds: [B, N, D]
        # labels: [B] (index of correct document)
        B = context_embeds.size(0)
        context_expanded = context_embeds.unsqueeze(1)  # [B, 1, D]
        scores = torch.bmm(context_expanded, candidate_embeds.transpose(1, 2)).squeeze(1)  # [B, N]
        if labels is None:
            # default: assume label 0 is positive (can be customized)
            labels = torch.zeros(B, dtype=torch.long, device=self.device)
        loss = F.cross_entropy(scores, labels)
        return loss, scores

