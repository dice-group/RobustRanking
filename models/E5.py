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



        if self.params['listwise_loss'] == 'yes':
            return self.forward_pairwise(scores, target)
        if self.params['pairwise_loss'] == 'yes':
            return self.forward_pairwise(context_embeddings, candidate_embeddings, target)
        loss = F.cross_entropy(scores, target, reduction="mean")
        return loss, scores

        # --- Pairwise Ranking Loss ---
    def forward_pairwise(self, inputs, target, margin=1.0):
        # Get the max values and where they occur (used to find positive predictions)
        max_values, _ = inputs.max(dim=1)  # [B]
        max_values = max_values.unsqueeze(1).repeat(1, inputs.shape[1])  # [B, N]

        # Indicator: 1 where input == max (positive), 0 elsewhere
        indicator = (inputs == max_values).float().detach()

        # Distance between max score and each score
        neg_dist = max_values.detach() - inputs  # [B, N]

        # Margins
        pos_dist_margin = F.relu(max_values - margin)
        neg_dist_margin = F.relu(neg_dist - margin)

        # Positive and negative contributions
        pos = indicator * (pos_dist_margin ** 2)
        neg = (1.0 - indicator) * (neg_dist_margin ** 2)

        # Normalize
        batch_size, num_classes = inputs.size()
        num_pos = batch_size * 1.0
        num_neg = batch_size * (num_classes - 1.0)

        reg = (pos.sum() / num_pos) + (neg.sum() / num_neg)

        # Optional: Logging
        print(f"Reg Pos Part: {(pos.sum() / num_pos).item():.4f}")
        print(f"Reg Neg Part: {(neg.sum() / num_neg).item():.4f}")

        return reg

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

