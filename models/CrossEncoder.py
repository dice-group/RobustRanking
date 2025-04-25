import torch
from torch import Tensor,nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
class CrossEncoder(torch.nn.Module):
    def __init__(self,params,device=None):
        super(CrossEncoder, self).__init__()
        self.model = AutoModel.from_pretrained(params["base_model"])
        #self.loss_fn = InfoNCE()
        embedding_dim = self.model.embeddings.word_embeddings.weight.size(1)
        self.dropout = nn.Dropout(0.1)
        self.additional_linear = nn.Linear(embedding_dim, params["out_dim"])

    def average_pool(self,last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
        last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    def encode(self,batch):
        return self.model(**batch)


    def forward(self,doc_input,cand_size=None,target=None):
        output = self.encode(doc_input)
        embeddings = self.average_pool(output.last_hidden_state, doc_input['attention_mask'])

        scores = self.additional_linear(self.dropout(embeddings))
        scores=torch.squeeze(scores, dim=1)
        if cand_size is not None:
            scores=scores.view(target.size(0),cand_size)
        if target is not None:
            loss = F.cross_entropy(scores, target, reduction="mean")
        else:
            loss = None
        return loss, scores
