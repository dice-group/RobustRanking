import torch.nn.functional as F
import torch
from torch import Tensor
from transformers import AutoTokenizer, AutoModel
from torch import nn
#from transformers.models.bert.modeling_bert import BertAttention
from transformers.models.bert.modeling_bert import (BertSelfOutput,BertIntermediate,BertOutput,BertAttention,
                                                    PreTrainedModel,BertPooler)
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_attention_mask_for_sdpa,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions
from indexing import device
from transformers.pytorch_utils import apply_chunking_to_forward, find_pruneable_heads_and_indices, prune_linear_layer

class GraphCrossAttention(nn.Module):
    def __init__(self, config):
        super(GraphCrossAttention, self).__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (config.hidden_size, config.num_attention_heads))
        self.output_attentions = config.output_attentions

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask, head_mask=None):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
        attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        attention_probs = self.dropout(attention_probs)

        # Mask heads if we want to
        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = torch.matmul(attention_probs, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        outputs = (context_layer, attention_probs) if self.output_attentions else (context_layer,)
        return outputs
class GraphAttention(nn.Module):
    def __init__(self, config):
        super(GraphAttention, self).__init__()
        self.self = GraphCrossAttention(config)
        self.output = BertSelfOutput(config)
        self.pruned_heads = set()

    def prune_heads(self, heads):
        if len(heads) == 0:
            return
        mask = torch.ones(self.self.num_attention_heads, self.self.attention_head_size)
        heads = set(heads) - self.pruned_heads  # Convert to set and emove already pruned heads
        for head in heads:
            # Compute how many pruned heads are before the head and move the index accordingly
            head = head - sum(1 if h < head else 0 for h in self.pruned_heads)
            mask[head] = 0
        mask = mask.view(-1).contiguous().eq(1)
        index = torch.arange(len(mask))[mask].long()

        # Prune linear layers
        self.self.query = prune_linear_layer(self.self.query, index)
        self.self.key = prune_linear_layer(self.self.key, index)
        self.self.value = prune_linear_layer(self.self.value, index)
        self.output.dense = prune_linear_layer(self.output.dense, index, dim=1)

        # Update hyper params and store pruned heads
        self.self.num_attention_heads = self.self.num_attention_heads - len(heads)
        self.self.all_head_size = self.self.attention_head_size * self.self.num_attention_heads
        self.pruned_heads = self.pruned_heads.union(heads)

    def forward(self, input_tensor, attention_mask, head_mask=None):
        self_outputs = self.self(input_tensor, attention_mask, head_mask)
        attention_output = self.output(self_outputs[0], input_tensor)
        outputs = (attention_output,) + self_outputs[1:]  # add attentions if we output them
        return outputs

class GraphLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.chunk_size_feed_forward = config.chunk_size_feed_forward
        self.seq_len_dim = 1
        self.attention = BertAttention(config)
        #self.is_decoder = config.is_decoder
        self.crossattention = BertAttention(config, position_embedding_type="absolute")
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask = None,
        head_mask = None,
        context_hidden_states= None,
        context_attention_mask = None,
        past_key_value = None,
        output_attentions = False,
    ) :
        '''
        # decoder uni-directional self-attention cached key/values tuple is at positions 1,2
        self_attn_past_key_value = past_key_value[:2] if past_key_value is not None else None
        self_attention_outputs = self.attention(
            hidden_states,
            attention_mask,
            head_mask,
            output_attentions=output_attentions,
            past_key_value=self_attn_past_key_value,
        )
        attention_output = self_attention_outputs[0]
        '''
        # if decoder, the last output is tuple of self-attn cache
        '''
        if self.is_decoder:
            outputs = self_attention_outputs[1:-1]
            present_key_value = self_attention_outputs[-1]
        else:
            outputs = self_attention_outputs[1:]  # add self attentions if we output attention weights
        '''
        cross_attn_present_key_value = None
        '''
        if self.is_decoder and encoder_hidden_states is not None:
            if not hasattr(self, "crossattention"):
                raise ValueError(
                    f"If `encoder_hidden_states` are passed, {self} has to be instantiated with cross-attention layers"
                    " by setting `config.add_cross_attention=True`"
                )
            '''
        # cross_attn cached key/values tuple is at positions 3,4 of past_key_value tuple
        cross_attn_past_key_value = past_key_value[-2:] if past_key_value is not None else None
        cross_attention_outputs = self.crossattention(
                hidden_states,
                attention_mask,
                head_mask,
                context_hidden_states,
                context_attention_mask,
                cross_attn_past_key_value,
                output_attentions,
        )
        attention_output = cross_attention_outputs[0]
        outputs = cross_attention_outputs[1:]  # add cross attentions if we output attention weights

        # add cross-attn cache to positions 3,4 of present_key_value tuple
        #cross_attn_present_key_value = cross_attention_outputs[-1]
        #present_key_value = present_key_value + cross_attn_present_key_value

        layer_output = apply_chunking_to_forward(
            self.feed_forward_chunk, self.chunk_size_feed_forward, self.seq_len_dim, attention_output
        )
        outputs = (layer_output,) + outputs

        # if decoder, return the attn key/values as the last output
        '''
        if self.is_decoder:
            outputs = outputs + (present_key_value,)
        '''
        return outputs
    def feed_forward_chunk(self, attention_output):
        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)
        return layer_output

class GraphEncoder(nn.Module):
    def __init__(self, config):
        super(GraphEncoder, self).__init__()
        self.output_attentions = config.output_attentions
        self.output_hidden_states = config.output_hidden_states
        self.attn_implementation = "sdpa"
        self.position_embedding_type="absolute"
        self.layer = nn.ModuleList([GraphLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = False
        self.pooler = BertPooler(config)
        #self.post_init()

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, hidden_states,adj
                ,attention_mask=None,
                head_mask=None,
                use_cache=None,
                output_hidden_states=None,
                past_key_values=None,
                output_attentions=False):

        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length + past_key_values_length), device=device)

        use_sdpa_attention_masks=True
        '''
        use_sdpa_attention_masks = (
            self.attn_implementation == "sdpa"
            and self.position_embedding_type == "absolute"
            and head_mask is None
            and not output_attentions
        )
        '''
        hidden_states = hidden_states.last_hidden_state

        empty_seq=torch.zeros(1,hidden_states.size(1),hidden_states.size(2),device=device,dtype=hidden_states.dtype)
        add_attention_mask=torch.zeros(1,hidden_states.size(1),device=device,dtype=attention_mask.dtype)
        hidden_states=torch.cat((hidden_states,empty_seq),0)
        attention_mask=torch.cat((attention_mask,add_attention_mask),0)
        adj.append([])
        update_factors_graph = torch.tensor([[[1 for i in range(hidden_states.size(2))]] if len(al) > 0
                                       else [[0 for i in range(hidden_states.size(2))]]
                                       for al in adj],
                                      dtype=torch.float, device=device)
        update_factors_prev = torch.tensor([[[0 for i in range(hidden_states.size(2))]] if len(al) > 0
                                             else [[1 for i in range(hidden_states.size(2))]]
                                             for al in adj],
                                            dtype=torch.float, device=device)
        '''    
        update_from_graph=[1 if len(al)>0 else 0 for al in adj]
        update_from_graph = [0 if len(al )> 0 else 1 for al in adj]
        '''


        adj_maxlen = len(max(adj, key=len))
        adj = [ad + ([len(adj)-1 for k in range(0, adj_maxlen - len(ad))]) if adj_maxlen > len(ad) else ad for ad in adj]


        sl = torch.tensor(adj,device=attention_mask.device)

        attention_mask_context = torch.stack([attention_mask[sl[i]] for i in range(len(sl))], dim=0)
        attention_mask_context=attention_mask_context.view(attention_mask.size(0), -1)
        attention_mask_extend=torch.zeros((attention_mask.size(0),attention_mask.size(1)*(adj_maxlen-1)), device=attention_mask.device)
        attention_mask=torch.cat([attention_mask,attention_mask_extend],dim=1)
        # Expand the attention mask
        if use_sdpa_attention_masks:
            # Expand the attention mask for SDPA.
            # [bsz, seq_len] -> [bsz, 1, seq_len, seq_len]

            attention_mask_context = _prepare_4d_attention_mask_for_sdpa(
                    attention_mask_context, hidden_states.dtype, tgt_len=attention_mask_context.size(1)
            )
            attention_mask=_prepare_4d_attention_mask_for_sdpa(
                    attention_mask, hidden_states.dtype, tgt_len=attention_mask.size(1)
            )
        else:
            # We can provide a self-attention mask of dimensions [batch_size, from_seq_length, to_seq_length]
            # ourselves in which case we just need to make it broadcastable to all heads.
            extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape)

        all_hidden_states = ()
        all_attentions = ()

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        next_decoder_cache = () if use_cache else None

        for i, layer_module in enumerate(self.layer):
            hidden_states_context = torch.stack([hidden_states[sl[i]] for i in range(len(sl))], dim=0)
            hidden_states_context = hidden_states_context.view(hidden_states.size(0),-1,hidden_states.size(2))
            blank_seq_embed=hidden_states[-1]
            blank_seq_embed=blank_seq_embed.repeat(hidden_states.size(0),adj_maxlen-1,1)
            hidden_states_exp=torch.cat([hidden_states, blank_seq_embed], dim=1)

            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_head_mask = head_mask[i] if head_mask is not None else None
            past_key_value = past_key_values[i] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    layer_module.__call__,
                    hidden_states_exp,
                    attention_mask,
                    layer_head_mask,
                    hidden_states_context,
                    attention_mask_context,
                    past_key_value,
                    output_attentions,
                )
            else:
                layer_outputs = layer_module(
                    hidden_states_exp,
                    attention_mask,
                    layer_head_mask,
                    hidden_states_context,
                    attention_mask_context,
                    past_key_value,
                    output_attentions,
                )
            print(hidden_states)
            hidden_states_exp = layer_outputs[0]
            print(hidden_states_exp)
            hidden_states_exp=hidden_states_exp[:, :hidden_states.size(1), :]
            hidden_states_exp=torch.nan_to_num(hidden_states_exp)
            print(hidden_states_exp)



            hidden_states_exp=torch.mul(hidden_states_exp,update_factors_graph)
            print(hidden_states_exp)
            print(hidden_states)
            hidden_states = torch.mul(hidden_states,update_factors_prev)
            print(hidden_states)
            hidden_states=torch.add(hidden_states,hidden_states_exp)
            print(hidden_states)
            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)
            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)
                if self.config.add_cross_attention:
                    all_cross_attentions = all_cross_attentions + (layer_outputs[2],)
        outputs=hidden_states
        pooled_output = self.pooler(outputs)


        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        '''
        for i, layer_module in enumerate(self.layer):
            if self.output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_outputs = layer_module(hidden_states, attention_mask, head_mask[i])
            hidden_states = layer_outputs[0]

            if self.output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        # Add last layer
        if self.output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        outputs = (hidden_states,)
        if self.output_hidden_states:
            outputs = outputs + (all_hidden_states,)
        if self.output_attentions:
            outputs = outputs + (all_attentions,)
    '''
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=outputs,
            pooler_output=pooled_output)
#        return outputs # last-layer hidden state, (all hidden states), (all attentions)



class E5Ranker(torch.nn.Module):
    def __init__(self,device=None):
        super(E5Ranker, self).__init__()
        self.model = AutoModel.from_pretrained('intfloat/e5-base-v2')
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
        loss = F.cross_entropy(scores, target, reduction="mean")
        return loss, scores


# Each input text should start with "query: " or "passage: ".
# For tasks other than retrieval, you can simply use the "query: " prefix.
'''
context_texts = ['query: how much protein should a female eat',
               'query: summit define',
               ]

document_texts = [
                "passage: Definition of summit for English Language Learners. : 1  the highest point of a mountain : the top of a mountain. : 2  the highest level. : 3  a meeting or series of meetings between the leaders of two or more governments.",
               "passage: As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day. But, as you can see from this chart, you'll need to increase that if you're expecting or training for a marathon. Check out the chart below to see how much protein you should be eating each day."
               ]
tokenizer = AutoTokenizer.from_pretrained('intfloat/e5-base-v2')
model = E5Ranker()

context_texts.extend(document_texts)
# Tokenize the input texts

documents = tokenizer(context_texts, max_length=512, padding=True, truncation=True, return_tensors='pt')

outputs = model(documents)
'''

# normalize embeddings
#embeddings = F.normalize(embeddings, p=2, dim=1)
#r=embeddings[:2] @ embeddings[2:].T
#scores = (embeddings[:2] @ embeddings[2:].T) * 100
#print(scores.tolist())