import pickle
import data_processing
import gzip
import pickle
from indexing import index_data
import torch
from tqdm import tqdm
import random
import faiss
from indexing import DenseFlatIndexer
import numpy
from pytorch_transformers.tokenization_bert import BertTokenizer
from data_processing import Aida_joint_el
from indexing import generateVectors
from parameters import RankingParser
from models.BiEncoderHuggingface import BiEncoderRanker
from models.E5 import E5Ranker
import pickle
from transformers import AutoTokenizer
device="cuda:1"
model=E5Ranker(device=device)
#model = BiEncoderRanker(params,device=device)
#tokenizer=model.tokenizer
tokenizer=AutoTokenizer.from_pretrained('intfloat/e5-base-v2')
model.load_state_dict(torch.load("../data/Models/e5_mintaka/pytorch_model.bin", weights_only=True))
model.to(device)

data=pickle.load(open("../data/entity_descriptions.pkl","rb"))
#dp=Aida_joint_el()
#tk = BertTokenizer.from_pretrained("bert-base-uncased", do_lower_case=True)
#entities, documents, doc_to_ent=dp.read_ds_to_list("../data/aida/wikidata/aida_testa",tk)

entities,documents,doc_to_ent=data_processing.process_minitaka_file("../data/mintaka/mintaka_test.json")
documents=list(documents)
queries = ["query: " + text for text in documents]
doc_to_id={}
entity_ids=list(data.keys())
for i in range(0,len(entity_ids)):
    doc_to_id[i] = entity_ids[i]
documents_ent =["passage: "+ data[ent] for ent in entity_ids]

print(len(data))
batch_size=50
query_encodings=[]
for batch in range(0, len(queries), batch_size):
    curr_batch = tokenizer(queries[batch:batch+batch_size], max_length=512, padding=True, truncation=True, return_tensors='pt')
    curr_batch.to(device)
    encs = model.encode_context(curr_batch).tolist()
    query_encodings.extend(encs)
print(len(query_encodings))

document_encodings=[]
for batch in range(0, len(documents_ent), batch_size):
    curr_batch = tokenizer(documents_ent[batch:batch+batch_size], max_length=512, padding=True, truncation=True, return_tensors='pt')
    curr_batch.to(device)
    encs = model.encode_context(curr_batch).tolist()
    document_encodings.extend(encs)
print(len(document_encodings))

x_dim = len(document_encodings)
y_dim = len(document_encodings[0])
vectors = numpy.zeros((x_dim, y_dim), dtype=numpy.float32)
for i in range(0, len(document_encodings)):
    vectors[i] = numpy.asarray(document_encodings[i])
print("start indexing")
index = DenseFlatIndexer(vector_sz=y_dim)
# index=DenseHNSWFlatIndexer(vector_sz=y_dim)
index.index_data(vectors)
index.index_id_to_db_id = doc_to_id
print(index.index.ntotal)
#faiss.write_index(index.index,"faiss-index-ms_marco")
found=index.search(query_encodings,100)
cross_encoder_data=[]
for i in range(len(documents)):
    doc=documents[i]
    candidates=found[i]
    correct=doc_to_ent[doc]
    correct_repr=[data[corr] if corr in data else corr for corr in correct]
    for corr in correct:
        if corr in candidates:
            candidates.remove(corr)
    candidates_repr=[data[el]for el in candidates]
    cross_encoder_data.append({"query":doc,"correct":correct,"correct_repr":correct_repr,
                               "candidates":candidates,"candidate_repr":candidates_repr})
print(len(cross_encoder_data))
pickle.dump(cross_encoder_data, open("../data/cross_encoder_data/mintaka/test_cross_encoder_data.pkl", "wb"))
