import sys
sys.path.append("..")

import gzip
import pickle
from indexing import index_data
import torch
from tqdm import tqdm
import random
import faiss
from indexing import DenseFlatIndexer
import numpy
from indexing import generateVectors
from parameters import RankingParser
from models.BiEncoderHuggingface import BiEncoderRanker
from models.E5 import E5Ranker
import pickle
from transformers import AutoTokenizer

print(sys.path)
parser = RankingParser(add_model_args=True)
parser.add_training_args()
parser.add_eval_args()

# args = argparse.Namespace(**params)
args = parser.parse_args()
print(args)
params = args.__dict__


def load_queries(filename_queries,filename_relevant):
    queries={}
    with gzip.open(filename_queries, 'rt', encoding='utf8') as f:
        for line in f:
            l = line.split("\t")
            queries[l[0]]={"text":l[1]}
            if len(queries.keys())>50000:
                break
    qr=set()
    with gzip.open(filename_relevant, 'rt', encoding='utf8') as f:
        for line in f:
            l = line.split(" ")
            if l[0] in queries:
                if not "relevant" in queries[l[0]]:
                    queries[l[0]]["relevant"]=[l[2]]
                else:
                    queries[l[0]]["relevant"].append(l[2])
    return queries

train_queries = load_queries("../data/msmarco/msmarco-doctrain-queries.tsv.gz","../data/msmarco/msmarco-doctrain-qrels.tsv.gz")
gold_documents=pickle.load(open("../data/msmarco/gold_documents","rb"))
documents=pickle.load(open("../data/msmarco/eval_documents_100000", "rb"))
current_documents=[]
documents.update(gold_documents)

batch_size=40
device="cuda:0"
encodings=[]
doc_indices={}
model=E5Ranker(device=device)
#model = BiEncoderRanker(params,device=device)
#tokenizer=model.tokenizer
tokenizer=AutoTokenizer.from_pretrained('intfloat/e5-base-v2')
model.load_state_dict(torch.load("../ms_marco_models/e5/no_noise/pytorch_model.bin", weights_only=True))
model.to(device)
#model.load_state_dict(torch.load("ms_marco_models/biencoder/no_noise/pytorch_model.bin", weights_only=True))
index=0

docs=tqdm(list(documents.keys()))
eval_queries=pickle.load(open("../data/msmarco/eval_queries", "rb"))
#with gzip.open("data/msmarco/msmarco-docs.tsv.gz", 'rt', encoding='utf8') as f:
query_encodings=[]
#train
#questions=["query: "+train_queries[question]["text"] for question in train_queries.keys()]
#relevants=[train_queries[question]["relevant"][0] for question in train_queries.keys()]
#eval
questions=["query: "+eval_queries[question]["text"] for question in eval_queries.keys()]
relevants=[eval_queries[question]["relevant"][0] for question in eval_queries.keys()]
#for batch in range(0, len(train_queries), batch_size):
for batch in range(0, len(eval_queries), batch_size):
    curr_batch = tokenizer(questions[batch:batch+batch_size], max_length=512, padding=True, truncation=True, return_tensors='pt')
    curr_batch.to(device)
    encs = model.encode_context(curr_batch).tolist()
    query_encodings.extend(encs)
    print(len(query_encodings))

for key in docs:
        #l=line.split("\t")
        current_documents.append((documents[key][1],documents[key][2]))
        doc_indices[index]=key
        index=index+1
        if len(current_documents)==batch_size:

            #candidates = ["title: " + cand[0] + "[SEP] context: " + cand[1] for
            #              cand in current_documents]
            candidates = ["passage: title: " + cand[0] + "[SEP] context: " + cand[1] for
                          cand in current_documents]
            batch = tokenizer(candidates, max_length=512, padding=True, truncation=True, return_tensors='pt')
            batch.to(device)
            current_documents=[]
            encs = model.encode_candidate(batch).tolist()
            encodings.extend(encs)
#candidates = ["title: " + cand[0] + "[SEP] context: " + cand[1] for
            #              cand in current_documents]
if len(current_documents)>0:
    candidates = ["passage: title: " + cand[0] + "[SEP] context: " + cand[1] for
                              cand in current_documents]
    batch = tokenizer(candidates, max_length=512, padding=True, truncation=True, return_tensors='pt')
    batch.to(device)
    encs = model.encode_candidate(batch).tolist()
    encodings.extend(encs)

print("start geneationg vectors")
x_dim = len(encodings)
y_dim = len(encodings[0])
vectors = numpy.zeros((x_dim, y_dim), dtype=numpy.float32)
for i in range(0, len(encodings)):
    vectors[i] = numpy.asarray(encodings[i])
print("start indexing")
index = DenseFlatIndexer(vector_sz=y_dim)
# index=DenseHNSWFlatIndexer(vector_sz=y_dim)
index.index_data(vectors)
index.index_id_to_db_id = doc_indices
print(index.index.ntotal)
#faiss.write_index(index.index,"faiss-index-ms_marco")
found=[]
for batch in range(0, len(query_encodings), 5000):
    found.extend(index.search(query_encodings[batch:batch+5000],100))
del(index)
del(encodings)
del(query_encodings)

cross_encoder_data=[]
query_keys=list(eval_queries.keys())
#for i in range(len(train_queries)):

for i in range(len(query_keys)):
    #doc=train_queries[i]
    doc = eval_queries[query_keys[i]]
    candidates=found[i]
    candidate_dt=[documents[el] for el in found[i]]
    correct=[documents[rel] for rel in doc["relevant"]]
    #correct_repr=[ "passage: title: " + cand[1] + "[SEP] context: " + cand[2] for
    #                      cand in correct]
    for corr in correct:
        if corr in candidates:
            candidates.remove(corr)
    #candidates_repr=["passage: title: " + cand[1] + "[SEP] context: " + cand[2] for
    #                      cand in candidate_dt]
    cross_encoder_data.append({"query":doc["text"],"correct":doc["relevant"],
                               "candidates":candidates})
print(len(cross_encoder_data))
pickle.dump(cross_encoder_data, open("../data/cross_encoder_data/msmarco/eval_cross_encoder_data.pkl", "wb"))
print("finished")
