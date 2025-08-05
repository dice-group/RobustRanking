
import torch

#from cross_encoder_data.ms_marco import correct
from optimizers import standard_optimizer
from tqdm import tqdm, trange
from parameters import RankingParser
from models.E5 import E5Ranker
import random
import os
import pickle
from optimizers import noise
import logging
import json
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import re
from indexing import DenseFlatIndexer

import numpy
logging.disable(logging.WARNING)
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu")

max_candsize = 5
add_gold_mention = True


class Trainer:
    def __init__(self, params,  device):
        self.grad_acc_steps = params["gradient_accumulation_steps"]
        self.params = params
        self.evaluate_after = params["eval_interval"]
        #self.candidate_size = candidate_size
        self.device = "cuda:"+str(params["gpu_id"])
        self.model = E5Ranker(device,params)
        #self.tokenizer = AutoTokenizer.from_pretrained('intfloat/e5-base-v2')
        self.tokenizer = AutoTokenizer.from_pretrained(params["base_model"])
        #self.collator = E5collator(tokenizer=self.tokenizer,queries=handler.queries,device=self.device)
        self.model.to(device)
        self.ms_marco_documents=None
        self.entities=None
        self.index=None

        if self.params["dataset"]=="msmarco":
            gold_documents = pickle.load(open("data/msmarco/gold_documents", "rb"))
            self.ms_marco_documents = pickle.load(open("data/msmarco/eval_documents_100000", "rb"))
            self.ms_marco_documents.update(gold_documents)
        # self.optimizer,self.scheduler=self.getOptimizerAndSheduler()

    '''
    def get_train_test_split(self, test_split, samples):
        split = len(samples) * test_split
        train = samples[0:len(samples) - int(split)]
        test = samples[len(samples) - int(split):-1]
        return train, test

    '''
    '''
    def getDataLoaders(self, data):
        random.shuffle(data)
        train, test = self.get_train_test_split(0.05, data)
        test_dataloader = DataLoader(test, shuffle=True, batch_size=self.params["eval_batch_size"],
                                        collate_fn=self.collator.collate)
        train_dataloader = DataLoader(train, shuffle=True, batch_size=self.params["train_batch_size"],
                                        collate_fn=self.collator.collate)
        return train_dataloader, test_dataloader
    '''
    def getOptimizerAndSheduler(self, len_train_Data):
        optimizer = standard_optimizer.get_bert_optimizer([self.model], self.params["type_optimization"],
            self.params["learning_rate"],
                fp16=self.params.get("fp16"))
        scheduler = standard_optimizer.get_scheduler(self.params, optimizer, len_train_Data)
        return optimizer, scheduler

    def regenerate_train_data(self,train_data,epoch,start_ind=None,end_ind=None):
        if epoch>=8:
            sample=list(self.entities.keys())
        else:
            sample=random.sample(list(self.entities.keys()), (epoch+1)*200000)
        if start_ind==None:
            start_ind=0
        if end_ind==None:
            end_ind=len(sample)
        doc_indices = {}
        index = DenseFlatIndexer(vector_sz=768)
        # index=DenseHNSWFlatIndexer(vector_sz=y_dim)
        for i in tqdm(range(0, len(sample), 1000)):
            for el in range(i, min(i + 1000, len(sample))):
                doc_indices[el] = sample[el]
            sample_repr = ["passage: " + self.entities[sample[el]] if sample[el] in self.entities
                           else sample[el] for el in range(i, min(i + 1000, len(sample)))]
            # print(sample_repr)
            batch = self.tokenizer(sample_repr, max_length=512, padding=True, truncation=True, return_tensors='pt')
            batch.to(device)

            encs = self.model.encode_candidate(batch).tolist()
            x_dim = len(encs)
            y_dim = len(encs[0])
            vectors = numpy.zeros((x_dim, y_dim), dtype=numpy.float32)
            for i in range(0, len(encs)):
                vectors[i] = numpy.asarray(encs[i])

            index.index_data(vectors)
        index.index_id_to_db_id = doc_indices
        for i in tqdm(range(start_ind, end_ind, 100)):
            sample_repr = ["query: " + train_data[el]["augmented_seq"] if "augmented_seq" in train_data[el]
                           else train_data[el]["NNQT_question"]
            for el in range(i, min(i + 100,len(train_data)))]

            batch = self.tokenizer(sample_repr, max_length=512, padding=True, truncation=True, return_tensors='pt')

            batch.to(device)
            current_documents = []
            encs = self.model.encode_context(batch).tolist()
            cands_per_doc = index.search(encs,20)
            for q_ind in range(len(cands_per_doc)):
                negatives=[]
                for ent in cands_per_doc[q_ind]:
                    if not ent in train_data[q_ind+i]["gold_ent"]:
                        negatives.append(ent)
                train_data[q_ind+i]["negatives"]=negatives
        print("fin")
    def collate(self, batch,  num_candidates):
        candidate_batch=set()
        query_batch=[]
        labels=[]
        corrects=[]
        for doc in batch:
            if len(doc["gold_ent"])>0:
                query=doc["augmented_seq"] if "augmented_seq" in doc else doc["NNQT_question"]
                correct=random.choice(doc["gold_ent"])
                corrects.append(correct)
                candidates=random.sample(doc["negatives"],num_candidates-1)
                candidates.append(correct)
                candidate_batch.update(candidates)
                query_batch.append("query: " + query)
        candidate_batch = list(candidate_batch)
        random.shuffle(candidate_batch)
        for el in corrects:
            labels.append(candidate_batch.index(el))
        candidate_batch = ["passage: " + self.entities[cand] if cand in self.entities else cand for cand in
                     candidate_batch]




        return query_batch,candidate_batch,labels



    def make_forward_pass(self, batch):
        queries,candidates,labels=self.collate(batch,num_candidates=15)
        len_q=len(queries)
        queries.extend(candidates)

        token_input = self.tokenizer(queries, max_length=512, padding=True, truncation=True, return_tensors='pt')
        token_input.to(self.device)
        labels = torch.tensor(labels,device=self.device)
        loss, logits = self.model(token_input,len_q,labels)
        return logits, loss
    def evaluate(self,eval_data):
        self.model.eval()
        sample = random.sample(list(self.entities.keys()),200000)
        sample_app=[]
        for sp in eval_data:
            sample_app.extend(sp["gold_ent"])
        sample_app.extend(sample_app)
        sample.extend(sample_app)
        encodings = []
        doc_indices = {}
        found =0
        not_found=0
        for i in tqdm(range(0, len(sample), 1000)):
            for el in range(i, min(i + 1000, len(sample))):
                doc_indices[el] = sample[el]
            sample_repr = ["passage: " + self.entities[sample[el]] if sample[el] in self.entities
                           else sample[el] for el in range(i, min(i + 1000, len(sample)))]
            # print(sample_repr)
            batch = self.tokenizer(sample_repr, max_length=512, padding=True, truncation=True, return_tensors='pt')
            batch.to(device)
            current_documents = []
            encs = self.model.encode_candidate(batch).tolist()
            encodings.extend(encs)
        x_dim = len(encodings)
        y_dim = len(encodings[0])
        vectors = numpy.zeros((x_dim, y_dim), dtype=numpy.float32)
        for i in range(0, len(encodings)):
            vectors[i] = numpy.asarray(encodings[i])
        print("start indexing")
        self.index = DenseFlatIndexer(vector_sz=y_dim)
        # index=DenseHNSWFlatIndexer(vector_sz=y_dim)
        self.index.index_data(vectors)
        self.index.index_id_to_db_id = doc_indices
        for i in tqdm(range(0, len(eval_data), 100)):
            sample_repr = ["query: " + eval_data[el]["augmented_seq"] if "augmented_seq" in eval_data[el]
                           else eval_data[el]["NNQT_question"]
                           for el in range(i, min(i + 100, len(eval_data)))]

            batch = self.tokenizer(sample_repr, max_length=512, padding=True, truncation=True, return_tensors='pt')

            batch.to(device)
            current_documents = []
            encs = self.model.encode_context(batch).tolist()
            cands_per_doc = self.index.search(encs, 10)
            for q_ind in range(len(cands_per_doc)):
                negatives = []
                for ent in eval_data[q_ind + i]["gold_ent"]:
                    if ent in cands_per_doc[q_ind]:
                        found+=1
                    else:
                        not_found+=1
        results = found / (not_found + found)
        return results




def load_training():
    parser = RankingParser(add_model_args=True)
    parser.add_training_args()
    parser.add_eval_args()

    # args = argparse.Namespace(**params)
    args = parser.parse_args()
    print(args)
    params = args.__dict__

    global device
    device = torch.device(
        "cuda:" + str(params["gpu_id"]) if torch.cuda.is_available() else "cpu")

    train_data=json.load(open("/data/QA_Experiments/QA_Experiments/Contextual_Augmentation_EL/data/qald_10_augmented_linked_rel.json","r",encoding="utf-8"))
    test_data = json.load(
        open("/data/QA_Experiments/QA_Experiments/Contextual_Augmentation_EL/data/lcquad_augmented_linked_rel.json", "r",
             encoding="utf-8"))
    entities=pickle.load(open("/data/QA_Experiments/QA_Experiments/data/label_to_id.pkl","rb"))
    entities={v: k for k, v in entities.items()}
    for el in train_data:
        gold_entities = re.findall(r"Q[0-9]+", el["sparql_wikidata"])
        gold_relations = re.findall(r"P[0-9]+", el["sparql_wikidata"])
        el["gold_ent"]=gold_entities
        el["gold_rel"]=gold_relations
    for el in test_data:
        gold_entities = re.findall(r"Q[0-9]+", el["sparql_wikidata"])
        gold_relations = re.findall(r"P[0-9]+", el["sparql_wikidata"])
        el["gold_ent"]=gold_entities
        el["gold_rel"]=gold_relations
    # for E5
    trainer=Trainer(params,device)
    trainer.entities=entities

    #train_dataloader = DataLoader(list(entities.keys()), shuffle=True, batch_size=1,
    #                              )
    # train_inst=Trainer.TrainerRanker(params=params, evaluate_after_batch=params["eval_interval"], device=device)

    optimizer, scheduler = trainer.getOptimizerAndSheduler(10000)

    #trainer.regenerate_train_data(train_data)
    return trainer,  optimizer, scheduler,train_data, test_data


def save_model(model, tokenizer, output_dir):
    """Saves the model and the tokenizer used in the output directory."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model_to_save = model.module if hasattr(model, "module") else model
    output_model_file = os.path.join(output_dir, "pytorch_model.bin")
    output_config_file = os.path.join(output_dir, "model_config")
    torch.save(model_to_save.state_dict(), output_model_file)
    # model_to_save.config.to_json_file(output_config_file)
    tokenizer.save_vocabulary(output_dir)



def collate(batch):
    return batch

def train(epochs):
    # trainer,evaluator, train_dataloader, optimizer, scheduler = load_train_only_Graph_Model(device)
    trainer,  optimizer, scheduler,train_data,test_data = load_training()
    #results = trainer.evaluate(test_data)
    # index, mrr = evaluator.evaluate_mrr(trainer.model)
    #print("---------------------------Results in Epoch------------------------:")
    #print("Recall" + str(results))
    # print(evaluator.evaluate(trainer.model))
    #results, mrr = trainer.evaluate(test_data,30,10)
    #results, mrr = trainer.evaluate(test_data, 100, 10)
    trainer.model.train()
    # results, mrr = evaluator.evaluate_mrr(trainer.model)
    #print(results)
    #print(mrr)
    dataloader=DataLoader(train_data, shuffle=False, batch_size=10,
               collate_fn=collate)

    for e in range(epochs):
        random.shuffle(train_data)
        dataloader = DataLoader(train_data, shuffle=False, batch_size=10,
                                collate_fn=collate)
        iter_ = tqdm(dataloader, desc="Training")
        num_batch = 0
        # step=0
        for step, batch in enumerate(iter_):
            if step%1300==0:
                trainer.model.eval()
                trainer.regenerate_train_data(train_data,e,step*10,min(len(train_data),(step*10)+(1300*10)))
                trainer.model.train()
            # batch=data_processing.create_batch_ent(batch[0],list(entities[batch[0]]),random.sample(list(documents),1000),doc_to_ent)
            # batch = data_processing.create_batch_index_document(batch[0], entities,  encoding_map,
            #                                           index, doc_to_ent)
            logits, loss = trainer.make_forward_pass(batch)
            if trainer.grad_acc_steps > 1:
                loss = loss / trainer.grad_acc_steps
            loss.backward()


            if (step + 1) % trainer.grad_acc_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    trainer.model.parameters(), trainer.params["max_grad_norm"]
                )
                noise_function = trainer.params["noise_approach"]
                if noise_function == "anticorrelated_noise_prev_term":
                    noise.add_anticorrelated_noise_prev_term(optimizer, device)
                if noise_function == "gausian_noise":
                    noise.add_gausian_noise(optimizer, device)
                if noise_function == "anticorrelated_noise_gradient":
                    noise.add_anticorrelated_noise_gradient(optimizer, device)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            '''
            if (step+1)% 200 == 0:
                results, mrr = trainer.evaluate(test_data,30,10)
                print("recall at 10:"+str(results))
                print("mrr: "+str(mrr))
            '''
        print("Start evaluation after epoch: " + str(e))
        trainer.model.eval()
        results = trainer.evaluate(test_data)
        # index, mrr = evaluator.evaluate_mrr(trainer.model)
        print("---------------------------Results in Epoch------------------------:" + str(e))
        print("Recall"+str(results))
        # Recall writing in a file
        #trainer.regenerate_train_data(train_data)
        # writing mrrs
        #encoding_map = encode_documents(documents, trainer.model, trainer.collator)
        epoch_output_folder_path = os.path.join(
            trainer.params["model_dump_folder"], "epoch_{}".format(e)
        )
        save_model(trainer.model,trainer.tokenizer,  epoch_output_folder_path)
        trainer.model.train()


train(10)