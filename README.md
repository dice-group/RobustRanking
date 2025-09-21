# Entity Ranking using relaxed labels

This repository provides training and evaluation scripts for robust entity ranking using models E5 and BERT, with support for model calibration techniques
described in the paper.



## Installation

Install the required dependencies with:

```
pip install -r requirements.txt
```

## Training and evaluation with AIDA, Mintaka, and LcQuad dataset
For training the E5 model with for instance, with the AIDA dataset, a *relaxation parameter of 0.2*, on a *noisy dataset where 10% of the data* in a batch are noisy, please use the following command.

```
python3 generic_training.py --found_model e5 --dataset aida --type_optimization all_encoder_layers_e5 --learning_rate 3e-8 --gpu_id <id>  --noise_ratio 1 --label_relaxation yes --relaxation_param 0.2
```
for training with the BERT model with the same,

```
python3 generic_training.py --found_model biencoder --dataset aida --type_optimization all_encoder_layers --learning_rate 3e-6 --gpu_id <id>  --noise_ratio 2 --label_relaxation yes --relaxation_param 0.2
```

To train on the datasets Mintaka or LC-QuAD you need to replace **--dataset aida** with **--dataset mintaka** or **--dataset lcquad**.
For training on the MS MARCO dataset with BERT model, 

```
python3 training_msmarco.py --found_model biencoder --type_optimization all_encoder_layers --learning_rate 3e-6 --gpu_id <id>  --noise_ratio 2 --label_relaxation yes --relaxation_param 0.2
```

Note that all these will typically run with cross-entropy loss, however, if you want to run with pairwise ranking loss with label relaxation of 0.2 on MS MARCO dataset for bi-encoder model, then write

```
python3 training_msmarco.py --found_model biencoder --type_optimization all_encoder_layers --learning_rate 3e-6 --gpu_id <id>  --noise_ratio 2 --label_relaxation_pairwise yes --relaxation_param 0.2
```
Pleae follow the same for the e5 model as well. For the other datasets use the command described above, however, please put the parameter **--label_relaxation_pairwise yes** to generate the results using pairwise ranking loss.

If you want to run only with cross-entropy loss without the relaxation or smoothing run the following command,

```
python3 optuna_optimize.py --found_model biencoder --dataset msmarco --type_optimization all_encoder_layers --learning_rate 3e-6 --gpu_id <id>  --noise_ratio 0 --label_relaxation no 
```

## Results

The recall results will be automatically stored in *Results_Recall.txt* file, and the MRRs will be stored in *Results_MRR.txt* 


## For loading the data and the corresponding datasets have to be downloaded from the according repository
Due to the high volume of data, we could not upload them here. However, you could download them using the following repository.
lcquad2:https://github.com/AskNowQA/LC-QuAD2.0
mintaka: https://github.com/amazon-science/mintaka
for aida the files has to be in nif format:https://github.com/dice-group/gerbil


Note that, **to load the data successfully, you should create a folder named *data* and inside that create separate folders named aida, mintaka, and msmarco**.
A more detailed description will be published with the repository.
