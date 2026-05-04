# Title
Evaluating Fine-Tuning Strategies for Sentiment Analysis using BERT

# Team members
 - Nikolaos anagnostopoulos (nikan@itu.dk)
 - Ahmed Mohammed Mohammed Abdelraouf Hassan (ahmh@itu.dk)
 - Samikshya Rana (sran@itu.dk)

# Introduction
Sentiment analysis of movie reviews is an important way to understand how audiences truly feel after watching a film. This is crucial, as it helps the film industry and marketing teams refine their strategies. This study evaluates pretrained BERT-based models for sentiment classification on the IMDB dataset of 50k movie reviews (introduced in Maas et al. (2011)) and compares models such as Frozen BERT, fully fine-tuned BERT, Adapter BERT, and RoBERTa. Each model is trained on preprocessed text data to reduce noise on the models and evaluated with common metrics such as accuracy, F1 score, Precision & Recall and confusion matrix. 

# Motivation
This analysis is inspired by the paper Islam et al. (2024), which does a comparative analysis of sentiment classification on CNN, LSTM, CNN-LSTM, and BERT models on the IMDB dataset. In our case, we compare three BERT variants (frozen, fully fine-tuned and adapter-based) along with RoBERTa.

# Methodology

## Dataset
- **Dataset:** IMDB movie reviews
- **Size**: 50,000 rows,
    - **Train:** 25,000	(balanced pos / neg)
    - **Test:**	25,000	(balanced pos / neg)
    - **Unlabeled:** 50,000  (for unsupervised learning)
- **Labels:**  2  (0 = negative, 1 = positive)  
- **Text:** Raw movie review (string)
- **Description:** This dataset is a binary sentiment classification benchmark introduced in Maas et al., ACL 2011. It contains 50k polarized movie reviews scraped directly from IMDB, splited into 25k labeled reviews for training and another 25k for testing, plus additional 50k unlabeled for unsupervised learning. The reviews are labeled only strongly positive (score >= 7/10) or strongly negative (score <= 4/10), so the resulting classification task is difficult, yet clearly defined. Since its release, the dataset has become one of the standard text-classification benchmarks in NLP and sentiment analysis, used to evaluate models including ULMFiT, ELMo, BERT, RoBERTa, XLNet, ALBERT, and DistilBERT. The dataset is commonly accessed through libraries like Hugging Face Datasets (our case), TensorFlow Datasets, Keras, PyTorch.
- **Sentiment Distribution**:
  
![Sentiment Distribution](./figs/sentiment.png)

- **Sample Reviews**:
  
![Sample reviews](./figs/sample.png)

## Text Preparation 
Text preprocessing is a technique that cleans, formats and refines raw contextual data, making ready for complex natural language processing (NLP) tasks or training complex machine learning (ML) models. The main goal is to prepare and reduce unnecessary contextual noice during training, modeling or analysis.

In this case, we applied minimal text preprocessing consisting of only three steps such as eliminating HTML tags, removing emojis and converting all characters to lowercase. We avoided further text processing because it could negatively impact the performance of BERT models. For instance, removing the stop words “not”, “nor”, and “never”, would most likely change the meaning of the text and make it harder for the model to understand the true sentiment correctly during classification.

## BERT Architecture
The BERT architecture, introduced in Devlin et al. (2019), is very commonly used in text classification tasks due to its ability to capture deep contextual relationships between words. It is based on the transformer architecture, introduce in the 2017 article Attention Is All You Need, that uses self attention to capture the importance of different words in a sequence of the text, using encoders and decoders. BERT extends on it by applying a bidirectional approach, learning context from both directions at the same time, and built entirely from stacked encoder layers. 

![Pretaining + finetuning](./figs/pretraining_finetuning.png)
*Illustration of BERT pretraining and fine-tuning pipeline. Adapted from Talebi et al. (2024).*

The BERT framework has two phases: pre-training and fine-tuning. Pre-training learns general language patterns from large unlabeled text, while fine-tuning adapts the model to a specific task using labeled data. In pretraining, the input text is converted into three type of embeddings: token, segment and positional. These embeddings pass through each encoder layer, where the self attection captures the contextual information of the text using residual connections and layer normalization to enable stable training. The main two objectives of pretraining are Masked Language Modeling (MLM) which predicts masked tokens and Next Sentence Prediction (NSP) which checks if two sentences are related. 

In finetuning, the pre-trained BERT model is adapted to various downstream tasks such in this case Deep Neural Network (DNN) which predicts an output binary class (e.g. 0=negative or 1=positive) using the sigmoid function.

## Training models
During our experiment, we fine-tuned three variations of the BERT model (`frozen`, `fully fine-tuned`, `adapter`), alongside a `RoBERTa` model, using the IMDB dataset for a sentiment classification task. In the first approach, we froze all layers of BERT, except the output layer, reducing the number of parameters that needed to be updated, speeding up the training process. However, this method typically performs better on smaller datasets and tends to underperform on larger, more complex datasets like ours. Then, we fully fine-tuned the BERT model, allowing all layers to be updated during training rather than keeping them frozen. This approach typically improves the model’s performance but it also the training time and computational requirements, since all parameters are updated in every training step making ideal for larger dataset. The last BERT variation we used is an adapter-based model, where all pretrained BERT parameters were frozen, and only a small bottleneck adapter layer (768 -> 64 -> 768) and a classifier (768 -> 2) layer were trained. This often enables faster training while maintaining similar performance, making this variation well-suited for medium-sized datasets such as the IMDB dataset.


Finally, we used the roBERTa model (introduced in Liu et al., 2019) and we chose it because it is an upgraded version of the original BERT architecture. The main changes in its architecture is using dynamic masking instead of fixed, dropping Next sentence prediction (NSP) and segment embeddings and uses a character-level byte-pair encoding tokenization method instead of word-piece. In addition, RoBERTa is pretrained using larger text datasets and full sentences (e.g. Common Crawl News) with longer training time, larger mini-batches and better optimized hyperparameters, leading to improved performance over BERT.

## Training, experimental setup and metrics
The study was conducted using google colab GPU using Python as the primary coding language and hyperparameters that were selected based on Islam et al. (2024). The Hyperparameters used for all BERT variants are shown in the table below:


| Hyperparameter          | Value                                      |
|:------------------------|:-------------------------------------------|
| BERT Model              | 'bert-base-uncased'                        |
| Max_length              | 224                                        |
| Optimizer               | AdamW                                      |
| Learning Rate           | 2e-5                                       |
| Epochs                  | 5                                          |
| Batch Size              | 32                                         |
| Loss Function           | Crossentropy                               |
| Metrics                 | Accuracy, Precision, Recall, F1 score, Confusion Matrix|

And for RoBERTa:

| Hyperparameter          | Value                                      |
|:------------------------|:-------------------------------------------|
| BERT Model              | ’roberta-base’                             |
| Max_length              | 200                                        |
| Optimizer               | AdamW                                      |
| Learning Rate           | 2e-5                                       |
| Epochs                  | 5                                          |
| Batch Size              | 32                                         |
| Loss Function           | Crossentropy                               |
| Metrics                 | Accuracy, Precision, Recall, F1 score, Confusion Matrix|


For training, we used both only 5k labeled reviews for testing but all the 25k reviews for training. In addition, `roberta-base` tokenizer for roBERTa, while `bert-base-uncased` for BERT. Finally, during training, we computed the cross-entropy loss at each epoch and used it to compare the performance of the different models.




# Experimental results and analysis


![confusion matrix](./figs/confusion_matrix.png)

![training loss](./figs/training_loss.png)

| Model              | Accuracy | Precision | Recall | F1-score | Training Time |
|--------------------|----------|----------|--------|----------|---------------|
| Frozen BERT        | 0.8000   | 0.8001   | 0.8000 | 0.8000   | 30 min        |
| Adapter            | 0.8416   | 0.8420   | 0.8416 | 0.8415   | 45 min        |
| Full Fine-tuning   | 0.8996   | 0.9067   | 0.8996 | 0.8991   | 1 h 30 min    |
| RoBERTa            | 0.9310   | 0.9310   | 0.9310 | 0.9310   | 1 h 15 min    |






# Discussion







## References

```bibtex
@InProceedings{maas-EtAl:2011:ACL-HLT2011,
  author    = {Maas, Andrew L. and Daly, Raymond E. and Pham, Peter T.
               and Huang, Dan and Ng, Andrew Y. and Potts, Christopher},
  title     = {Learning Word Vectors for Sentiment Analysis},
  booktitle = {Proceedings of the 49th Annual Meeting of the Association for
               Computational Linguistics: Human Language Technologies},
  year      = {2011},
  pages     = {142--150},
  url       = {http://www.aclweb.org/anthology/P11-1015}
}

@inproceedings{islam2024comparative,
  title={Comparative analysis of sentiment classification on IMDB 50k movie reviews: A study using CNN, LSTM, CNN-LSTM, and BERT models},
  author={Islam, Md Touhidul and Parvin, Farjana and Sazan, Saad Ahmed and Amir, Tariq Bin},
  booktitle={2024 IEEE International Conference on Power, Electrical, Electronics and Industrial Applications (PEEIACON)},
  pages={512--517},
  year={2024},
  organization={IEEE}
}

@article{vaswani2017attention,
  title={Attention is all you need},
  author={Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N and Kaiser, {\L}ukasz and Polosukhin, Illia},
  journal={Advances in neural information processing systems},
  volume={30},
  year={2017}
}

@inproceedings{devlin2019bert,
  title={Bert: Pre-training of deep bidirectional transformers for language understanding},
  author={Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  booktitle={Proceedings of the 2019 conference of the North American chapter of the association for computational linguistics: human language technologies, volume 1 (long and short papers)},
  pages={4171--4186},
  year={2019}
}

@article{talebi2024exploring,
  title={Exploring the performance and explainability of fine-tuned BERT models for neuroradiology protocol assignment},
  author={Talebi, Salmonn and Tong, Elizabeth and Li, Anna and Yamin, Ghiam and Zaharchuk, Greg and Mofrad, Mohammad RK},
  journal={BMC Medical Informatics and Decision Making},
  volume={24},
  number={1},
  pages={40},
  year={2024},
  publisher={Springer}
}

@article{liu2019roberta,
  title={Roberta: A robustly optimized bert pretraining approach},
  author={Liu, Yinhan and Ott, Myle and Goyal, Naman and Du, Jingfei and Joshi, Mandar and Chen, Danqi and Levy, Omer and Lewis, Mike and Zettlemoyer, Luke and Stoyanov, Veselin},
  journal={arXiv preprint arXiv:1907.11692},
  year={2019}
}

```
