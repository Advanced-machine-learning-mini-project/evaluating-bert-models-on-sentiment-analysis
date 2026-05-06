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


For training, we used all the 25k reviews. In addition, `roberta-base` tokenizer for roBERTa, while `bert-base-uncased` for BERT. Finally, during training, we computed the cross-entropy loss at each epoch and used it to compare the performance of the different models.



# Experimental results and analysis

The final evaluation in our python notebook was performed on a shuffled test subset (5k reviews) of the IMDB dataset and the experiments were done through google collab due to its optimized gpu feature.

The table below summarizes the reported test-set performance:

| Model                 | Accuracy | Precision | Recall | F1-score | Training Time |
|-----------------------|----------|-----------|--------|----------|---------------|
| Frozen BERT           | 0.8000   | 0.8001    | 0.8000 | 0.8000   | 30 min        |
| Adapter BERT          | 0.8416   | 0.8420    | 0.8416 | 0.8415   | 45 min        |
| Full Fine-tuning BERT | 0.8996   | 0.9067    | 0.8996 | 0.8991   | 1 h 30 min    |
| RoBERTa               | 0.9310   | 0.9310    | 0.9310 | 0.9310   | 1 h 15 min    |



The results show a clear performance gap between models that update only a small number of parameters and models that update the full transformer. Frozen BERT achieved the lowest f1-score and accuracy of 80% because the pretrained BERT encoder was not allowed to adapt to the IMDB sentiment task and no weights updated during training. Only the final linear classifier was trained, so the model relied on generic language representations rather than task-specific sentiment features. However, it had the fastest training time of 30 minutes.

Full fine-tuning BERT performed strongly with the longest training time of 1 hour and 30 minutes, reaching an F1-score of 90% and an accuracy of 89%. This confirms that allowing all BERT parameters to update during training it can take a lot of time and gpu power but it gives the model enough flexibility to capture sentiment-specific language patterns in movie reviews, including contextual phrases and negations. 

Adapter BERT was somewhere in the middle. It improved its accuracy and F1 score by ~4% over Frozen BERT, by adding a small trainable bottleneck adapter layer on top of the frozen BERT representations and it also took half the time of the fully finetuned BERT (45 min) to be trained. This helped the model learn task-specific information while still keeping most of the pretrained BERT parameters fixed. However, its performance remained below full fine-tuning, suggesting that the adapter configuration used in the notebook was not expressive enough to match fully trainable transformer layers on this dataset.

Overall, RoBERTa achieved the best score, with an accuracy and F1-score of 93.1%, with a faster training time than fully fine-tuned by 15 minutes. Its small advantage over fully fine-tuned BERT is consistent with RoBERTa's improved pretraining strategy, including dynamic masking, removal of next sentence prediction, larger pretraining data, optimized settings and faster training time. Although the difference is not very large, RoBERTa was the strongest model in this experiment.


![confusion matrix](./figs/confusion_matrix.png)

The confusion matrices generated in the notebook further support these observations. The stronger models, Full Fine-tuning BERT and RoBERTa, made fewer mistakes across both negative and positive classes, while Frozen BERT produced more misclassifications. Since the dataset is balanced, the weighted precision, recall, and F1-score are close to the accuracy values for most models.


![training loss](./figs/training_loss.png)

Finally, in the figure above, we observe that all models trained for only 5 epochs showed a consistent decrease in training loss over time, indicating that each model was learning effectively during training. More specifically, Frozen BERT had the highest training loss across all epochs, with values ranging from 0.65 to 0.50, since most of its parameters remained fixed and only a small part of the network was trainable. The Adapter-based model achieved slightly lower losses, decreasing from 0.58 to 0.39, because the added adapter layers allowed limited task-specific learning while still keeping most of the original model frozen. In contrast, the fully fine-tuned BERT and RoBERTa models achieved the lowest training losses, with very similar ranges of 0.28 to 0.03 and 0.25 to 0.05 respectively. This is expected, as fully fine-tuning all model parameters provides greater flexibility for adapting to big datasets like IMDB in sentiment classification tasks. The exact values are shown in the table below:

| Model                  | Epoch 1 Loss | Epoch 2 Loss | Epoch 3 Loss | Epoch 4 Loss | Epoch 5 Loss |
|:-----------------------|-------------:|-------------:|-------------:|-------------:|-------------:|
| Frozen BERT            | 0.6654       | 0.6026       | 0.5594       | 0.5305       | 0.5088       |
| Full Fine-tuning BERT  | 0.2772       | 0.1523       | 0.0844       | 0.0438       | 0.0338       |
| Adapter BERT           | 0.5804       | 0.4319       | 0.4084       | 0.3981       | 0.3920       |
| RoBERTa                | 0.2540       | 0.1573       | 0.1112       | 0.0734       | 0.0463       |


# Discussion

This project shows that pretrained transformer models are very effective for sentiment classification, but the way they are adapted has a major impact on final performance. Simply freezing BERT and training a classifier is computationally cheaper, but it does not perform well enough for this task. Full fine-tuning gives a large performance improvement because the model can adjust its internal representations to the specific writing style and sentiment cues found in IMDB reviews.

The adapter-based method provides a useful middle ground. It trains far fewer parameters than full fine-tuning and performs better than Frozen BERT. This makes it attractive when computational resources are limited or when multiple task-specific models need to be trained without storing a full copy of BERT for each task. However, in this experiment, the adapter model did not match full fine-tuning, so further tuning of the adapter architecture, learning rate, batch size, or regularization settings may be needed.

RoBERTa produced the best result, which suggests that improvements in pretraining can transfer well to downstream sentiment classification. Its performance advantage over BERT was small but consistent across the reported metrics. For practical use, RoBERTa would be the preferred model if the goal is maximum accuracy, while Adapter BERT may be preferred when memory or training cost is more important.

There are also some limitations in this experiment. The current notebook mainly compares broad model adaptation strategies, but it does not deeply explore several BERT-specific improvements that could make the comparison stronger. For example, the project could test different fine-tuning schedules, layer-wise learning rate decay, and computational efficiency across models. Repeating experiments with different random seeds would also make the comparison more robust.

Overall, the experiment confirms the expected ranking of model adaptation strategies: Frozen BERT is fastest but least accurate, Adapter BERT improves efficiency while gaining performance, full fine-tuning performs very strongly, and RoBERTa gives the best overall result. 

To be concluded, among the models tested in our python notebook, RoBERTa achieved the best performance with the second highest running time, followed very closely by fully fine-tuned BERT. Adapter BERT offered a good compromise between efficiency and accuracy, while Frozen BERT had the weakest performance and the fastest training time because only the classifier layer was trained. These findings support the use of full transformer fine-tuning or stronger pretrained variants like RoBERTa for high-quality sentiment classification on the IMDB dataset. Finally, we can confidently say that this project helped us gain a deeper understanding of how modern transformers work, specifically BERT, and how small changes in its architecture can affect the model’s training time and performance.


# Future Improvements

Future improvements could focus on staged fine-tuning schedules, where the same BERT model is trained through multiple strategies one by one instead of using only a single training setup. For example, the model could begin with a frozen BERT encoder while only the classifier is trained, then gradually unfreeze the upper BERT layers, then apply layer-wise learning rate decay, and finally freeze selected layers again to stabilize the learned representations. Another possible schedule could start with full fine-tuning, move into LLRD, and end with a frozen or partially frozen phase to refine only the classifier. Testing these step-by-step schedules could show whether combining training strategies gives better stability and performance than using frozen BERT, full fine-tuning, or adapter training separately.

Another useful improvement would be layer-wise learning rate decay (LLRD). In LLRD, lower BERT layers use smaller learning rates while higher layers and the classifier use larger learning rates. This can help preserve general language knowledge in the lower layers while allowing the upper layers to adapt more strongly to sentiment classification.

Finally, the project could compare computational cost and memory use across Frozen BERT, Full Fine-tuning BERT, Adapter BERT, and RoBERTa. This could include training time, GPU memory usage, total parameters, trainable parameters etc. Adding these comparisons would make the analysis stronger because the best model is not only the one with the highest accuracy, but also the one that gives a good balance between performance and efficiency.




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
