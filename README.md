# Medical Transcripts Classification

A comprehensive machine learning project for classifying medical transcriptions into corresponding medical specialties using various traditional ML, deep learning, and transformer-based approaches.

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Models Implemented](#models-implemented)
- [Results](#results)
- [Usage](#usage)
- [License](#license)

## Overview

This project tackles the challenge of automatically classifying medical transcriptions into medical specialties. Two classification scenarios are explored:
- **40 Classes**: Original dataset with all medical specialties
- **13 Classes**: Reduced dataset addressing class imbalance by grouping underrepresented specialties

The project implements and compares multiple approaches including traditional machine learning (SVM, Logistic Regression), deep learning (LSTM, BiLSTM), and state-of-the-art transformer models (BERT, PubMedBERT, GPT-2).

## Dataset

**Source**: [Medical Transcriptions Dataset from Kaggle](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions)

**Description**: The dataset contains medical transcriptions across 40 different medical specialties including:
- Surgery
- Consult - History and Phy.
- Cardiovascular / Pulmonary
- Orthopedic
- Radiology
- General Medicine
- Gastroenterology
- Neurology
- SOAP / Chart / Progress Notes
- Obstetrics / Gynecology
- Urology
- Discharge Summary
- And 28 additional specialties

**13-Class Reduction**: To address severe class imbalance, the top 12 most frequent specialties were selected, with remaining classes grouped into an "Others" category.

## Installation

### Requirements
```bash
pip install pandas numpy scikit-learn
pip install tensorflow keras
pip install torch torchvision torchaudio
pip install transformers[torch]
pip install gensim nltk
pip install matplotlib
```

### Setup
```bash
git clone https://github.com/akhavansafaei/medical_transcripts_classification.git
cd medical_transcripts_classification
```

## Project Structure

```
medical_transcripts_classification/
│
├── 13 classes/                           # 13-class classification experiments
│   ├── medical_balancing_dataset.ipynb   # Dataset balancing and preparation
│   ├── medical_lstm_2_(1).ipynb          # LSTM model implementation
│   ├── medical_svm_pp_LR_2.ipynb         # SVM & Logistic Regression
│   └── results_r.zip                     # Results and evaluation metrics
│
├── 40 classes/                           # 40-class classification experiments
│   ├── medical_dataset_bert.ipynb        # BERT-based models
│   ├── medical_lstm.ipynb                # LSTM model implementation
│   ├── medical_svm_pp_LR.ipynb           # SVM & Logistic Regression
│   └── results.zip                       # Results and evaluation metrics
│
├── analyzing_error.ipynb                 # Error analysis and model evaluation
├── report.pdf                            # Detailed project report
├── LICENSE                               # Apache 2.0 License
└── README.md                             # This file
```

## Methodology

### 1. Text Preprocessing Pipeline
- **Punctuation Removal**: Clean special characters
- **Lowercase Conversion**: Normalize text case
- **Stopword Removal**: Remove common English stopwords
- **Stemming**: Porter Stemmer for word reduction
- **Lemmatization**: WordNet Lemmatizer for canonical forms

### 2. Feature Extraction Methods
- **TF-IDF Vectorization**: Term frequency-inverse document frequency
- **Count Vectorization**: Bag-of-words representation
- **GloVe Embeddings**: Pre-trained 100-dimensional word vectors
- **Word2Vec**: Custom trained embeddings (300-dimensional)
- **Transformer Encodings**: Contextual embeddings from BERT-based models

### 3. Data Splitting
- **Training Set**: 80% of data
- **Validation Set**: Created from training split for hyperparameter tuning
- **Test Set**: 20% of data (stratified sampling)

## Models Implemented

### Traditional Machine Learning
1. **Support Vector Machine (SVM)**
   - Linear kernel
   - Tested with TF-IDF, Count Vectorizer, and GloVe embeddings
   - With and without preprocessing

2. **Logistic Regression**
   - Multi-class classification
   - Various feature representations

### Deep Learning
3. **LSTM (Long Short-Term Memory)**
   - Word2Vec embeddings (300-dim)
   - Max sequence length: 512-1000 tokens
   - Architecture: Embedding → LSTM → Dense layers

4. **Bidirectional LSTM**
   - Enhanced context understanding
   - 128-256 hidden units
   - Dropout regularization (0.5)

### Transformer Models
5. **BERT (bert-base-uncased)**
   - Fine-tuned for sequence classification
   - Max sequence length: 512 tokens
   - 5 training epochs, batch size: 16

6. **PubMedBERT (microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext)**
   - Domain-specific BERT trained on biomedical literature
   - Best performing model for medical text

7. **GPT-2**
   - Autoregressive transformer
   - Adapted for classification task
   - Batch size: 8, max length: 512

## Results

### 13-Class Classification

| Model | Preprocessing | Accuracy | Notes |
|-------|--------------|----------|-------|
| **PubMedBERT** | No | **40.85%** | Best performing model |
| PubMedBERT | Yes | 38.83% | With lemmatization |
| BERT | No | 35.71% | Base transformer |
| BERT | Yes | 35.92% | With preprocessing |
| GPT-2 | No | 35.92% | Autoregressive model |
| GPT-2 | Yes | 35.01% | With preprocessing |
| BiLSTM | Yes | 36.52% | Deep learning baseline |
| BiLSTM | No | 35.31% | Without preprocessing |
| Logistic Regression (GloVe) | No | 32.39% | Traditional ML |
| SVM (GloVe) | No | 27.87% | Traditional ML |
| SVM (TF-IDF) | No | 21.93% | Feature-based |
| Logistic Regression (TF-IDF) | No | 27.77% | Feature-based |

### 40-Class Classification

| Model | Preprocessing | Accuracy | Notes |
|-------|--------------|----------|-------|
| **PubMedBERT** | Yes | **36.92%** | Best for 40 classes |
| PubMedBERT | No | 36.92% | Consistent performance |
| BERT | No | 36.02% | General transformer |
| BERT | Yes | 35.51% | With preprocessing |
| GPT-2 | Yes | 33.80% | Autoregressive approach |
| BiLSTM | No | 31.49% | Deep learning |
| Logistic Regression (TF-IDF) | No | 29.28% | Traditional ML |
| Logistic Regression (GloVe) | No | 28.27% | Embedding-based |

### Key Findings
1. **Domain-specific models excel**: PubMedBERT consistently outperforms general-purpose transformers
2. **Preprocessing impact**: Minimal improvement or slight degradation with traditional preprocessing for transformers
3. **Class imbalance**: Reducing to 13 classes improves overall accuracy
4. **Model complexity**: Transformers significantly outperform traditional ML and standard deep learning approaches

## Usage

### Training a Model (Example: BERT for 13 classes)

```python
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset
import torch

# Load tokenizer and model
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=13)

# Prepare data
train_encodings = tokenizer(train_texts, truncation=True, padding=True,
                            return_tensors='pt', max_length=512)
train_dataset = TensorDataset(train_encodings['input_ids'],
                              train_encodings['attention_mask'],
                              torch.tensor(train_labels))

# Train model (see notebooks for complete training loop)
```

### Running Experiments

1. **Data Preparation**: Start with `medical_balancing_dataset.ipynb`
2. **Traditional ML**: Use `medical_svm_pp_LR.ipynb` or `medical_svm_pp_LR_2.ipynb`
3. **Deep Learning**: Use `medical_lstm.ipynb` or `medical_lstm_2_(1).ipynb`
4. **Transformers**: Use `medical_dataset_bert.ipynb`
5. **Error Analysis**: Use `analyzing_error.ipynb` for detailed evaluation

### Data Paths
Update the Google Drive paths in notebooks:
```python
train = pd.read_csv('/content/drive/My Drive/train.csv')
test = pd.read_csv('/content/drive/My Drive/test.csv')
```

## Challenges and Solutions

### Challenge 1: Class Imbalance
- **Problem**: 40 classes with highly imbalanced distribution
- **Solution**: Grouped underrepresented classes into "Others" category, creating balanced 13-class dataset

### Challenge 2: Long Medical Texts
- **Problem**: Medical transcriptions often exceed typical model limits
- **Solution**: Truncation to 512 tokens for transformers, 1000 tokens for LSTMs

### Challenge 3: Domain-Specific Terminology
- **Problem**: Medical jargon not well-represented in general models
- **Solution**: Utilized PubMedBERT, trained specifically on biomedical literature

## Future Work

1. **Hierarchical Classification**: First predict broad category, then specific specialty
2. **Ensemble Methods**: Combine predictions from multiple models
3. **Data Augmentation**: Generate synthetic samples for underrepresented classes
4. **Longer Context Models**: Use models like Longformer for full transcription processing
5. **Multi-task Learning**: Joint training with related medical NLP tasks

## Citation

If you use this work, please cite:
```
@misc{medical-transcripts-classification,
  author = {Akhavan Safaei},
  title = {Medical Transcripts Classification},
  year = {2023},
  publisher = {GitHub},
  url = {https://github.com/akhavansafaei/medical_transcripts_classification}
}
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Dataset: [Medical Transcriptions on Kaggle](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) by tboyle10
- Transformer models: [Hugging Face Transformers](https://huggingface.co/transformers/)
- PubMedBERT: Microsoft Research
- Pre-trained embeddings: [GloVe](https://nlp.stanford.edu/projects/glove/) by Stanford NLP

## Contact

For questions or collaboration opportunities, please open an issue on GitHub.

---

**Note**: This project was developed for research and educational purposes. Medical classification models should not be used in production healthcare settings without proper validation and regulatory approval.
