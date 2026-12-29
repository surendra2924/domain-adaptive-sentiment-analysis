# Domain-Adaptive NLP System for Sentiment Analysis

A final-year B.Tech Information Technology team project using Python, BERT and LSTM to perform cross-domain sentiment classification.

## Project Results

The revised model was successfully trained and evaluated on an Apple Silicon MacBook.

| Metric | Result |
|---|---:|
| Cross-domain test accuracy | 90.60% |
| Macro F1-score | 90.57% |
| ROC-AUC | 0.973 |
| Correct predictions | 906/1,000 |

[View evaluation graphs and detailed results](results/README.md)

## Technologies Used

- Python 3.11
- TensorFlow and Keras
- Hugging Face Transformers
- BERT and LSTM
- NumPy and Pandas
- Scikit-learn
- Matplotlib and Seaborn

## Dataset

The UCI Sentiment Labelled Sentences dataset contains 3,000 reviews.

| Domain | Reviews | Purpose |
|---|---:|---|
| Amazon | 1,000 | Source domain |
| IMDb | 1,000 | Source domain |
| Yelp | 1,000 | Held-out test domain |

Training samples: 1,800  
Validation samples: 200  
Test samples: 1,000  

Labels: 0 = Negative, 1 = Positive.

Dataset source: [UCI Machine Learning Repository](https://doi.org/10.24432/C57604)

Citation: Kotzias, D. (2015). Sentiment Labelled Sentences [Dataset].

Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## System Architecture

```mermaid
flowchart TD
    A[Amazon + IMDb Reviews] --> B[Training and Validation Split]
    B --> C[BERT Tokenization]
    C --> D[Pretrained BERT]
    D --> E[LSTM - 64 Units]
    E --> F[Dropout and Binary Softmax]
    F --> G[Cross-Domain Evaluation]
    H[Yelp Test Reviews] --> G
```

This implementation evaluates cross-domain generalization using BERT and LSTM. It does not implement adversarial domain adaptation.

## How to Run

Use Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python multidomain.py --data-check
python multidomain.py --epochs 3 --batch-size 8
python evaluation_plots.py
```

On Windows, activate the virtual environment using:

```cmd
.venv\Scripts\activate
```

The first training run downloads pretrained BERT weights. Results may vary across environments and training runs.

## Evaluation Graphs

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### ROC Curve

![ROC Curve](results/roc_curve.png)

## Portfolio Revision

The original academic implementation was corrected to match the binary dataset labels and preserve all IMDb records. Yelp is kept separate from training and validation.

The revised pipeline has been successfully executed and evaluated.

## Team Members

Batch A16, Department of Information Technology,
Sir C R Reddy College of Engineering.

- A. Chandra Mounika
- K. Ch. S. Surya Ganesh
- A. Surendra Babu
- K. Devisri Raju

Project Guide: B. Ramesh Babu.

This repository presents a team academic project shared with permission and acknowledges all team contributions.
