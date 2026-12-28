# Domain-Adaptive NLP System for Sentiment Analysis

A final-year B.Tech Information Technology team project exploring cross-domain sentiment classification using Python, BERT and LSTM. The model learns from product and movie review sentences and is evaluated on restaurant review sentences, testing generalization across domains.

## Project overview

- **Source domains:** Amazon product reviews + IMDb movie reviews.
- **Unseen target domain:** Yelp restaurant reviews.
- **Task:** Binary sentiment classification (0 = negative, 1 = positive).
- **Model:** Pretrained BERT contextual representations, a 64-unit LSTM, dropout (0.3), and a two-class softmax output.
- **Evaluation:** Accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC.

This is a cross-domain transfer/generalization baseline. The supplied implementation does not implement an adversarial domain classifier or a gradient reversal layer.

## Dataset

| Domain | Negative | Positive | Total | Role |
| --- | ---: | ---: | ---: | --- |
| Amazon | 500 | 500 | 1,000 | Source training/validation |
| IMDb | 500 | 500 | 1,000 | Source training/validation |
| Yelp | 500 | 500 | 1,000 | Target-domain test only |

The three files in `Datasets/` are from the UCI Sentiment Labelled Sentences dataset.

**Citation:** Kotzias, D. (2015). *Sentiment Labelled Sentences* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57604

**Related paper:** Kotzias, D., Denil, M., de Freitas, N., & Smyth, P. (2015). *From Group to Individual Labels using Deep Features*. KDD 2015.

**Dataset license:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dataset source: [UCI repository](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences). Included files are unchanged from the team's ZIP.

## Architecture

```mermaid
flowchart TD
    A[Amazon + IMDb: source reviews] --> B[Source train and validation split]
    B --> C[BERT tokenizer: 64 tokens]
    C --> D[Pretrained BERT]
    D --> E[LSTM 64 units]
    E --> F[Dropout + binary softmax]
    G[Yelp: held-out target reviews] --> H[Final cross-domain evaluation]
    F --> H
```

## Run locally

Use a compatible Python 3.10 or 3.11 environment. TensorFlow installation and BERT training may depend on your platform. The first run downloads pretrained BERT weights and may take considerable time on a CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Validate input data without training
python multidomain.py --data-check

# Train and evaluate
python multidomain.py --epochs 3 --batch-size 16

# Generate the evaluation plots
python evaluation_plots.py
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` instead of `source`.

## Repository structure

```text
Datasets/             # Original labelled review files
multidomain.py        # Data processing, model training, held-out evaluation
evaluation_plots.py   # Confusion matrix and ROC curve
requirements.txt      # Suggested Python dependencies
.gitignore            # Excludes generated artifacts, caches and video
```

Training writes model weights, tokenizer files, actual evaluation metrics and prediction arrays to `artifacts/`. The plotting script generates PNGs using those predictions. No performance number is claimed here until the revised pipeline is trained and evaluated.

## Portfolio revision

This repository is a cleaned, corrected version of the submitted team project. The supplied code used three sentiment outputs even though its labels were binary, and default CSV quote handling caused IMDb rows to be merged. The portfolio revision aligns the model and plots to the dataset labels, parses reviews with quoting disabled, and uses a validation split from source domains so that Yelp remains held out. The original BERT + LSTM architecture is retained. The full training run has not been revalidated in the portfolio preparation environment.

## Credits

Final-year team project, Batch A16, Department of Information Technology, Sir C R Reddy College of Engineering.

- A. Chandra Mounika
- K. Ch. S. Surya Ganesh
- A. Surendra Babu (portfolio repository)
- K. Devisri Raju

Project guide: B. Ramesh Babu.

This project is shared as a team academic project with permission. Team contributions are acknowledged; the portfolio revision is not a claim of sole authorship. The code is not assigned an open-source license without the team's agreement.
