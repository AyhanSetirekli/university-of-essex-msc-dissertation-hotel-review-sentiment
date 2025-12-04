# University of Essex MSc Dissertation: Hotel Review Sentiment Analysis

This repository contains the complete MSc dissertation project on sentiment analysis of TripAdvisor hotel reviews. The research compares lexical-based and TF-IDF feature extraction methods, then combines both approaches to achieve state-of-the-art performance.

## Overview

The project implements a hybrid sentiment classification pipeline that achieves **96.15% F1-score** on TripAdvisor hotel reviews, outperforming established benchmarks by Elango & Narayanan and Kasper & Vela.

## Key Features

- **Lexical-based feature extraction** using SentiWordNet with negation-awareness and adjective-focused analysis
- **TF-IDF vectorization** for statistical feature extraction
- **Hybrid pipeline** combining both approaches using FeatureUnion
- **SVM classifier** for final sentiment classification
- Comprehensive preprocessing and evaluation framework

## Repository Structure

```text
├── Abstract/               # Dissertation abstract (PDF)
├── Report/                 # Full dissertation report (PDF)
├── Code/                   # Implementation code
│   ├── Sentiment_Analysis.py   # Main sentiment analysis pipeline
│   ├── my_utils.py             # Utilities for SentiWordNet integration
│   └── data/                   # Data directory (SentiWordNet lexicon)
├── LICENSE                 # Project license
└── README.md              # This file
```

## Implementation Details

### Main Components

#### Sentiment_Analysis.py

- Processes 1000+ TripAdvisor hotel review files
- Implements custom `LexicalVectorizer` for sentiment lexicon-based features
- Combines lexical and TF-IDF features using scikit-learn's `FeatureUnion`
- Trains and evaluates multiple classifiers (SVM, Naive Bayes, Logistic Regression)
- Performs cross-validation and reports F1-scores, confusion matrices

#### my_utils.py

- Loads and processes SentiWordNet 3.0 lexicon
- Provides sentiment scoring utilities for the LexicalVectorizer
- Handles POS tagging and sentiment score aggregation

### Data

The system processes hotel review data from the dataset by Wang et al. (2010, 2011), available at:
<http://times.cs.uiuc.edu/~wang296/Data/>

Reviews are parsed from 1000+ hotel files in the format `hotel_[ID]_parsed.txt`.

### Requirements

- Python 3.x
- scikit-learn
- NLTK
- pandas
- numpy
- langdetect
- SentiWordNet 3.0 (place in `Code/data/` directory)

## Results

The hybrid approach combining lexical and TF-IDF features with SVM classification achieved:

- **F1-Score: 96.15%**
- Superior performance compared to baseline methods
- Effective handling of negation and sentiment modifiers

## Academic Context

This work was completed as part of an MSc dissertation at the University of Essex. The research demonstrates the effectiveness of combining knowledge-based (lexical) and statistical (TF-IDF) approaches for sentiment analysis tasks.

## Citation

If you use this code or reference this work, please cite the dissertation:

- Author: Ayhan Setirekli
- Institution: University of Essex
- Registration Number: 1506441

## Acknowledgments

The LexicalVectorizer implementation and SentiWordNet utilities are adapted from Richert and Coelho (2013). All other code is original work by the author.

## License

See LICENSE file for details.
