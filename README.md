# Email Spam Classification Using Logistic Regression

A machine learning project that classifies emails as **Spam** or **Not Spam (Ham)** using **TF-IDF vectorization** and **Logistic Regression**.

## Project Overview

This project processes raw email text, converts it into numerical features using TF-IDF, trains a Logistic Regression classifier, and evaluates its performance on unseen data.

The dataset contains **5,728 emails** with two main columns:

* `text` — Email content, including the subject.
* `spam` — Binary label where `1` represents spam and `0` represents ham.

## Technologies

* Python
* Pandas
* Scikit-Learn
* TF-IDF Vectorization
* Logistic Regression

## Machine Learning Workflow

### 1. Data Cleaning and Exploration

* Load the email dataset using Pandas.
* Check for missing values.
* Identify duplicate records.
* Extract email text and target labels.
* The dataset contains **33 duplicate entries**.

### 2. Feature Extraction

Email text is converted into numerical features using `TfidfVectorizer`.

Configuration:

* Convert text to lowercase.
* Remove standard English stop words.
* Limit the vocabulary to the top **5,000 features**.

### 3. Train-Test Split

The dataset is divided into:

* **80% Training:** 4,582 emails
* **20% Testing:** 1,146 emails

A fixed random state is used to ensure reproducible results.

### 4. Model Training

A Logistic Regression classifier is trained with:

```python
LogisticRegression(
    max_iter=1000,
    C=0.5
)
```

## Model Performance

The model achieves approximately **96.77% accuracy** on the test dataset.

### Confusion Matrix

```text
[[855   1]
 [ 36 254]]
```

Where:

* **True Negatives:** 855
* **False Positives:** 1
* **False Negatives:** 36
* **True Positives:** 254

### Classification Report

| Class    | Precision | Recall | F1-Score |
| -------- | --------: | -----: | -------: |
| Ham (0)  |       96% |   100% |      98% |
| Spam (1) |      100% |    88% |      93% |

The model achieves **100% precision for spam**, meaning it produces only one false positive in the test set.

## Sample Predictions

The trained model can classify new email messages.

```text
"Congratulations! You have won $1000. Click here to claim your prize."
→ SPAM

"Hi Ali, please send me the project report before tomorrow."
→ NOT SPAM
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/email-spam-classifier.git
cd email-spam-classifier
```

Install the required dependencies:

```bash
pip install pandas scikit-learn
```

## Dataset Setup

Place the dataset in the project root directory and make sure it is named:

```text
emails.csv
```

The expected structure is:

```text
email-spam-classifier/
│
├── emails.csv
├── spam_classifier.py
└── README.md
```

## Running the Project

Run the Python script:

```bash
python spam_classifier.py
```

You can also run the project using Jupyter Notebook if the implementation is provided as a notebook.

## Future Improvements

* Save and load the trained model using `joblib`.
* Build a web interface for real-time email classification.
* Compare Logistic Regression with Naive Bayes, SVM, and other classifiers.
* Improve preprocessing using advanced NLP techniques.
* Deploy the classifier as a web API.

## License

This project is available for educational and research purposes.
