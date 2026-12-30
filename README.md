# Email Spam Filter

AI course assignment by Ondoma Ambrose, 300 Level Computer Science, Covenant University

Classifies an email as spam or not spam.

## How it works

1. Takes the subject and body of each email
2. Converts the words to numbers using TF-IDF
3. Trains Naive Bayes and Logistic Regression models
4. Uses Logistic Regression to check new emails

## Dataset

[SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/):
4,549 emails after removing duplicates, 1,827 of them spam.
80% used for training, 20% (910 emails) for testing.

## Results

| Model               | Accuracy | Real emails marked spam | Spam missed |
| ------------------- | -------- | ----------------------- | ----------- |
| Naive Bayes         | 96%      | 25                      | 14          |
| Logistic Regression | 97%      | 11                      | 13          |

## Setup (Windows, Python 3.13)

```
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```
python train.py      # downloads the data and trains the models
python predict.py    # paste an email, then type END
```

## Limitations

- The training emails are old (about 2002 to 2005), so modern spam may be missed
- The test emails come from the same collection, so real-world accuracy is likely lower
- English only, and it does not check links, attachments or images
