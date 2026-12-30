import tarfile
from email import message_from_bytes, policy
from pathlib import Path
from urllib.request import urlretrieve

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

URL = "https://spamassassin.apache.org/old/publiccorpus/"
FILES = {  # file name: label (1 = spam, 0 = not spam)
    "20030228_easy_ham.tar.bz2": 0,
    "20030228_hard_ham.tar.bz2": 0,
    "20030228_spam.tar.bz2": 1,
    "20050311_spam_2.tar.bz2": 1,
}


def get_text(raw):
    """Return the subject and body of an email."""
    email = message_from_bytes(raw, policy=policy.compat32)
    parts = [str(email.get("Subject", ""))]
    for part in email.walk():
        if part.get_content_maintype() == "text":
            payload = part.get_payload(decode=True) or b""
            parts.append(payload.decode("utf-8", errors="ignore"))
    return "\n".join(parts)


data = Path("data")
data.mkdir(exist_ok=True)

emails = {}  # using the text as the key removes duplicates
for name, label in FILES.items():
    if not (data / name).exists():
        print("Downloading", name)
        urlretrieve(URL + name, data / name)
    with tarfile.open(data / name) as archive:
        for member in archive:
            if member.isfile() and not member.name.endswith("cmds"):
                emails[get_text(archive.extractfile(member).read())] = label

texts, labels = list(emails), list(emails.values())
print(f"{len(texts)} emails, {sum(labels)} spam")

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, stratify=labels, random_state=42)

models = {
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=1000,
                                              class_weight="balanced"),
}

for title, classifier in models.items():
    model = make_pipeline(
        TfidfVectorizer(stop_words="english", max_features=20000), classifier)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n{title}")
    print(classification_report(y_test, predictions,
                                target_names=["not spam", "spam"]))
    print(confusion_matrix(y_test, predictions))
    joblib.dump(model, title.lower().replace(" ", "_") + ".joblib")