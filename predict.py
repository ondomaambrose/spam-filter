import joblib

model = joblib.load("logistic_regression.joblib")

while True:
    print("\nPaste an email, then type END on a new line (or QUIT to exit):")
    lines = []
    while True:
        line = input()
        if line.strip() in ("END", "QUIT"):
            break
        lines.append(line)

    if line.strip() == "QUIT":
        break

    text = "\n".join(lines).strip()
    if not text:
        continue

    spam_score = model.predict_proba([text])[0][1]
    label = "SPAM" if spam_score >= 0.5 else "NOT SPAM"
    print(f"{label} (spam score: {spam_score:.0%})")