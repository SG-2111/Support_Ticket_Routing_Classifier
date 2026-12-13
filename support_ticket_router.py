"""
Support Ticket Routing Classifier
Task 1 — AI Problem Design deliverable

Trains and evaluates a supervised text classifier that routes support
tickets into one of four departments. Includes a majority-class baseline,
two candidate models, and a rigorous evaluation suite (accuracy, macro-F1,
confusion matrix, failure gallery).
"""

import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# 1. DATA GENERATION  (swap for real CSV via load_data(path))
# ============================================================

def generate_synthetic_tickets(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate synthetic support tickets across 4 departments with realistic
    class imbalance (Billing 40%, Technical 30%, Account 20%, Shipping 10%).
    Replace with pd.read_csv("tickets.csv") for real data.
    """
    rng = np.random.RandomState(random_state)

    templates = {
        "Billing": [
            "I was charged twice for my order #{order}. Please refund.",
            "My invoice shows an incorrect amount. Can you fix it?",
            "I need a copy of my receipt for last month's payment.",
            "Why is my card being charged a subscription fee?",
            "I want to update my payment method on file.",
            "The refund for my cancelled order hasn't arrived yet.",
            "I see an unauthorized charge on my account statement.",
            "Can you explain the taxes on my latest bill?",
            "My discount code wasn't applied to the final charge.",
            "I need to dispute a transaction from {date}.",
        ],
        "Technical": [
            "The app crashes every time I try to log in.",
            "I can't connect to the server. Getting error 503.",
            "The dashboard isn't loading any data since this morning.",
            "My password reset link is expired. Please resend.",
            "The export button returns a blank file.",
            "I'm seeing a 404 error on the settings page.",
            "The mobile app won't sync with my desktop account.",
            "Two-factor authentication code is not arriving.",
            "The search function returns no results for valid queries.",
            "I get a timeout error when uploading large files.",
        ],
        "Account": [
            "How do I change the email on my account?",
            "I need to delete my account permanently.",
            "Can I transfer my account to a colleague?",
            "Please update my display name and profile photo.",
            "I want to merge two accounts I accidentally created.",
            "How do I enable two-factor authentication?",
            "My account is locked and I can't unlock it.",
            "I need to change my billing address.",
            "Can you help me recover access to an old account?",
            "I'd like to downgrade my subscription plan.",
        ],
        "Shipping": [
            "Where is my package? Tracking hasn't updated in 3 days.",
            "My order arrived damaged. I need a replacement.",
            "I entered the wrong shipping address. Can you fix it?",
            "The delivery was marked as delivered but I never got it.",
            "How long does standard shipping usually take?",
            "Can I change the delivery address before it ships?",
            "My package was returned to sender. What now?",
            "I need expedited shipping for an urgent order.",
            "The tracking number you sent doesn't work.",
            "Part of my order is missing from the box.",
        ],
    }

    class_probs = {"Billing": 0.40, "Technical": 0.30, "Account": 0.20, "Shipping": 0.10}
    classes = list(class_probs.keys())
    probs = list(class_probs.values())

    noise_suffixes = ["Thanks!", "Please help.", "Urgent.", "ASAP.", ""]

    rows = []
    for _ in range(n_samples):
        label = rng.choice(classes, p=probs)
        template = rng.choice(templates[label])

        text = template.replace("{order}", str(rng.randint(10000, 99999)))
        text = text.replace(
            "{date}",
            f"2024-{rng.randint(1, 13):02d}-{rng.randint(1, 29):02d}",
        )

        # Random casing + noise suffix to make the task non-trivial
        if rng.random() < 0.30:
            text = text.lower()
        if rng.random() < 0.20:
            text = text.upper()
        if rng.random() < 0.25:
            text = f"{text} {rng.choice(noise_suffixes)}"

        rows.append({"ticket_text": text.strip(), "department": label})

    return pd.DataFrame(rows)


# ============================================================
# 2. LOAD + PII STRIPPING
# ============================================================

EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
PHONE_RE = re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b")
LONGNUM_RE = re.compile(r"\b\d{5,}\b")


def strip_pii(text: str) -> str:
    """Remove emails, phone numbers, and long numeric IDs."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = LONGNUM_RE.sub("[NUM]", text)
    return text


def load_data(path: str | None = None) -> pd.DataFrame:
    """Load real data if path given; else generate synthetic."""
    if path:
        df = pd.read_csv(path)
        if not {"ticket_text", "department"}.issubset(df.columns):
            raise ValueError("CSV must contain columns: ticket_text, department")
        df = df.dropna(subset=["ticket_text", "department"]).copy()
        df = df.drop_duplicates(subset=["ticket_text"])
    else:
        df = generate_synthetic_tickets()

    df["ticket_text"] = df["ticket_text"].astype(str).map(strip_pii)
    return df.reset_index(drop=True)


# ============================================================
# 3. EVALUATION HELPERS
# ============================================================

def evaluate_model(y_true, y_pred, model_name, class_labels):
    """Print accuracy, macro-F1, per-class report, and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"\n{'=' * 60}")
    print(f"MODEL: {model_name}")
    print(f"{'=' * 60}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Macro-F1:  {macro_f1:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, target_names=class_labels, digits=4))

    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    print("Confusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=class_labels, columns=class_labels))

    return acc, macro_f1, cm


def plot_confusion_matrix(cm, class_labels, model_name, save_path=None):
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_labels, yticklabels=class_labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved confusion matrix to {save_path}")
    plt.show()


# ============================================================
# 4. BASELINE
# ============================================================

class MajorityBaseline:
    """Predicts the most frequent training label for every input."""

    def fit(self, X, y):
        self.majority_ = pd.Series(y).mode()[0]
        return self

    def predict(self, X):
        return [self.majority_] * len(X)


# ============================================================
# 5. PIPELINE FACTORY
# ============================================================

def make_vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        stop_words="english",
    )


def make_logreg_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=random_state,
        )),
    ])


def make_nb_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", MultinomialNB(alpha=0.5)),
    ])


# ============================================================
# 6. MAIN PIPELINE
# ============================================================

def run_pipeline(data_path: str | None = None, test_size: float = 0.2,
                 random_state: int = 42) -> dict:
    # --- Load
    print("Loading data...")
    df = load_data(data_path)
    print(f"Total samples: {len(df)}")
    print("Class distribution:")
    print(df["department"].value_counts().to_string())


    class_labels = sorted(df["department"].unique().tolist())
    # Force plain NumPy object arrays so sklearn indexing works with
    # pandas Arrow-backed string columns (pandas >= 2.1 / 3.x).
    X = np.array(df["ticket_text"].tolist(), dtype=object)
    y = np.array(df["department"].tolist(),  dtype=object)

    # --- Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

    # --- Baseline
    baseline = MajorityBaseline().fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)
    baseline_acc, _, _ = evaluate_model(
        y_test, y_pred_base,
        f"Baseline (majority = '{baseline.majority_}')",
        class_labels,
    )

    # --- Model 1: TF-IDF + LogReg
    model_lr = make_logreg_pipeline(random_state).fit(X_train, y_train)
    y_pred_lr = model_lr.predict(X_test)
    lr_acc, lr_f1, lr_cm = evaluate_model(
        y_test, y_pred_lr,
        "TF-IDF + Logistic Regression (class_weight='balanced')",
        class_labels,
    )

    # --- Model 2: TF-IDF + MultinomialNB
    model_nb = make_nb_pipeline().fit(X_train, y_train)
    y_pred_nb = model_nb.predict(X_test)
    nb_acc, nb_f1, _ = evaluate_model(
        y_test, y_pred_nb,
        "TF-IDF + Multinomial Naive Bayes",
        class_labels,
    )

    # --- Success criteria
    print(f"\n{'=' * 60}")
    print("SUCCESS CRITERIA CHECK (LogReg)")
    print(f"{'=' * 60}")
    mv_threshold = baseline_acc + 0.10
    print(f"Baseline accuracy:              {baseline_acc:.4f}")
    print(f"Minimum viable (baseline+0.10): {mv_threshold:.4f}")
    print(f"LogReg accuracy:                {lr_acc:.4f}  "
          f"-> {'PASS' if lr_acc >= mv_threshold else 'FAIL'}")
    print(f"Target macro-F1 (>= 0.80):      {lr_f1:.4f}  "
          f"-> {'PASS' if lr_f1 >= 0.80 else 'FAIL'}")

    # --- Guardrail: per-class recall >= 0.60
    report = classification_report(y_test, y_pred_lr, target_names=class_labels,
                                   output_dict=True)
    low_recall = [c for c in class_labels if report[c]["recall"] < 0.60]
    if low_recall:
        print(f"Guardrail FAIL — recall < 0.60 for: {low_recall}")
    else:
        print("Guardrail PASS — all classes have recall >= 0.60")

    # --- Plot
    plot_confusion_matrix(lr_cm, class_labels,
                          "TF-IDF + Logistic Regression",
                          save_path="confusion_matrix_lr.png")

    # --- Failure gallery
    print(f"\n{'=' * 60}")
    print("FAILURE GALLERY (LogReg — up to 5 misclassified)")
    print(f"{'=' * 60}")
    mis_idx = np.where(y_pred_lr != y_test)[0][:5]
    if len(mis_idx) == 0:
        print("No misclassifications on the test set.")
    for i in mis_idx:
        print(f"\nTEXT:      {X_test[i]}")
        print(f"TRUE:      {y_test[i]}")
        print(f"PREDICTED: {y_pred_lr[i]}")

    return {
        "baseline_acc": baseline_acc,
        "logreg_acc": lr_acc,
        "logreg_macro_f1": lr_f1,
        "nb_acc": nb_acc,
        "nb_macro_f1": nb_f1,
    }


# ============================================================
# 7. INFERENCE ENTRYPOINT
# ============================================================

def build_inference_model(data_path: str | None = None) -> Pipeline:
    """Return a fitted pipeline ready for production use."""
    df = load_data(data_path)
    return make_logreg_pipeline().fit(df["ticket_text"], df["department"])


if __name__ == "__main__":
    results = run_pipeline()
    print(f"\n\nFinal results dict: {results}")