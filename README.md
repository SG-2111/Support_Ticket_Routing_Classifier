# Support Ticket Routing Classifier

**Task 1 — AI Problem Design**

A narrow, measurable AI use case: route incoming support tickets to the correct department using supervised text classification.

---

## Problem

Customer support team leads currently **read every incoming ticket** and manually assign it to one of four departments — **Billing, Technical, Account, or Shipping**.

At **~800 tickets/day**, this routing step:

- Consumes roughly **20 minutes per agent per shift**
- Causes an estimated **15% misroute rate**, delaying resolution

---

## User

| Role | Responsibility |
|---|---|
| **Support team lead** *(primary)* | Sees the model's suggested department and **accepts or overrides** before the ticket reaches the department queue. |
| **Support agents** *(secondary)* | Receive tickets already routed to their department queue. |

---

## AI Role

- **Task type:** Supervised text classification
- **Output:** Single label per ticket, **4 classes**
- **Boundary:** The model **suggests** a routing label. It does **not** auto-send replies, auto-close tickets, or make any irreversible decision.

---

## Data Source

Historical support tickets exported from the helpdesk as a **CSV** with columns:

| Column | Type | Description |
|---|---|---|
| `ticket_text` | string | Subject + body concatenated |
| `department` | string | One of: `Billing`, `Technical`, `Account`, `Shipping` |

**Volume target:** 500–2,000 labeled examples.

**Privacy requirement:** PII — emails, order IDs, phone numbers — must be **regex-stripped before training**.

**Fallback:** If no real data is available, use the **synthetic generator** included in the code:

- 2,000 rows
- Realistic class imbalance: Billing 40%, Technical 30%, Account 20%, Shipping 10%

---

## Constraints

| Constraint | Decision |
|---|---|
| **Small dataset** | Prefer classical ML (TF-IDF + linear model) over fine-tuning a large language model. |
| **Class imbalance** | Use `class_weight="balanced"` and report **macro-F1**, not just accuracy. |
| **Privacy** | PII must be regex-stripped before the text reaches the model. |
| **Latency** | Inference must run in **< 2 seconds per ticket** (easily met by TF-IDF + Logistic Regression). |
| **Dependencies** | No external API calls required. Runs fully locally. |

---

## Workflow Boundary

| Boundary | Definition |
|---|---|
| **Starts** | When a ticket is created. |
| **Ends** | When the team lead accepts or overrides the suggested department. |
| **Out of scope** | Auto-replies, SLA prediction, multi-label routing, ticket prioritization |

---

## Success Criteria

| Criterion | Threshold |
|---|---|
| **Baseline** | Majority-class classifier (predicts `"Billing"` for everything). |
| **Minimum viable** | Beat baseline accuracy by **≥ 10 percentage points**. |
| **Target** | **Macro-F1 ≥ 0.80** on held-out test set. |
| **Guardrail** | **No single department has recall < 0.60** (prevents the model from systematically ignoring `Shipping`, the minority class). |

---

## Evaluation Approach

1. **Stratified 80/20 train/test split.**
2. Report **accuracy AND macro-F1** — accuracy alone is misleading under class imbalance.
3. **Per-class precision / recall / F1** via `classification_report`.
4. **Confusion matrix** — identify which departments get confused with each other.
5. **Failure gallery** — print 5 misclassified examples and explain why they failed.
6. **Baseline comparison** — all model metrics are reported against the majority-class baseline.

---

## Decision Gate

| Outcome | Condition |
|---|---|
| **Ship to pilot** | Macro-F1 ≥ 0.80 **and** no class recall < 0.60 |
| **Revise** | Macro-F1 between 0.65 and 0.80 |
| **Stop and re-scope** | Macro-F1 < 0.65 |

---

## Deliverables

| Artifact | Purpose |
|---|---|
| `support_ticket_router.py` | End-to-end pipeline: data → baseline → model → evaluation → failure gallery |
| `confusion_matrix_lr.png` | Visual diagnosis of where the Logistic Regression model fails |
| `run_output.txt` | Console output proving the evaluation protocol runs end-to-end |

---

## Notes on Execution

- The **synthetic dataset** validates the *evaluation harness*, not the model's generalization. Real-data thresholds (macro-F1 ≥ 0.80, per-class recall ≥ 0.60) are the gates the design holds a production model to.
- The design intentionally uses a **classical ML baseline** rather than a fine-tuned LLM — this keeps the evaluation grounded in a model whose behavior can be fully explained, and makes any future LLM upgrade comparable against a known reference point.
