# 04. Human-in-the-Loop Evaluation - Complete Guide

## Table of Contents
1. [Introduction to HITL](#introduction)
2. [Why Human Evaluation?](#why-human-evaluation)
3. [Annotation Strategies](#annotation-strategies)
4. [Designing Evaluation Interfaces](#designing-interfaces)
5. [Agreement Metrics (Expert)](#agreement-metrics)
6. [Scaling with Model-as-a-Judge](#hybrid-eval)
7. [Best Practices](#best-practices)

---

## Introduction

**Human-in-the-Loop (HITL) Evaluation** is the process of using human judgment to assess the quality, accuracy, and safety of AI-generated content. While automated metrics are fast, humans remain the "gold standard" for nuance, tone, and complex reasoning.

### The Role of Humans in the AI Lifecycle
- **Ground Truth Creation**: Writing the "correct" answers for test sets.
- **Output Validation**: Rating how well the model performed.
- **Preference Tuning**: Choosing which of two outputs is better (RLHF).
- **Error Analysis**: Categorizing why a model failed.

---

## Why Human Evaluation?

Automated metrics (BLEU, ROUGE) often fail to capture:
- **Factuality**: A sentence can be grammatically perfect but factually wrong.
- **Reasoning**: Did the model follow a logical path or just guess?
- **Safety**: Detecting subtle bias or toxic implications.
- **Tone & Style**: Does the response sound professional or robotic?

| Metric Type | Cost | Speed | Nuance | Reliability |
|-------------|------|-------|--------|-------------|
| **Automated** | Low | Instant | Low | Low (Semantics) |
| **Model-based**| Med | Fast | Med | Med |
| **Human** | High | Slow | High | High (if trained) |

---

## Annotation Strategies

### 1. Point-Based Rating (Likert Scale)
Asking humans to rate an output from 1 to 5 on specific dimensions.

**Dimensions often rated:**
- **Helpfulness**: Did it solve the user's problem?
- **Honesty**: Is the information accurate?
- **Harmlessness**: Is it safe and unbiased?
- **Fluency**: Is the grammar/syntax correct?

### 2. Comparative Evaluation (Side-by-Side)
Presenting two outputs (A and B) and asking: "Which is better?"
- Often easier for humans than absolute rating.
- Basis for **Bradley-Terry models** used in Elo rankings (like Chatbot Arena).

### 3. Error Categorization
Instead of a score, annotators label specific issues:
- `[ ] Hallucination`
- `[ ] Incomplete`
- `[ ] Verbose`
- `[ ] Logic Error`

---

## Designing Evaluation Interfaces

A good interface reduces "annotator fatigue" and improves consistency.

### Minimalist Python UI (Streamlit Example)
```python
import streamlit as st

def human_eval_app():
    st.title("LLM Output Evaluator")
    
    # Data to evaluate
    prompt = "Explain photosynthesis to a 5-year-old."
    output = "Plants eat sunlight to make sugar. It's like cooking with light!"
    
    st.subheader("Prompt")
    st.info(prompt)
    
    st.subheader("Model Output")
    st.write(output)
    
    # Evaluation Form
    with st.form("eval_form"):
        st.write("Rate the response:")
        accuracy = st.slider("Accuracy", 1, 5, 3)
        simplicity = st.slider("Simplicity (for age group)", 1, 5, 3)
        feedback = st.text_area("Specific issues?")
        
        submitted = st.form_submit_button("Submit Evaluation")
        if submitted:
            save_eval({"accuracy": accuracy, "simplicity": simplicity, "feedback": feedback})
            st.success("Thank you!")

def save_eval(data):
    # Logic to save to database or CSV
    pass
```

---

## Agreement Metrics (Expert)

When multiple humans evaluate the same data, they often disagree. We use statistical metrics to measure **Inter-Annotator Agreement (IAA)**.

### 1. Cohen's Kappa ($\kappa$)
Used for two annotators.
- **0**: Agreement by chance.
- **0.6 - 0.8**: Substantial agreement.
- **0.8 - 1.0**: Almost perfect.

### 2. Fleiss' Kappa
Used for 3+ annotators.

### 3. Why Agreement Matters
Low agreement usually means:
1. The **instructions** are ambiguous.
2. The **task** is too subjective.
3. The **annotators** need better training.

---

## Scaling with Model-as-a-Judge (Hybrid)

Since human evaluation is expensive, we use "LLM-as-a-Judge" (e.g., using GPT-4 to grade GPT-3.5).

### The "Judge" Prompt Pattern
```python
def get_judge_score(prompt, model_output, reference_answer):
    judge_system_prompt = """
    You are an impartial judge evaluating the quality of an AI response.
    Rate the response from 1-10 based on Accuracy and Tone.
    Provide a brief justification.
    
    Format:
    Score: [X]
    Reason: [Text]
    """
    
    user_content = f"""
    Prompt: {prompt}
    Reference: {reference_answer}
    AI Output: {model_output}
    """
    
    # Call a high-reasoning model (e.g., Claude 3 Opus or GPT-4o)
    return call_llm(judge_system_prompt, user_content)
```

**Note**: Always validate your "Model Judge" against a small set of human-reviewed data to ensure correlation.

---

## Best Practices

1. **Clear Guidelines**: Provide "Golden Examples" of what a 1 vs. a 5 looks like.
2. **Randomization**: Randomly swap Model A and Model B positions to avoid "position bias."
3. **Qualification Tests**: Only allow annotators who pass a baseline test.
4. **Audit**: Regularly review human ratings to catch low-effort submissions.

---

## Summary

| Strategy | When to Use | Key Metric |
|----------|-------------|------------|
| **Likert Scale** | Absolute quality tracking | Mean Score |
| **Side-by-Side** | Model comparison | Win Rate / Elo |
| **Labeling** | Debugging specific flaws | Error Distribution |
| **Model Judge** | Large scale testing | Correlation with Human |

---

**Next**: [05_Mini_Project_LLM_Evaluation.md](05_Mini_Project_LLM_Evaluation.md)
