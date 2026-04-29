# Mini Project: AI-Powered News Pipeline

## Project Overview
In this 1-1.5 hour project, you will build a complete Data Engineering pipeline that ingests news articles, cleans the text, extracts "AI relevance" using a simple scoring system (mocking an AI model), and stores the results in a structured, partitioned format.

### Learning Objectives
- Implement a multi-source ingestion pattern.
- Build a cleaning pipeline for unstructured text.
- Use batch processing for efficiency.
- Apply partitioning strategies for storage.

---

## Prerequisites
- Python 3.x
- Pandas installed (`pip install pandas`)

---

## Step 1: Data Ingestion (The "Mouth")
We will mock an API that returns news articles from different sources.

```python
import pandas as pd
import json
from datetime import datetime, timedelta
import random

def mock_news_api():
    """Simulates a news API returning articles"""
    topics = ['AI in Medicine', 'New SpaceX Launch', 'Climate Change Update', 'Generative AI Trends', 'Global Economy']
    sources = ['TechCrunch', 'BBC', 'Reuters', 'Wired']
    
    articles = []
    for i in range(50):
        articles.append({
            'id': i,
            'title': random.choice(topics) + f" {i}",
            'content': f"This is some long content about {random.choice(topics)}... " * 5,
            'source': random.choice(sources),
            'published_at': (datetime.now() - timedelta(days=random.randint(0, 7))).strftime('%Y-%m-%d %H:%M:%S')
        })
    return articles

# Ingest data
raw_data = mock_news_api()
print(f"Ingested {len(raw_data)} articles.")
```

---

## Step 2: Data Cleaning (The "Filter")
Clean the titles and content to prepare them for analysis.

```python
import re

def clean_text(text):
    """Basic text cleaning"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)  # Remove special chars
    text = text.strip()
    return text

def cleaning_pipeline(data):
    df = pd.DataFrame(data)
    df['clean_title'] = df['title'].apply(clean_text)
    df['clean_content'] = df['content'].apply(clean_text)
    return df

cleaned_df = cleaning_pipeline(raw_data)
print("Cleaning complete.")
```

---

## Step 3: Processing (The "Brain")
We'll simulate an AI model that scores how relevant an article is to "Artificial Intelligence".

```python
def calculate_ai_score(text):
    """Simulates an AI model scoring relevance"""
    keywords = ['ai', 'artificial', 'intelligence', 'generative', 'model', 'machine', 'learning']
    score = sum(1 for word in keywords if word in text)
    return min(score / 3, 1.0)  # Normalize to 0-1

def processing_batch(df):
    """Batch process records to add AI relevance"""
    df['ai_relevance'] = df['clean_content'].apply(calculate_ai_score)
    df['is_high_relevance'] = df['ai_relevance'] > 0.5
    return df

processed_df = processing_batch(cleaned_df)
print("Processing complete.")
```

---

## Step 4: Storage Strategy (The "Home")
Store the data as Parquet files partitioned by the `source`.

```python
import os

def save_partitioned_data(df, base_path='news_storage'):
    """Saves data partitioned by source"""
    if not os.path.exists(base_path):
        os.makedirs(base_path)
    
    # In a real scenario, we use df.to_parquet(partition_cols=['source'])
    # Here we'll simulate it with folders
    for source in df['source'].unique():
        source_path = os.path.join(base_path, f"source={source}")
        if not os.path.exists(source_path):
            os.makedirs(source_path)
        
        source_df = df[df['source'] == source]
        source_df.to_csv(os.path.join(source_path, 'data.csv'), index=False)

save_partitioned_data(processed_df)
print("Storage complete. Check the 'news_storage' folder!")
```

---

## Your Task: Extensions (The "Expert" Move)
To complete this project and reach "Expert" status, try adding these features:

1. **Incremental Ingestion:** Only "ingest" articles that haven't been processed yet (save a `state.json` file).
2. **Quality Check:** Add a validation step that rejects articles if the `content` is shorter than 20 characters.
3. **Real-time Alert:** Print a special message immediately if an article has an `ai_relevance` score of 1.0.
4. **Summary Report:** Create a final `report.json` that shows the average AI relevance per source.

---

## Conclusion
You have just built a micro-version of what major tech companies use to process billions of events. You moved data from a **Source** -> **Cleaning Layer** -> **Processing Engine** -> **Partitioned Storage**. 

Well done!
