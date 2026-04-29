# Data Storage Strategies - Complete Guide

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)
4. [Real-World Examples](#real-world-examples)

---

## Beginner Level

### Where Should Data Live?

Data storage is the "home" for your data. Depending on what you need to do with the data (read it fast, store a lot of it cheaply, or search through it), you choose different storage strategies.

### 1. Relational Databases (SQL)
Structured data in tables with rows and columns.
- **Best for:** Transactional data, strict schemas, complex relationships.
- **Examples:** PostgreSQL, MySQL, SQLite.
- **Pros:** ACID compliance, powerful query language.
- **Cons:** Harder to scale horizontally, schema changes can be slow.

### 2. NoSQL Databases
Flexible data storage for unstructured or semi-structured data.
- **Best for:** Rapid development, varying data formats, high-scale.
- **Examples:** MongoDB (Document), Cassandra (Column-family), Redis (Key-Value).
- **Pros:** Flexible schema, high scalability.
- **Cons:** Usually lacks full ACID compliance, limited query capabilities compared to SQL.

### 3. File Formats for Data Engineering
| Format | Type | Pros | Cons |
|--------|------|------|------|
| **CSV** | Text | Human readable, universal | Slow, no schema, large file size |
| **JSON** | Text | Flexible, widely used in APIs | Large size, slow for big data |
| **Parquet** | Columnar | Highly compressed, fast reads | Not human readable, write-heavy |
| **Avro** | Row-based | Great for streaming, schema evolution | Binary format, requires schema |

### Simple Storage Example (Python)

```python
import pandas as pd
import sqlite3
import json

# 1. Saving to CSV (Simple)
df = pd.DataFrame({'id': [1, 2], 'name': ['Alice', 'Bob']})
df.to_csv('data.csv', index=False)

# 2. Saving to JSON
with open('data.json', 'w') as f:
    json.dump(df.to_dict(orient='records'), f)

# 3. Saving to SQL (Relational)
conn = sqlite3.connect('example.db')
df.to_sql('users', conn, if_exists='replace', index=False)
conn.close()

# 4. Saving to Parquet (Efficient)
df.to_parquet('data.parquet')
```

---

## Intermediate Level

### 1. Data Lake vs. Data Warehouse vs. Lakehouse

| Feature | Data Lake | Data Warehouse | Data Lakehouse |
|---------|-----------|----------------|----------------|
| **Data Type** | Raw (Structured + Unstructured) | Processed (Structured) | Both |
| **Schema** | Schema-on-Read | Schema-on-Write | Both |
| **Cost** | Low (Object Storage) | High (Compute + Storage) | Medium-Low |
| **Use Case** | Data Science, Big Data | Business Intelligence | Modern AI/ML Pipelines |
| **Example** | AWS S3, Azure Data Lake | Snowflake, BigQuery | Databricks, Apache Iceberg |

### 2. Partitioning and Indexing

To make large datasets searchable, we use **Partitioning** (splitting files into folders) and **Indexing** (pointers to data).

**Example: Partitioning by Date**
```
/data/sales/year=2023/month=10/day=01/data.parquet
/data/sales/year=2023/month=10/day=02/data.parquet
```
*Querying for Oct 1st only reads one folder instead of the whole dataset.*

### 3. Schema Evolution
Handling changes in data structure over time.
- **Backward Compatible:** New code can read old data.
- **Forward Compatible:** Old code can read new data.
- **Full:** Both.

```python
# Example of handling schema evolution in code
def read_user_data(record):
    """Handle missing 'email' field in older records"""
    return {
        'id': record['id'],
        'name': record['name'],
        'email': record.get('email', 'N/A')  # Default for old schema
    }
```

---

## Advanced Level

### 1. Vector Databases for AI
In the AI era, we need to store **Embeddings** (numerical representations of data).
- **Best for:** Semantic search, Recommendation systems, RAG (Retrieval-Augmented Generation).
- **Examples:** Pinecone, Milvus, Weaviate, pgvector.

```python
# Conceptual Vector Storage (using pgvector logic)
# INSERT INTO items (embedding) VALUES ('[0.1, 0.2, 0.3...]');
# SELECT * FROM items ORDER BY embedding <=> '[target_vector]' LIMIT 5;
```

### 2. Modern Table Formats (Iceberg, Delta Lake)
These bring ACID transactions to Data Lakes (S3/GCS).
- **Time Travel:** Query data as it existed at a specific point in time.
- **Compaction:** Automatically merge small files into larger ones.
- **Schema Enforcement:** Prevents bad data from entering the lake.

### 3. Cold vs. Hot Storage (Tiering)
- **Hot Storage:** High performance, high cost (Redis, SSDs). Used for active users.
- **Warm Storage:** Medium performance (Standard S3). Used for monthly reports.
- **Cold Storage:** Low performance, very low cost (S3 Glacier). Used for compliance/backups.

---

## Real-World Examples

### Example 1: E-Commerce Product Catalog
- **Product Details:** MongoDB (NoSQL) for flexible attributes (color, size, specs).
- **Orders/Transactions:** PostgreSQL (SQL) for financial accuracy.
- **Search:** Elasticsearch or Pinecone for finding products.
- **Historical Analytics:** BigQuery (Data Warehouse) for sales trends.

### Example 2: AI-Powered Image Search
1. **Raw Images:** AWS S3 (Data Lake).
2. **Metadata (tags, owner):** PostgreSQL.
3. **Image Embeddings:** Pinecone (Vector DB).
4. **Processing:** Spark/Flink reading from S3 and writing to Pinecone.

---

## Key Takeaways

✅ **Storage Best Practices:**
1. **Right Tool for the Job:** Don't use a NoSQL DB for complex financial joins.
2. **Compress Your Data:** Use Parquet for analytical workloads to save 80%+ space.
3. **Partition Strategically:** Partition by the field most commonly used in filters (usually date).
4. **Monitor Costs:** Large data lakes can become "Data Swamps" if not organized.
5. **Security First:** Encrypt data at rest and in transit.

✅ **Common Pitfalls:**
- ❌ Storing everything in a single massive CSV file.
- ❌ Using SQL for high-frequency streaming data (can bottleneck).
- ❌ Forgetting to index frequently queried columns.
- ❌ Not having a backup/disaster recovery plan.

---

## Next Steps

Congratulations! You've covered the core pillars of Data Engineering for AI. Now it's time to put it all together in the [05_Mini_Project_Data_Engineering.md](05_Mini_Project_Data_Engineering.md).
