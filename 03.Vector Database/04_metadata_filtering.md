# Vector Databases: Metadata Filtering

## Table of Contents
1. [Introduction](#introduction)
2. [Metadata Basics](#metadata-basics)
3. [Filtering Operators](#filtering-operators)
4. [Filter Combinations](#filter-combinations)
5. [Advanced Filtering](#advanced-filtering)
6. [Performance Considerations](#performance)
7. [Practical Examples](#practical-examples)
8. [Best Practices](#best-practices)

---

## Introduction

### The Problem
```
Pure similarity search without context:
Query: "best restaurants"
Results: Restaurant 1 (closed), Restaurant 2 (100 miles away), Restaurant 3 (great!)

We got relevant restaurants, but not FILTERED by what matters
```

### The Solution: Metadata Filtering
Attach metadata to vectors, filter results based on conditions.

```
Vector + Metadata:
Document: "This is a great restaurant review"
Vector: [0.2, 0.5, 0.1, ...]
Metadata: {
  "restaurant_id": 123,
  "city": "New York",
  "rating": 4.8,
  "cuisine": "Italian",
  "open": true,
  "distance_km": 5.2,
  "price_range": "$$$"
}

Search: Find similar restaurants FILTERED
→ WHERE city = "New York"
→ WHERE rating > 4.5
→ WHERE open = true
→ WHERE distance_km < 10

Result: Relevant AND contextually appropriate! ✓
```

---

## Metadata Basics

### What is Metadata?
Metadata is **contextual information** attached to each vector.

```
Vector = Semantic meaning
Metadata = Context/attributes
Combined = Complete picture
```

### Types of Metadata

#### 1. Categorical
```json
{
  "category": "technology",
  "brand": "Apple",
  "color": "red",
  "status": "active"
}

Query filters:
- category = "technology"
- color IN ["red", "blue", "green"]
- brand != "Samsung"
```

#### 2. Numerical
```json
{
  "price": 99.99,
  "rating": 4.5,
  "year": 2023,
  "quantity": 1000,
  "temperature": 25.3
}

Query filters:
- price > 50
- rating <= 4.0
- year >= 2020
- temperature BETWEEN 20 AND 30
```

#### 3. Boolean
```json
{
  "is_active": true,
  "is_featured": false,
  "is_bestseller": true
}

Query filters:
- is_active = true
- is_bestseller = true AND is_featured = false
```

#### 4. Datetime
```json
{
  "created_at": "2023-01-15T10:30:00Z",
  "updated_at": "2024-02-20T14:45:00Z",
  "expiry_date": "2025-12-31"
}

Query filters:
- created_at > "2023-01-01"
- updated_at = "2024-01-01"
```

#### 5. String/Text
```json
{
  "description": "High-quality product",
  "tags": ["electronics", "gadget", "smart"],
  "user_name": "john_doe"
}

Query filters:
- user_name = "john_doe"
- tags CONTAINS "electronics"
```

---

## Filtering Operators

### Basic Operators

#### 1. Equality
```json
// Exact match
{
  "status": "active"
}
// Returns: only "active" items
```

#### 2. Inequality
```json
// Not equal
{
  "status": {"$ne": "inactive"}
}
// Returns: everything except "inactive"
```

#### 3. Greater Than / Less Than
```json
// Numerical comparisons
{
  "price": {"$gt": 50},      // price > 50
  "rating": {"$gte": 4.0},   // rating >= 4.0
  "stock": {"$lt": 100},     // stock < 100
  "age": {"$lte": 30}        // age <= 30
}
```

#### 4. IN / NOT IN
```json
// Multiple values
{
  "color": {"$in": ["red", "blue", "green"]},
  "category": {"$nin": ["banned", "deleted"]}
}
```

#### 5. Range / Between
```json
// Between two values
{
  "price": {"$gte": 50, "$lte": 200},
  "year": {"$between": [2020, 2024]}
}
```

#### 6. String Contains
```json
// Substring matching
{
  "description": {"$contains": "premium"},
  "tags": {"$contains": "electronics"}
}
```

### Different Vendor Syntax

**Pinecone:**
```json
{
  "filter": {
    "price": {"$gt": 50},
    "category": {"$eq": "electronics"}
  }
}
```

**Weaviate:**
```graphql
{
  Get {
    Product(where: {
      operator: And
      operands: [
        {
          path: ["price"],
          operator: GreaterThan,
          valueNumber: 50
        }
      ]
    }) {
      _additional { id }
    }
  }
}
```

**FAISS (via external logic):**
```python
# FAISS doesn't support metadata filtering natively
# Use Python to filter after search
ids, distances = index.search(query, k=100)
metadata = load_metadata(ids)
filtered = [id for id in ids if metadata[id]['price'] > 50]
```

---

## Filter Combinations

### Logical Operators

#### 1. AND (All conditions must match)
```json
{
  "status": "active",
  "rating": {"$gte": 4.0},
  "category": "electronics"
}
// Returns items that are:
// - active AND
// - rating >= 4.0 AND
// - category is electronics
```

#### 2. OR (At least one condition matches)
```json
{
  "$or": [
    {"category": "electronics"},
    {"category": "gadgets"}
  ]
}
// Returns items that are:
// - category is electronics OR
// - category is gadgets
```

#### 3. NOT (Negate condition)
```json
{
  "$not": {
    "status": "inactive"
  }
}
// Returns: everything that is NOT inactive
```

#### 4. Complex Combinations
```json
{
  "$and": [
    {
      "$or": [
        {"category": "electronics"},
        {"category": "gadgets"}
      ]
    },
    {
      "rating": {"$gte": 4.0}
    },
    {
      "$not": {"is_discontinued": true}
    }
  ]
}

// Expands to:
// (category = "electronics" OR category = "gadgets") AND
// rating >= 4.0 AND
// is_discontinued != true
```

---

## Advanced Filtering

### 1. Nested Metadata
```json
{
  "user": {
    "name": "John",
    "location": {
      "city": "New York",
      "country": "USA"
    }
  }
}

// Filter nested fields
{
  "user.location.city": "New York"
}
```

### 2. Array Operations
```json
{
  "tags": ["ML", "AI", "NLP"]
}

// Filter operations
{
  "tags": {"$contains": "ML"}      // Has ML tag
}

{
  "tags": {"$size": 3}             // Exactly 3 tags
}

{
  "tags": {"$all": ["ML", "AI"]}   // Has both ML and AI
}
```

### 3. Null/Empty Handling
```json
{
  "optional_field": null,
  "empty_array": []
}

// Check for null
{
  "optional_field": {"$exists": true}
}

// Check for empty
{
  "empty_array": {"$size": 0}
}
```

### 4. Case-Insensitive Search
```json
// Filter by status (case-insensitive)
{
  "status": {"$eq": "ACTIVE", "$options": "i"}
}
// Matches: "active", "ACTIVE", "Active"
```

### 5. Regex Patterns
```json
{
  "email": {"$regex": "^.*@gmail\\.com$"}
}
// Matches emails from Gmail
```

---

## Performance Considerations

### Index Performance Impact

#### With Filtering
```
Traditional DB (SQL):
SELECT * FROM products 
WHERE category = 'electronics' AND price > 50

Traditional DB advantages:
- Indexes on SQL WHERE columns
- Query optimizer
- Proven at scale

Vector DB (filtered):
Search vectors WHERE metadata matches conditions

Performance depends on:
1. Number of matching documents
2. Filter selectivity
3. Index type on metadata
```

### Filter Selectivity
```
High Selectivity (Good):
"WHERE country = 'USA'"
Filters out 95% of data
Vector DB searches only 5% of vectors

Low Selectivity (Bad):
"WHERE created_at < '2030-01-01'"
Filters out 1% of data
Vector DB searches 99% of vectors
Defeats purpose of vector index!
```

### Optimization Strategies

#### 1. Filter Order
```
Put most selective filters first
✓ Good:  city = "NY" (5%) AND price > 50 (30%)
        → 5% of 30% = 1.5% searched
✗ Bad:   price > 50 (30%) AND city = "NY" (5%)
        → 30% of 5% = 1.5% searched (same, but less intuitive)
```

#### 2. Pre-filtering vs Post-filtering
```
Pre-filtering (Recommended):
Search → Apply filter → Return results
Fast: Only searches filtered subset

Post-filtering (Fallback):
Search → Get 1000 results → Filter → Return filtered
Slow: Searches everything, filters after
```

#### 3. Denormalization
```
Instead of joins:
Vector DB doesn't support joins well

Use denormalization:
{
  "document_id": 123,
  "content": "...",
  "author_name": "John",         // Denormalized from users table
  "author_id": 456,
  "category_name": "technology"  // Denormalized from categories
}

Downside: Data redundancy
Upside: Fast filtering without joins
```

---

## Practical Examples

### Example 1: E-commerce Product Search
```python
from pinecone import Index

index = Index("products")

# Search for similar products with filters
query_vector = get_embedding("comfortable shoes")
results = index.query(
    vector=query_vector,
    top_k=10,
    filter={
        "category": {"$eq": "shoes"},
        "price": {"$lte": 150},
        "stock": {"$gt": 0},
        "rating": {"$gte": 4.0}
    }
)

# Results: Similar shoes that are:
# - Under $150
# - In stock
# - Rated 4.0+
```

### Example 2: Document Retrieval (RAG)
```python
# RAG context retrieval with document source filtering
query = "How do I use RAG?"
query_vec = embed(query)

results = index.query(
    vector=query_vec,
    top_k=5,
    filter={
        "$and": [
            {"source": {"$in": ["documentation", "guides"]}},
            {"version": {"$gte": "2.0"}},
            {"language": "english"},
            {"is_published": True}
        ]
    }
)

# Get most relevant docs from reliable sources
```

### Example 3: Time-based Filtering
```python
from datetime import datetime, timedelta

# Recent articles only
cutoff_date = (datetime.now() - timedelta(days=30)).isoformat()

results = index.query(
    vector=query_embedding,
    top_k=10,
    filter={
        "published_date": {"$gte": cutoff_date},
        "category": "news"
    }
)

# Get relevant recent news only
```

### Example 4: Multi-user Filtering
```python
# Get similar items, but only ones user has access to
results = index.query(
    vector=query_embedding,
    top_k=10,
    filter={
        "$or": [
            {"visibility": "public"},
            {"owner_id": user_id},
            {"shared_with": {"$contains": user_id}}
        ]
    }
)

# Respects privacy: only show items user can see
```

### Example 5: Complex Business Logic
```python
# Find similar products:
# - In stock
# - Not discontinued
# - Within budget
# - From trusted sellers
# - Recent enough for trends
# - High enough rating

results = index.query(
    vector=embedding,
    top_k=10,
    filter={
        "$and": [
            {"stock_count": {"$gt": 0}},
            {"is_discontinued": False},
            {"price": {"$lte": max_budget}},
            {"seller_rating": {"$gte": 4.5}},
            {"days_since_updated": {"$lte": 90}},
            {"customer_rating": {"$gte": 4.0}}
        ]
    }
)
```

---

## Best Practices

### 1. Plan Metadata Schema
```python
# Before creating vectors, design metadata
metadata_schema = {
    "required": ["id", "category", "created_at"],
    "optional": ["description", "tags", "owner_id"],
    "indexed": ["category", "price", "created_at"],  # Important!
    "not_indexed": ["raw_text", "large_content"]
}

# Indexed fields → faster filtering
# Non-indexed → slower filtering
```

### 2. Index Key Filtering Fields
```python
# Good: Index frequently filtered fields
index_config = {
    "metadata_indexes": {
        "category": "HASH",      # Exact match
        "price": "RANGE",        # Comparisons
        "created_at": "RANGE"    # Date ranges
    }
}

# Unindexed fields slower for filtering
```

### 3. Use Selective Filters
```python
# Bad: Too permissive
filter = {"created_at": {"$lt": "2099-01-01"}}  # Matches everything!

# Good: Specific conditions
filter = {
    "category": "electronics",
    "price": {"$between": [50, 500]},
    "is_active": True
}
```

### 4. Denormalize for Speed
```python
# Instead of:
{
  "user_id": 123      # Need to look up user table
}

# Use:
{
  "user_id": 123,
  "user_name": "John",      # Denormalized
  "user_tier": "premium"    # Denormalized
}

# Faster filtering, no joins needed
```

### 5. Monitor Filter Performance
```python
# Track filter effectiveness
metrics = {
    "query": "similar products",
    "total_vectors_searched": 1000000,
    "after_filter": 50,
    "filter_selectivity": 50 / 1000000,  # 0.005% - good!
    "query_time_ms": 45
}

# If selectivity low, reconsider filter strategy
```

### 6. Handle Missing Values
```python
# Some documents might not have all metadata

# Option 1: Provide defaults
metadata = {
    "category": item.get("category", "uncategorized"),
    "price": item.get("price", 0),
    "is_active": item.get("is_active", True)
}

# Option 2: Don't filter on missing fields
filter = {
    "price": {"$gte": 50}  # Won't match items without price
}

# Option 3: Explicit null handling
filter = {
    "$or": [
        {"discount": {"$gte": 0.1}},
        {"discount": {"$exists": False}}  # Include if discount not set
    ]
}
```

---

## Key Takeaways

1. **Metadata** provides context to vector search
2. **Filtering** narrows results to relevant subset
3. **AND** combines conditions, **OR** provides alternatives
4. **Selectivity matters**: Filter what actually reduces result set
5. **Index metadata fields** that you filter frequently
6. **Denormalize** to avoid joins
7. **Monitor** filter effectiveness in production

---

## Next Steps
- Learn about **Hybrid Search** (keyword + vector)
- Explore practical implementations
- Build search systems with complex filters
