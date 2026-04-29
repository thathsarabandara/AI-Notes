# Data Cleaning and Validation - Complete Guide

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)
4. [Real-World Examples](#real-world-examples)

---

## Beginner Level

### What is Data Cleaning?

Data cleaning is the process of detecting and fixing errors, inconsistencies, and anomalies in your data. It's often the most time-consuming part of data engineering (typically 60-80% of pipeline time).

**Common Issues:**
- Missing values
- Duplicate records
- Incorrect data types
- Outliers/anomalies
- Inconsistent formatting
- Whitespace and special characters

### Simple Cleaning Examples

```python
import pandas as pd
import numpy as np

# Example Dataset
df = pd.DataFrame({
    'id': [1, 2, 2, 4, None],
    'name': ['John ', '  Jane', 'Bob', 'Alice  ', ''],
    'age': [25, 30, '35', 40, 45],
    'email': ['john@example.com', 'jane@example', 'bob@test.com', 'alice@example.com', None],
    'salary': [50000, 60000, -5000, 90000, 120000]
})

# 1. Handle Missing Values
print("Missing values:\n", df.isnull().sum())

# Simple approach: Remove rows with missing values
df_clean = df.dropna()

# Alternative: Fill with default values
df['age'] = df['age'].fillna(df['age'].mean())
df['email'] = df['email'].fillna('unknown@example.com')

# 2. Remove Duplicates
df_clean = df.drop_duplicates(subset=['id'])

# 3. Fix Data Types
df['age'] = pd.to_numeric(df['age'], errors='coerce')
df['salary'] = pd.to_numeric(df['salary'], errors='coerce')

# 4. Clean Text Fields
df['name'] = df['name'].str.strip()  # Remove leading/trailing spaces
df['name'] = df['name'].str.lower()  # Convert to lowercase

# 5. Remove Outliers (salary < 0)
df = df[df['salary'] > 0]

print("\nCleaned data:\n", df)
```

### Data Validation Basics

```python
def validate_email(email):
    """Simple email validation"""
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def validate_age(age):
    """Validate age is reasonable"""
    try:
        age = int(age)
        return 0 <= age <= 150
    except ValueError:
        return False

def validate_salary(salary):
    """Validate salary is positive"""
    try:
        salary = float(salary)
        return salary > 0
    except ValueError:
        return False

# Usage
data = [
    {'name': 'John', 'email': 'john@example.com', 'age': 25, 'salary': 50000},
    {'name': 'Jane', 'email': 'invalid-email', 'age': 30, 'salary': 60000},
    {'name': 'Bob', 'email': 'bob@test.com', 'age': 200, 'salary': -5000},
]

for record in data:
    if validate_email(record['email']):
        print(f"✓ {record['name']}: Valid email")
    else:
        print(f"✗ {record['name']}: Invalid email")
```

---

## Intermediate Level

### 1. **Comprehensive Data Cleaning Pipeline**

```python
import pandas as pd
import numpy as np
from datetime import datetime

class DataCleaningPipeline:
    """Comprehensive data cleaning pipeline"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.original_df = df.copy()
        self.cleaning_log = []
    
    def log_action(self, action, affected_rows):
        """Log cleaning actions"""
        self.cleaning_log.append({
            'timestamp': datetime.now(),
            'action': action,
            'affected_rows': affected_rows
        })
    
    def handle_missing_values(self, strategy='drop', threshold=0.5):
        """
        Handle missing values
        strategy: 'drop', 'mean', 'median', 'forward_fill', 'backward_fill'
        threshold: remove columns with missing % > threshold
        """
        # Remove columns with too many missing values
        missing_percent = self.df.isnull().sum() / len(self.df)
        cols_to_drop = missing_percent[missing_percent > threshold].index
        
        if len(cols_to_drop) > 0:
            self.df.drop(columns=cols_to_drop, inplace=True)
            self.log_action(f'Dropped columns with >{threshold*100}% missing', len(cols_to_drop))
        
        # Handle remaining missing values
        if strategy == 'drop':
            before = len(self.df)
            self.df.dropna(inplace=True)
            self.log_action('Dropped rows with missing values', before - len(self.df))
        
        elif strategy == 'mean':
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            self.df[numeric_cols] = self.df[numeric_cols].fillna(self.df[numeric_cols].mean())
            self.log_action('Filled numeric columns with mean', len(numeric_cols))
        
        elif strategy == 'forward_fill':
            self.df.fillna(method='ffill', inplace=True)
            self.log_action('Forward filled missing values', self.df.isnull().sum().sum())
        
        return self
    
    def remove_duplicates(self, subset=None, keep='first'):
        """Remove duplicate rows"""
        before = len(self.df)
        self.df.drop_duplicates(subset=subset, keep=keep, inplace=True)
        removed = before - len(self.df)
        self.log_action(f'Removed {removed} duplicate rows', removed)
        return self
    
    def fix_data_types(self, type_mapping):
        """
        Convert columns to specified types
        type_mapping: {'column_name': 'int', 'column_name': 'float', ...}
        """
        for col, dtype in type_mapping.items():
            if col in self.df.columns:
                try:
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                    if dtype == 'int':
                        self.df[col] = self.df[col].astype('Int64')  # nullable int
                    elif dtype == 'float':
                        self.df[col] = self.df[col].astype('float64')
                    self.log_action(f'Converted {col} to {dtype}', 1)
                except Exception as e:
                    print(f"Error converting {col}: {e}")
        
        return self
    
    def clean_text(self, columns):
        """Clean text columns"""
        for col in columns:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str)
                self.df[col] = self.df[col].str.strip()  # Remove whitespace
                self.df[col] = self.df[col].str.lower()  # Lowercase
                self.df[col] = self.df[col].replace('nan', np.nan)  # Replace 'nan' string
                self.log_action(f'Cleaned text column {col}', 1)
        
        return self
    
    def remove_outliers(self, column, method='iqr', threshold=1.5):
        """
        Remove outliers
        method: 'iqr' (Interquartile Range) or 'zscore'
        """
        if column not in self.df.columns:
            return self
        
        before = len(self.df)
        
        if method == 'iqr':
            Q1 = self.df[column].quantile(0.25)
            Q3 = self.df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            self.df = self.df[(self.df[column] >= lower_bound) & (self.df[column] <= upper_bound)]
        
        elif method == 'zscore':
            from scipy import stats
            z_scores = np.abs(stats.zscore(self.df[column].dropna()))
            self.df = self.df[z_scores < threshold]
        
        removed = before - len(self.df)
        self.log_action(f'Removed {removed} outliers from {column}', removed)
        return self
    
    def standardize_values(self, mapping_dict):
        """Standardize categorical values"""
        for col, mapping in mapping_dict.items():
            if col in self.df.columns:
                self.df[col] = self.df[col].map(mapping).fillna(self.df[col])
                self.log_action(f'Standardized {col} values', 1)
        
        return self
    
    def get_cleaned_data(self):
        """Return cleaned dataframe"""
        return self.df
    
    def get_report(self):
        """Generate cleaning report"""
        report = {
            'original_rows': len(self.original_df),
            'cleaned_rows': len(self.df),
            'rows_removed': len(self.original_df) - len(self.df),
            'original_columns': len(self.original_df.columns),
            'cleaned_columns': len(self.df.columns),
            'columns_removed': len(self.original_df.columns) - len(self.df.columns),
            'cleaning_log': self.cleaning_log
        }
        return report

# Usage
df = pd.DataFrame({
    'id': [1, 2, 2, 4, None, 6],
    'name': ['John ', ' Jane', 'Bob', 'Alice', 'Charlie', 'David'],
    'age': [25, 30, '35', 40, 200, 28],
    'salary': [50000, 60000, -5000, 90000, 120000, 55000],
    'department': ['IT', 'HR', 'IT', 'Sales', 'IT', 'HR']
})

cleaner = DataCleaningPipeline(df)
clean_df = (cleaner
    .handle_missing_values(strategy='drop')
    .remove_duplicates()
    .fix_data_types({'age': 'int', 'salary': 'float'})
    .clean_text(['name', 'department'])
    .remove_outliers('age', method='iqr')
    .remove_outliers('salary', method='iqr')
    .get_cleaned_data()
)

print(cleaner.get_report())
```

### 2. **Advanced Validation Framework**

```python
from abc import ABC, abstractmethod
from typing import Any, List, Tuple

class Validator(ABC):
    """Abstract base validator"""
    
    @abstractmethod
    def validate(self, value: Any) -> Tuple[bool, str]:
        """
        Validate value
        Returns: (is_valid, error_message)
        """
        pass

class RangeValidator(Validator):
    def __init__(self, min_val=None, max_val=None):
        self.min_val = min_val
        self.max_val = max_val
    
    def validate(self, value):
        try:
            num = float(value)
            if self.min_val is not None and num < self.min_val:
                return False, f"Value {num} is less than minimum {self.min_val}"
            if self.max_val is not None and num > self.max_val:
                return False, f"Value {num} is greater than maximum {self.max_val}"
            return True, ""
        except ValueError:
            return False, f"Value '{value}' is not a number"

class EmailValidator(Validator):
    def validate(self, value):
        import re
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if re.match(pattern, str(value)):
            return True, ""
        return False, f"Invalid email format: {value}"

class RegexValidator(Validator):
    def __init__(self, pattern):
        self.pattern = pattern
    
    def validate(self, value):
        import re
        if re.match(self.pattern, str(value)):
            return True, ""
        return False, f"Value '{value}' doesn't match pattern {self.pattern}"

class SchemaValidator:
    """Validate records against schema"""
    
    def __init__(self):
        self.schema = {}
    
    def add_field(self, field_name, validators, required=True):
        """Add field validation rules"""
        self.schema[field_name] = {
            'validators': validators,
            'required': required
        }
    
    def validate_record(self, record):
        """Validate entire record"""
        errors = []
        
        for field_name, rules in self.schema.items():
            if field_name not in record:
                if rules['required']:
                    errors.append(f"Required field missing: {field_name}")
                continue
            
            value = record[field_name]
            for validator in rules['validators']:
                is_valid, error = validator.validate(value)
                if not is_valid:
                    errors.append(f"{field_name}: {error}")
        
        return len(errors) == 0, errors

# Usage
validator = SchemaValidator()
validator.add_field('age', [RangeValidator(0, 150)], required=True)
validator.add_field('email', [EmailValidator()], required=True)
validator.add_field('phone', [RegexValidator(r'^\d{10}$')], required=False)

record = {'age': 25, 'email': 'john@example.com', 'phone': '1234567890'}
is_valid, errors = validator.validate_record(record)
print(f"Valid: {is_valid}, Errors: {errors}")
```

### 3. **Data Quality Metrics**

```python
class DataQualityMetrics:
    """Calculate and track data quality"""
    
    def __init__(self, df):
        self.df = df
        self.metrics = {}
    
    def completeness(self):
        """Percentage of non-null values"""
        return (1 - self.df.isnull().sum() / len(self.df)) * 100
    
    def uniqueness(self, column):
        """Percentage of unique values"""
        return (self.df[column].nunique() / len(self.df)) * 100
    
    def validity(self, column, valid_values):
        """Percentage of valid values"""
        valid_count = self.df[column].isin(valid_values).sum()
        return (valid_count / len(self.df)) * 100
    
    def consistency(self, column, format_check_func):
        """Percentage of values matching format"""
        valid_count = self.df[column].apply(format_check_func).sum()
        return (valid_count / len(self.df)) * 100
    
    def generate_report(self):
        """Generate quality report"""
        report = {
            'total_rows': len(self.df),
            'total_columns': len(self.df.columns),
            'completeness': self.completeness().to_dict(),
            'memory_usage': self.df.memory_usage(deep=True).sum() / 1024**2
        }
        return report

# Usage
df = pd.DataFrame({
    'id': [1, 2, 3, None, 5],
    'email': ['john@example.com', 'jane@example.com', None, 'bob@test', 'alice@example.com']
})

quality = DataQualityMetrics(df)
print(quality.generate_report())
```

---

## Advanced Level

### 1. **Automated Data Profiling**

```python
import pandas as pd
import numpy as np
from typing import Dict, Any

class DataProfiler:
    """Automatically profile dataset characteristics"""
    
    def __init__(self, df):
        self.df = df
        self.profile = {}
    
    def profile_column(self, column):
        """Generate profile for single column"""
        col_data = self.df[column]
        dtype = col_data.dtype
        
        profile = {
            'name': column,
            'type': str(dtype),
            'null_count': col_data.isnull().sum(),
            'null_percent': (col_data.isnull().sum() / len(col_data)) * 100,
            'unique_count': col_data.nunique(),
            'unique_percent': (col_data.nunique() / len(col_data)) * 100
        }
        
        if np.issubdtype(dtype, np.number):
            profile.update({
                'mean': col_data.mean(),
                'median': col_data.median(),
                'std': col_data.std(),
                'min': col_data.min(),
                'max': col_data.max(),
                'q25': col_data.quantile(0.25),
                'q75': col_data.quantile(0.75)
            })
        
        if col_data.dtype == 'object':
            profile.update({
                'most_common': col_data.value_counts().head(1).to_dict(),
                'avg_length': col_data.astype(str).str.len().mean()
            })
        
        return profile
    
    def generate_profile(self):
        """Profile entire dataset"""
        self.profile = {
            'dataset_size': len(self.df),
            'columns': len(self.df.columns),
            'memory_mb': self.df.memory_usage(deep=True).sum() / 1024**2,
            'column_profiles': {}
        }
        
        for column in self.df.columns:
            self.profile['column_profiles'][column] = self.profile_column(column)
        
        return self.profile
    
    def detect_issues(self):
        """Detect potential data quality issues"""
        issues = []
        
        for col, profile in self.profile['column_profiles'].items():
            if profile['null_percent'] > 50:
                issues.append(f"Column '{col}' has >50% missing values")
            
            if np.issubdtype(profile['type'], np.number):
                if profile['std'] == 0:
                    issues.append(f"Column '{col}' has zero variance")
            
            if profile['unique_percent'] < 1:
                issues.append(f"Column '{col}' has very low cardinality")
        
        return issues

# Usage
df = pd.DataFrame({
    'id': range(1, 101),
    'value': np.random.randn(100),
    'category': np.random.choice(['A', 'B', 'C'], 100),
    'sparse_col': [1 if i < 5 else None for i in range(100)]
})

profiler = DataProfiler(df)
profile = profiler.generate_profile()
issues = profiler.detect_issues()

print(f"Issues found: {issues}")
```

### 2. **Machine Learning-Based Anomaly Detection**

```python
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

class AnomalyDetector:
    """Detect anomalies using ML"""
    
    def __init__(self, contamination=0.05):
        self.contamination = contamination
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.scaler = StandardScaler()
    
    def detect_numeric_anomalies(self, df, columns):
        """Detect anomalies in numeric columns"""
        X = df[columns].copy()
        X_scaled = self.scaler.fit_transform(X)
        
        predictions = self.model.fit_predict(X_scaled)
        anomaly_mask = predictions == -1
        
        return df[anomaly_mask]
    
    def detect_multivariate_anomalies(self, df, columns):
        """Detect anomalies considering multiple variables together"""
        X = df[columns].copy().dropna()
        X_scaled = self.scaler.fit_transform(X)
        
        predictions = self.model.fit_predict(X_scaled)
        
        anomaly_indices = X.index[predictions == -1]
        return df.loc[anomaly_indices]

# Usage
df = pd.DataFrame({
    'feature1': np.random.randn(1000),
    'feature2': np.random.randn(1000),
    'feature3': np.random.randn(1000)
})

# Add some anomalies
df.loc[10:15, 'feature1'] = 100

detector = AnomalyDetector(contamination=0.01)
anomalies = detector.detect_numeric_anomalies(df, ['feature1', 'feature2', 'feature3'])
print(f"Found {len(anomalies)} anomalies")
```

### 3. **Data Lineage and Audit Trails**

```python
from datetime import datetime
import json

class DataLineage:
    """Track data transformations and lineage"""
    
    def __init__(self):
        self.lineage = []
    
    def record_transformation(self, operation, input_rows, output_rows, details=None):
        """Record a data transformation"""
        record = {
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'input_rows': input_rows,
            'output_rows': output_rows,
            'rows_affected': input_rows - output_rows,
            'details': details or {}
        }
        self.lineage.append(record)
    
    def get_lineage_report(self):
        """Generate lineage report"""
        report = {
            'total_operations': len(self.lineage),
            'total_rows_removed': sum(r['rows_affected'] for r in self.lineage),
            'operations': self.lineage
        }
        return report
    
    def export_lineage(self, filepath):
        """Export lineage to JSON"""
        with open(filepath, 'w') as f:
            json.dump(self.get_lineage_report(), f, indent=2)

class AuditedCleaner:
    """Data cleaner with audit trail"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.lineage = DataLineage()
    
    def remove_duplicates(self):
        before = len(self.df)
        self.df.drop_duplicates(inplace=True)
        after = len(self.df)
        self.lineage.record_transformation('remove_duplicates', before, after)
        return self
    
    def remove_nulls(self):
        before = len(self.df)
        self.df.dropna(inplace=True)
        after = len(self.df)
        self.lineage.record_transformation('remove_nulls', before, after)
        return self
    
    def get_report(self):
        return self.lineage.get_lineage_report()

# Usage
df = pd.DataFrame({'a': [1, 1, 2, None, 3]})
cleaner = AuditedCleaner(df)
clean_df = (cleaner
    .remove_duplicates()
    .remove_nulls()
)

print(cleaner.get_report())
```

---

## Real-World Examples

### Example 1: E-commerce Customer Data

```python
def clean_ecommerce_data(df):
    """Clean customer data for e-commerce"""
    
    cleaner = DataCleaningPipeline(df)
    
    clean_df = (cleaner
        .handle_missing_values(strategy='drop', threshold=0.7)
        .remove_duplicates(subset=['email'])
        .fix_data_types({
            'age': 'int',
            'purchase_amount': 'float',
            'account_created': 'datetime'
        })
        .clean_text(['name', 'city', 'country'])
        .remove_outliers('age', method='iqr')
        .remove_outliers('purchase_amount', method='iqr')
        .get_cleaned_data()
    )
    
    return clean_df, cleaner.get_report()
```

### Example 2: Medical Dataset

```python
def clean_medical_data(df):
    """Clean medical records with special considerations"""
    
    # Handle sensitive info
    df['patient_id'] = df['patient_id'].astype(str)  # Keep as string for anonymization
    
    # Validate medical values
    validator = SchemaValidator()
    validator.add_field('blood_pressure_systolic', [RangeValidator(60, 200)])
    validator.add_field('blood_pressure_diastolic', [RangeValidator(40, 130)])
    validator.add_field('temperature', [RangeValidator(95, 106)])
    
    # Validate each record
    valid_records = []
    for idx, row in df.iterrows():
        is_valid, _ = validator.validate_record(row.to_dict())
        if is_valid:
            valid_records.append(row)
    
    return pd.DataFrame(valid_records)
```

---

## Key Takeaways

✅ **Best Practices:**
1. Start with data profiling
2. Document all transformations
3. Validate against business rules
4. Handle edge cases explicitly
5. Track data lineage
6. Monitor data quality metrics
7. Test cleaning logic thoroughly

✅ **Common Pitfalls:**
- ❌ Removing too much data without understanding it
- ❌ Not validating domain-specific rules
- ❌ Losing data lineage information
- ❌ Inconsistent handling of missing values
- ❌ No quality metrics
- ❌ Not handling data type conversions correctly

---

## Next Steps

Move on to [03_Real_Time_vs_Batch_Processing.md](03_Real_Time_vs_Batch_Processing.md) to learn about processing strategies.
