# 02. Benchmarking Outputs - Complete Guide

## Table of Contents
1. [Benchmarking Fundamentals](#fundamentals)
2. [Creating Test Datasets](#creating-test-datasets)
3. [Running Benchmarks](#running-benchmarks)
4. [Comparing Model Performance](#comparing-model-performance)
5. [Tracking Improvements](#tracking-improvements)
6. [Scalable Benchmarking](#scalable-benchmarking)
7. [Real-World Benchmarking](#real-world-benchmarking)

---

## Fundamentals

### What is Benchmarking?

Benchmarking is the **systematic process of measuring and comparing LLM performance** across:
- ✅ Different models
- ✅ Different prompts
- ✅ Different parameters
- ✅ Different versions over time

### The Benchmarking Pipeline

```
Raw Data → Test Cases → Run Inference → Collect Outputs → Calculate Metrics → Compare → Report
```

**Each step requires attention:**

1. **Raw Data**: Source material for test cases
2. **Test Cases**: Structured input-output pairs
3. **Inference**: Run each test through model
4. **Outputs**: Collect all responses
5. **Metrics**: Calculate scores
6. **Compare**: Rank and analyze
7. **Report**: Document findings

### Why Benchmarks Matter

**Without benchmarks:**
```
❌ "Model X is better" (opinion)
❌ Can't track progress over time
❌ No baseline for comparison
❌ Can't justify model selection
```

**With benchmarks:**
```
✅ "Model X scores 92.3% vs Model Y's 88.1%" (data-driven)
✅ "Improvement: +3.2% from v1.0 to v2.0"
✅ "Model X cost $100/M tokens, Model Y cost $50/M tokens"
✅ "ROI: 15% performance gain worth 2x cost increase"
```

---

## Creating Test Datasets

### Types of Test Datasets

| Type | Size | Time | Best For |
|------|------|------|----------|
| **Sanity Check** | 5-10 | 5 min | Quick validation |
| **Development** | 50-100 | 30 min | Iteration |
| **Validation** | 100-500 | 2-4 hours | Final testing |
| **Production** | 500-5000+ | Hours/days | Real-world performance |
| **Regression** | 20-50 | 10 min | Catch regressions |

### Dataset Creation Methods

#### Method 1: Manual Curation

**Best for**: High-quality, domain-specific tests

```python
def create_qa_dataset() -> list[dict]:
    """Manually curated Q&A test cases"""
    return [
        {
            "id": "qa_001",
            "question": "What is the capital of France?",
            "reference_answer": "Paris",
            "category": "geography"
        },
        {
            "id": "qa_002",
            "question": "Explain quantum computing",
            "reference_answer": "Quantum computing uses qubits that can be 0, 1, or both simultaneously...",
            "category": "technology"
        },
        # ... more cases
    ]
```

**Advantages:**
- ✅ High quality
- ✅ Domain expertise
- ✅ Coverage control

**Disadvantages:**
- ❌ Time-consuming
- ❌ Doesn't scale
- ❌ Subjective

---

#### Method 2: Stratified Sampling

**Best for**: Representative test sets from existing data

```python
import pandas as pd
from sklearn.model_selection import train_test_split

def create_stratified_dataset(
    all_data: list[dict],
    test_size: float = 0.2,
    stratify_column: str = "category"
) -> list[dict]:
    """
    Create balanced test set across categories
    """
    df = pd.DataFrame(all_data)
    
    # Split ensuring category distribution
    train, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df[stratify_column],
        random_state=42
    )
    
    return test.to_dict('records')

# Usage
all_data = [
    {"text": "...", "category": "sports"},
    {"text": "...", "category": "politics"},
    # ... distribution across categories
]

test_set = create_stratified_dataset(all_data, test_size=0.2)
```

**Advantages:**
- ✅ Balanced representation
- ✅ Reproducible (with seed)
- ✅ Scalable

---

#### Method 3: Synthetic Generation

**Best for**: Edge cases and scale

```python
from typing import List

def generate_synthetic_qa_pairs(
    topics: List[str],
    num_per_topic: int = 10
) -> List[dict]:
    """Generate synthetic Q&A using templates"""
    
    templates = [
        "What is {topic}?",
        "Explain {topic}",
        "How does {topic} work?",
        "Why is {topic} important?",
        "Compare {topic} to alternatives"
    ]
    
    cases = []
    for topic in topics:
        for template in templates:
            question = template.format(topic=topic)
            cases.append({
                "id": f"synthetic_{len(cases):04d}",
                "question": question,
                "topic": topic,
                "synthetic": True
            })
    
    return cases[:num_per_topic * len(topics)]

# Usage
topics = ["Machine Learning", "Blockchain", "Quantum Computing"]
test_cases = generate_synthetic_qa_pairs(topics, num_per_topic=5)
```

**Advantages:**
- ✅ Unlimited scale
- ✅ Control edge cases
- ✅ Reproducible

---

#### Method 4: Adversarial Examples

**Best for**: Stress testing

```python
def create_adversarial_examples(base_examples: list[dict]) -> list[dict]:
    """Create challenging variations"""
    adversarial = []
    
    for example in base_examples:
        # Typo variation
        adversarial.append({
            **example,
            "question": example["question"].replace("a", "@"),
            "adversary_type": "typo"
        })
        
        # Negation
        adversarial.append({
            **example,
            "question": "NOT: " + example["question"],
            "adversary_type": "negation"
        })
        
        # Contextual variation
        adversarial.append({
            **example,
            "question": example["question"] + " (from 2020 perspective)",
            "adversary_type": "context_shift"
        })
    
    return adversarial

# Usage
base = [{"question": "What is AI?", "answer": "..."}]
adversarial = create_adversarial_examples(base)
```

---

### Dataset Validation

```python
def validate_dataset(dataset: list[dict]) -> dict:
    """Check dataset quality"""
    
    checks = {
        "total_cases": len(dataset),
        "missing_questions": sum(1 for d in dataset if not d.get("question")),
        "missing_answers": sum(1 for d in dataset if not d.get("reference_answer")),
        "duplicate_questions": len(dataset) - len(set(d["question"] for d in dataset)),
        "empty_strings": sum(
            1 for d in dataset 
            if d.get("question", "").strip() == ""
        ),
        "avg_question_length": sum(
            len(d.get("question", "")) for d in dataset
        ) / len(dataset) if dataset else 0
    }
    
    # Flag issues
    issues = []
    if checks["missing_questions"] > 0:
        issues.append(f"⚠️ {checks['missing_questions']} missing questions")
    if checks["duplicate_questions"] > 0:
        issues.append(f"⚠️ {checks['duplicate_questions']} duplicates")
    
    return {**checks, "issues": issues}

# Usage
validation = validate_dataset(test_dataset)
print(f"✅ Dataset valid" if not validation["issues"] else f"❌ Issues: {validation['issues']}")
```

---

## Running Benchmarks

### 1. Basic Benchmark Runner

```python
import time
from typing import Callable, List, Dict
from datetime import datetime

class BenchmarkRunner:
    def __init__(self, model_name: str, model_func: Callable):
        self.model_name = model_name
        self.model_func = model_func
        self.results = []
    
    def run(self, test_cases: List[dict], batch_size: int = 10) -> List[dict]:
        """
        Run benchmark on test cases
        
        Args:
            test_cases: List of test cases with 'input' or 'question'
            batch_size: Process N cases at a time
        """
        self.results = []
        total = len(test_cases)
        
        print(f"🚀 Running {self.model_name} on {total} cases...")
        
        for i in range(0, total, batch_size):
            batch = test_cases[i:i+batch_size]
            
            for test_case in batch:
                start_time = time.time()
                
                try:
                    # Get model output
                    output = self.model_func(
                        test_case.get("question") or test_case.get("input")
                    )
                    duration = time.time() - start_time
                    
                    result = {
                        **test_case,
                        "model": self.model_name,
                        "output": output,
                        "duration_ms": duration * 1000,
                        "timestamp": datetime.now().isoformat(),
                        "status": "success"
                    }
                except Exception as e:
                    result = {
                        **test_case,
                        "model": self.model_name,
                        "output": None,
                        "error": str(e),
                        "status": "failed",
                        "timestamp": datetime.now().isoformat()
                    }
                
                self.results.append(result)
            
            # Progress update
            progress = min(i + batch_size, total)
            print(f"  Progress: {progress}/{total} ({100*progress/total:.0f}%)")
        
        print(f"✅ Completed!")
        return self.results
    
    def get_stats(self) -> Dict:
        """Get execution statistics"""
        if not self.results:
            return {}
        
        successful = [r for r in self.results if r["status"] == "success"]
        durations = [r["duration_ms"] for r in successful]
        
        return {
            "model": self.model_name,
            "total_cases": len(self.results),
            "successful": len(successful),
            "failed": len(self.results) - len(successful),
            "success_rate": len(successful) / len(self.results),
            "avg_duration_ms": sum(durations) / len(durations) if durations else 0,
            "min_duration_ms": min(durations) if durations else 0,
            "max_duration_ms": max(durations) if durations else 0,
            "throughput_cases_per_minute": (len(successful) / sum(durations)) * 60000 if durations else 0
        }

# Usage
def dummy_model(question: str) -> str:
    """Mock LLM"""
    return f"Answer to: {question}"

runner = BenchmarkRunner("gpt-4-mini", dummy_model)
results = runner.run(test_dataset)
stats = runner.get_stats()

print(f"Average latency: {stats['avg_duration_ms']:.1f}ms")
print(f"Success rate: {stats['success_rate']:.1%}")
print(f"Throughput: {stats['throughput_cases_per_minute']:.1f} cases/min")
```

---

### 2. Multi-Model Benchmarking

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

class MultiModelBenchmark:
    def __init__(self):
        self.runners = {}
    
    def register_model(self, name: str, func: Callable):
        """Register model function"""
        self.runners[name] = BenchmarkRunner(name, func)
    
    def run_all(self, test_cases: list[dict], parallel: bool = False):
        """
        Run all models on test cases
        
        Args:
            parallel: If True, run models concurrently
        """
        if parallel:
            return self._run_parallel(test_cases)
        else:
            return self._run_sequential(test_cases)
    
    def _run_sequential(self, test_cases: list[dict]) -> Dict:
        """Run models one after another"""
        all_results = {}
        for name, runner in self.runners.items():
            all_results[name] = runner.run(test_cases)
        return all_results
    
    def _run_parallel(self, test_cases: list[dict]) -> Dict:
        """Run models concurrently"""
        all_results = {}
        with ThreadPoolExecutor(max_workers=len(self.runners)) as executor:
            futures = {
                executor.submit(runner.run, test_cases): name
                for name, runner in self.runners.items()
            }
            for future in as_completed(futures):
                name = futures[future]
                all_results[name] = future.result()
        return all_results
    
    def compare_stats(self) -> pd.DataFrame:
        """Compare statistics across models"""
        stats = []
        for runner in self.runners.values():
            stats.append(runner.get_stats())
        
        df = pd.DataFrame(stats)
        return df.sort_values("success_rate", ascending=False)

# Usage
benchmark = MultiModelBenchmark()
benchmark.register_model("model_a", lambda q: "Answer A")
benchmark.register_model("model_b", lambda q: "Answer B")

results = benchmark.run_all(test_dataset, parallel=True)
comparison = benchmark.compare_stats()
print(comparison)
```

---

## Comparing Model Performance

### 1. Side-by-Side Comparison

```python
import pandas as pd
from typing import List, Dict

def compare_model_outputs(
    results: Dict[str, List[dict]],
    metrics: List[str] = ["latency", "accuracy"]
) -> pd.DataFrame:
    """
    Compare outputs from multiple models
    """
    comparisons = []
    
    for case_id in range(len(next(iter(results.values())))):
        comparison = {"case_id": case_id}
        
        for model_name, model_results in results.items():
            result = model_results[case_id]
            comparison[f"{model_name}_output"] = result.get("output")
            comparison[f"{model_name}_duration"] = result.get("duration_ms")
        
        comparisons.append(comparison)
    
    return pd.DataFrame(comparisons)

# Usage
df = compare_model_outputs(results)
print(df.head())
```

### 2. Ranking Models by Metrics

```python
def rank_models(
    results: Dict[str, List[dict]],
    metric_funcs: Dict[str, Callable]
) -> pd.DataFrame:
    """
    Score and rank models by multiple metrics
    
    Args:
        results: {model_name: [results]}
        metric_funcs: {metric_name: scoring_function}
    """
    rankings = {}
    
    for model_name, model_results in results.items():
        scores = {}
        
        for metric_name, metric_func in metric_funcs.items():
            metric_scores = [
                metric_func(result) 
                for result in model_results
            ]
            scores[metric_name] = {
                "mean": sum(metric_scores) / len(metric_scores),
                "min": min(metric_scores),
                "max": max(metric_scores),
                "std": (sum((x - scores[metric_name]['mean'])**2 for x in metric_scores) / len(metric_scores)) ** 0.5
            }
        
        rankings[model_name] = scores
    
    # Create comparison dataframe
    comparison_data = []
    for model_name, scores in rankings.items():
        row = {"model": model_name}
        for metric_name, metric_scores in scores.items():
            row[f"{metric_name}_mean"] = metric_scores["mean"]
            row[f"{metric_name}_std"] = metric_scores["std"]
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    return df.sort_values("accuracy_mean", ascending=False)

# Usage
metrics = {
    "accuracy": lambda r: 1.0 if r["correct"] else 0.0,
    "latency": lambda r: r.get("duration_ms", 0),
    "relevance": lambda r: r.get("relevance_score", 0)
}

ranking = rank_models(results, metrics)
print(ranking)
```

### 3. Statistical Significance Testing

```python
from scipy import stats as scipy_stats

def statistical_comparison(
    model_a_scores: list[float],
    model_b_scores: list[float],
    alpha: float = 0.05
) -> Dict:
    """
    Test if difference is statistically significant
    """
    # Paired t-test
    t_stat, p_value = scipy_stats.ttest_rel(model_a_scores, model_b_scores)
    
    # Effect size (Cohen's d)
    mean_diff = sum(model_a_scores) / len(model_a_scores) - sum(model_b_scores) / len(model_b_scores)
    std_diff = (
        sum((x - mean_diff)**2 for x in model_a_scores) / len(model_a_scores)
    ) ** 0.5
    cohens_d = mean_diff / std_diff if std_diff > 0 else 0
    
    is_significant = p_value < alpha
    
    return {
        "t_statistic": t_stat,
        "p_value": p_value,
        "is_significant": is_significant,
        "cohens_d": cohens_d,
        "mean_difference": mean_diff,
        "conclusion": f"Statistically significant (p={p_value:.4f})" if is_significant else "Not significant"
    }

# Usage
model_a_scores = [0.85, 0.92, 0.88, 0.91, 0.89]
model_b_scores = [0.82, 0.88, 0.85, 0.87, 0.86]

comparison = statistical_comparison(model_a_scores, model_b_scores)
print(comparison["conclusion"])
```

---

## Tracking Improvements

### 1. Version Comparison

```python
from datetime import datetime

class VersionTracker:
    def __init__(self):
        self.versions = []
    
    def record_version(
        self,
        version: str,
        metrics: Dict[str, float],
        notes: str = ""
    ):
        """Record model version and its metrics"""
        self.versions.append({
            "version": version,
            "timestamp": datetime.now().isoformat(),
            "metrics": metrics,
            "notes": notes
        })
    
    def get_improvement(self, metric_name: str) -> Dict:
        """Calculate improvement over time"""
        if len(self.versions) < 2:
            return {}
        
        improvements = []
        for i in range(1, len(self.versions)):
            prev = self.versions[i-1]["metrics"].get(metric_name, 0)
            curr = self.versions[i]["metrics"].get(metric_name, 0)
            
            absolute_change = curr - prev
            percent_change = (absolute_change / prev * 100) if prev != 0 else 0
            
            improvements.append({
                "from": self.versions[i-1]["version"],
                "to": self.versions[i]["version"],
                "absolute_change": absolute_change,
                "percent_change": percent_change,
                "prev_score": prev,
                "curr_score": curr
            })
        
        return improvements
    
    def print_report(self):
        """Print improvement report"""
        print("\n" + "="*60)
        print("📊 VERSION COMPARISON REPORT")
        print("="*60)
        
        for version_data in self.versions:
            print(f"\n✅ Version: {version_data['version']}")
            print(f"   Time: {version_data['timestamp']}")
            if version_data['notes']:
                print(f"   Notes: {version_data['notes']}")
            for metric, score in version_data['metrics'].items():
                print(f"   {metric}: {score:.4f}")

# Usage
tracker = VersionTracker()
tracker.record_version("v1.0", {"accuracy": 0.85, "latency": 250}, "Initial release")
tracker.record_version("v1.1", {"accuracy": 0.87, "latency": 240}, "Prompt optimization")
tracker.record_version("v1.2", {"accuracy": 0.89, "latency": 235}, "Fine-tuning on domain data")

tracker.print_report()
improvements = tracker.get_improvement("accuracy")
for imp in improvements:
    print(f"{imp['from']} → {imp['to']}: +{imp['percent_change']:.1f}%")
```

### 2. Regression Detection

```python
def detect_regressions(
    current_results: Dict[str, List[dict]],
    baseline_results: Dict[str, List[dict]],
    threshold: float = 0.05  # 5% drop
) -> Dict:
    """
    Detect performance regressions vs baseline
    """
    regressions = {}
    
    for model_name in current_results:
        current_scores = [
            r.get("score", 0) for r in current_results[model_name]
        ]
        baseline_scores = [
            r.get("score", 0) for r in baseline_results[model_name]
        ]
        
        current_mean = sum(current_scores) / len(current_scores)
        baseline_mean = sum(baseline_scores) / len(baseline_scores)
        
        percent_change = (current_mean - baseline_mean) / baseline_mean
        
        if percent_change < -threshold:
            regressions[model_name] = {
                "percent_change": percent_change,
                "absolute_change": current_mean - baseline_mean,
                "severity": "critical" if percent_change < -0.1 else "warning"
            }
    
    return regressions

# Usage
regressions = detect_regressions(current_results, baseline_results)
if regressions:
    print("⚠️ REGRESSIONS DETECTED:")
    for model, reg in regressions.items():
        print(f"  {model}: {reg['percent_change']:.1%} - {reg['severity']}")
```

---

## Scalable Benchmarking

### 1. Distributed Benchmarking

```python
from multiprocessing import Pool
from functools import partial

def benchmark_single_case(
    test_case: dict,
    model_func: Callable
) -> dict:
    """Benchmark a single test case"""
    start = time.time()
    try:
        output = model_func(test_case["input"])
        result = {
            **test_case,
            "output": output,
            "duration_ms": (time.time() - start) * 1000,
            "status": "success"
        }
    except Exception as e:
        result = {
            **test_case,
            "error": str(e),
            "status": "failed"
        }
    return result

def distributed_benchmark(
    test_cases: list[dict],
    model_func: Callable,
    num_workers: int = 4
) -> list[dict]:
    """Run benchmark across multiple processes"""
    with Pool(num_workers) as pool:
        benchmark_func = partial(benchmark_single_case, model_func=model_func)
        results = pool.map(benchmark_func, test_cases)
    return results

# Usage
results = distributed_benchmark(test_cases, model_func, num_workers=8)
```

### 2. Caching for Repeated Benchmarks

```python
import json
import hashlib

class CachedBenchmark:
    def __init__(self, cache_file: str = "benchmark_cache.json"):
        self.cache_file = cache_file
        self.cache = self._load_cache()
    
    def _load_cache(self) -> dict:
        try:
            with open(self.cache_file, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
    
    def _save_cache(self):
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f)
    
    def _hash_input(self, model_name: str, input_text: str) -> str:
        """Create cache key"""
        content = f"{model_name}:{input_text}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get_or_compute(
        self,
        model_name: str,
        input_text: str,
        model_func: Callable
    ) -> str:
        """Get cached result or compute and cache"""
        cache_key = self._hash_input(model_name, input_text)
        
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        output = model_func(input_text)
        self.cache[cache_key] = output
        self._save_cache()
        return output

# Usage
cached_benchmark = CachedBenchmark()
output = cached_benchmark.get_or_compute("gpt-4", "What is AI?", model_func)
```

---

## Real-World Benchmarking

### Example: E-commerce Q&A Benchmarking

```python
class EcommerceQABenchmark:
    def __init__(self):
        self.test_cases = self._create_test_cases()
    
    def _create_test_cases(self) -> list[dict]:
        """Create e-commerce specific test cases"""
        return [
            {
                "id": "ecom_001",
                "question": "What's your return policy?",
                "reference": "30-day money-back guarantee",
                "category": "policy"
            },
            {
                "id": "ecom_002",
                "question": "Do you ship internationally?",
                "reference": "Yes, to over 150 countries",
                "category": "shipping"
            },
            {
                "id": "ecom_003",
                "question": "Is this product available in blue?",
                "reference": "Available in blue, red, and black",
                "category": "product"
            },
            # ... more test cases
        ]
    
    def evaluate_response(
        self,
        question: str,
        reference: str,
        model_output: str
    ) -> Dict:
        """Evaluate using domain-specific metrics"""
        
        # Exact keyword match
        keywords = reference.split()
        matched = sum(1 for kw in keywords if kw.lower() in model_output.lower())
        
        # Semantic similarity
        from difflib import SequenceMatcher
        similarity = SequenceMatcher(None, reference.lower(), model_output.lower()).ratio()
        
        # Information completeness (did model mention key concepts?)
        key_info = {
            "countries": "countries" in model_output.lower(),
            "timeframe": any(time in model_output.lower() for time in ["30", "days", "guarantee"]),
        }
        
        return {
            "keyword_match_ratio": matched / len(keywords) if keywords else 0,
            "semantic_similarity": similarity,
            "information_completeness": sum(key_info.values()) / len(key_info),
            "overall_score": (matched / len(keywords) + similarity) / 2 if keywords else similarity
        }
    
    def run_benchmark(self, model_func: Callable) -> Dict:
        """Run full benchmark"""
        results = []
        
        for test_case in self.test_cases:
            output = model_func(test_case["question"])
            evaluation = self.evaluate_response(
                test_case["question"],
                test_case["reference"],
                output
            )
            
            results.append({
                **test_case,
                "model_output": output,
                **evaluation
            })
        
        # Calculate aggregates
        scores = [r["overall_score"] for r in results]
        
        return {
            "test_cases": results,
            "summary": {
                "total_cases": len(results),
                "average_score": sum(scores) / len(scores),
                "min_score": min(scores),
                "max_score": max(scores),
                "pass_rate": sum(1 for s in scores if s > 0.7) / len(scores)
            }
        }

# Usage
benchmark = EcommerceQABenchmark()
results = benchmark.run_benchmark(llm_model_func)
print(f"Average Score: {results['summary']['average_score']:.2%}")
print(f"Pass Rate (>70%): {results['summary']['pass_rate']:.1%}")
```

---

## Summary

| Step | Key Activities | Tools |
|------|---|---|
| **Dataset** | Curate test cases | Manual, synthetic, sampling |
| **Execution** | Run inference | BenchmarkRunner, distributed |
| **Metrics** | Calculate scores | sklearn, custom functions |
| **Comparison** | Rank models | pandas, statistical tests |
| **Tracking** | Version control | VersionTracker, regression detection |

**Key Principles:**
1. **Representativeness**: Test set should represent real usage
2. **Reproducibility**: Use seeds, version data
3. **Scalability**: Optimize for large test sets
4. **Automation**: Run on every change
5. **Transparency**: Document methodology

---

**Next**: [03_Prompt_Testing.md](03_Prompt_Testing.md)
