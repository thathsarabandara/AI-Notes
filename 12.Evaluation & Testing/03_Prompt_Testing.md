# 03. Prompt Testing - Complete Guide

## Table of Contents
1. [Prompt Testing Fundamentals](#fundamentals)
2. [A/B Testing Prompts](#ab-testing)
3. [Prompt Variations](#prompt-variations)
4. [Scoring Prompt Effectiveness](#scoring)
5. [Finding Optimal Prompts](#optimal-prompts)
6. [Advanced Testing Techniques](#advanced-techniques)
7. [Systematic Prompt Optimization](#systematic-optimization)

---

## Fundamentals

### What is Prompt Testing?

Prompt testing is the **systematic evaluation of different prompts** to find which one produces the best outputs for a given task.

**Why it matters:**
- 🎯 Small prompt changes = Big impact on outputs
- 🎯 Different tasks need different prompts
- 🎯 Can't find optimal prompt without testing
- 🎯 Cheap way to improve without model updates

### Prompt Engineering vs Prompt Testing

| Aspect | Prompt Engineering | Prompt Testing |
|--------|-------------------|-----------------|
| **What** | Writing better prompts | Systematically comparing prompts |
| **How** | Intuition + trial/error | Metrics + statistical analysis |
| **Goal** | Find a good prompt | Find the BEST prompt |
| **Tools** | Manual writing | Benchmarks + automation |

### The Prompt Testing Pipeline

```
Baseline Prompt → Variations → Test Cases → Metrics → Analysis → Winner
```

---

## A/B Testing Prompts

### 1. Simple A/B Test

**Test Case**: Customer service response quality

```python
class PromptABTest:
    def __init__(self, test_cases: list[dict]):
        self.test_cases = test_cases
        self.results_a = []
        self.results_b = []
    
    def prompt_a(self, customer_query: str) -> str:
        """Baseline prompt - brief"""
        system = "You are a helpful customer service representative."
        user = f"Customer question: {customer_query}"
        return self._call_llm(system, user)
    
    def prompt_b(self, customer_query: str) -> str:
        """Variant prompt - detailed"""
        system = """You are a helpful customer service representative.
        
Guidelines:
- Always be polite and professional
- Provide specific, actionable solutions
- If you don't know, say so and offer alternatives
- Keep response under 3 sentences"""
        user = f"Customer question: {customer_query}"
        return self._call_llm(system, user)
    
    def _call_llm(self, system: str, user: str) -> str:
        """Mock LLM call"""
        return f"Response based on: {user}"
    
    def run_test(self):
        """Run A/B test"""
        print("🧪 Running A/B Test...")
        
        for test_case in self.test_cases:
            query = test_case["query"]
            
            # Get responses
            response_a = self.prompt_a(query)
            response_b = self.prompt_b(query)
            
            # Score responses
            score_a = self.score_response(response_a, test_case)
            score_b = self.score_response(response_b, test_case)
            
            self.results_a.append({
                "case_id": test_case["id"],
                "response": response_a,
                "score": score_a
            })
            self.results_b.append({
                "case_id": test_case["id"],
                "response": response_b,
                "score": score_b
            })
        
        return self._analyze_results()
    
    def score_response(self, response: str, test_case: dict) -> float:
        """Score response (0-1)"""
        # Length check
        length_score = min(len(response) / 300, 1.0)
        
        # Keyword check
        keywords = test_case.get("expected_keywords", [])
        keyword_score = sum(
            1 for kw in keywords 
            if kw.lower() in response.lower()
        ) / len(keywords) if keywords else 0.5
        
        return (length_score + keyword_score) / 2
    
    def _analyze_results(self) -> dict:
        """Statistical analysis"""
        scores_a = [r["score"] for r in self.results_a]
        scores_b = [r["score"] for r in self.results_b]
        
        mean_a = sum(scores_a) / len(scores_a)
        mean_b = sum(scores_b) / len(scores_b)
        
        # Paired t-test
        from scipy import stats
        t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
        
        winner = "B" if mean_b > mean_a else "A"
        improvement = abs(mean_b - mean_a) / mean_a * 100
        
        return {
            "prompt_a_mean": mean_a,
            "prompt_b_mean": mean_b,
            "winner": winner,
            "improvement_percent": improvement,
            "p_value": p_value,
            "is_significant": p_value < 0.05,
            "recommendation": f"Use Prompt {winner} ({"+" if improvement > 0 else ""}{improvement:.1f}% improvement)"
        }
    
    def print_results(self):
        """Print test results"""
        results = self._analyze_results()
        
        print("\n" + "="*60)
        print("📊 A/B TEST RESULTS")
        print("="*60)
        print(f"\nPrompt A Mean Score: {results['prompt_a_mean']:.3f}")
        print(f"Prompt B Mean Score: {results['prompt_b_mean']:.3f}")
        print(f"\nWinner: Prompt {results['winner']}")
        print(f"Improvement: {results['improvement_percent']:.1f}%")
        print(f"Statistical Significance: {'✅ YES' if results['is_significant'] else '❌ NO'} (p={results['p_value']:.4f})")
        print(f"\n💡 Recommendation: {results['recommendation']}")

# Usage
test_cases = [
    {"id": "1", "query": "How do I reset my password?", "expected_keywords": ["password", "reset"]},
    {"id": "2", "query": "Can I return my order?", "expected_keywords": ["return", "policy"]},
]

test = PromptABTest(test_cases)
test.print_results()
```

---

### 2. Multi-Variant Testing

**Test multiple prompt variations simultaneously**

```python
from dataclasses import dataclass

@dataclass
class PromptVariant:
    name: str
    system_prompt: str
    user_template: str  # With {query} placeholder

class MultiVariantPromptTest:
    def __init__(self, variants: list[PromptVariant], test_cases: list[dict]):
        self.variants = variants
        self.test_cases = test_cases
        self.results = {v.name: [] for v in variants}
    
    def run_test(self):
        """Test all variants"""
        for test_case in self.test_cases:
            query = test_case["query"]
            
            for variant in self.variants:
                # Generate response
                response = self._generate_response(variant, query)
                
                # Score response
                score = self.score_response(response, test_case)
                
                self.results[variant.name].append({
                    "case_id": test_case["id"],
                    "score": score,
                    "response": response
                })
    
    def _generate_response(self, variant: PromptVariant, query: str) -> str:
        """Mock LLM call"""
        return f"Response using {variant.name}"
    
    def score_response(self, response: str, test_case: dict) -> float:
        """Score (0-1)"""
        return 0.8  # Mock scoring
    
    def get_ranking(self) -> list[tuple]:
        """Rank variants by average score"""
        ranking = []
        for variant_name, results in self.results.items():
            avg_score = sum(r["score"] for r in results) / len(results)
            ranking.append((variant_name, avg_score))
        
        return sorted(ranking, key=lambda x: x[1], reverse=True)
    
    def print_ranking(self):
        """Print ranking"""
        ranking = self.get_ranking()
        
        print("\n" + "="*60)
        print("🏆 PROMPT VARIANT RANKING")
        print("="*60)
        
        for rank, (name, score) in enumerate(ranking, 1):
            medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"
            print(f"{medal} #{rank}: {name:20s} - {score:.3f}")

# Usage
variants = [
    PromptVariant(
        name="Concise",
        system_prompt="You are helpful.",
        user_template="Question: {query}"
    ),
    PromptVariant(
        name="Detailed",
        system_prompt="You are a helpful expert. Always explain your reasoning.",
        user_template="Please answer: {query}"
    ),
    PromptVariant(
        name="Professional",
        system_prompt="You are a professional advisor.",
        user_template="Query: {query}\nProvide professional guidance."
    ),
]

test_cases = [...]  # Your test cases
test = MultiVariantPromptTest(variants, test_cases)
test.run_test()
test.print_ranking()
```

---

## Prompt Variations

### Types of Prompt Variations

#### 1. Instruction Variations

```python
class InstructionVariations:
    @staticmethod
    def base_instruction(query: str) -> str:
        return f"Answer: {query}"
    
    @staticmethod
    def step_by_step(query: str) -> str:
        return f"Solve step by step: {query}\n1. Break down the problem\n2. Analyze each part\n3. Provide solution"
    
    @staticmethod
    def example_based(query: str) -> str:
        return f"""Answer this question like the examples:
Q: What is 2+2?
A: The answer is 4.

Now answer: {query}"""
    
    @staticmethod
    def constraint_based(query: str) -> str:
        return f"""Answer in exactly 2 sentences: {query}"""
    
    @staticmethod
    def role_based(query: str) -> str:
        return f"""You are an expert teacher. Explain clearly: {query}"""

# Test all variations
variations = [
    ("Base", InstructionVariations.base_instruction),
    ("Step-by-step", InstructionVariations.step_by_step),
    ("Example-based", InstructionVariations.example_based),
    ("Constraint-based", InstructionVariations.constraint_based),
    ("Role-based", InstructionVariations.role_based),
]

for name, prompt_func in variations:
    prompt = prompt_func("What is photosynthesis?")
    print(f"\n{name}:\n{prompt}\n")
```

#### 2. Format Variations

```python
class FormatVariations:
    @staticmethod
    def bullet_points(query: str) -> str:
        return f"""Answer with bullet points:
{query}
- Point 1:
- Point 2:
- Point 3:"""
    
    @staticmethod
    def json_format(query: str) -> str:
        return f"""Answer in JSON format:
{query}
{{
  "answer": "...",
  "confidence": 0-1,
  "source": "..."
}}"""
    
    @staticmethod
    def narrative(query: str) -> str:
        return f"Write a paragraph explaining: {query}"
    
    @staticmethod
    def table_format(query: str) -> str:
        return f"""Create a comparison table for: {query}
| Aspect | Detail |
|--------|--------|
| ... | ... |"""

# Compare formats
formats = [
    ("Bullet Points", FormatVariations.bullet_points),
    ("JSON", FormatVariations.json_format),
    ("Narrative", FormatVariations.narrative),
    ("Table", FormatVariations.table_format),
]
```

#### 3. Temperature/Creativity Variations

```python
class TemperatureVariations:
    """Different creativity levels"""
    
    @staticmethod
    def factual(query: str) -> tuple:
        """Temperature: 0 (deterministic)"""
        return (
            f"Answer factually and precisely: {query}",
            {"temperature": 0}
        )
    
    @staticmethod
    def balanced(query: str) -> tuple:
        """Temperature: 0.7 (balanced)"""
        return (
            f"Answer thoughtfully: {query}",
            {"temperature": 0.7}
        )
    
    @staticmethod
    def creative(query: str) -> tuple:
        """Temperature: 1.0 (creative)"""
        return (
            f"Answer creatively and explore multiple perspectives: {query}",
            {"temperature": 1.0}
        )

# Use in testing
for name, func in [("Factual", TemperatureVariations.factual),
                    ("Balanced", TemperatureVariations.balanced),
                    ("Creative", TemperatureVariations.creative)]:
    prompt, params = func("What's an innovative use of AI?")
    print(f"{name} (T={params['temperature']}): {prompt}")
```

---

## Scoring Prompt Effectiveness

### 1. Custom Scoring Function

```python
def score_prompt_effectiveness(
    response: str,
    reference: str = None,
    criteria: dict = None
) -> dict:
    """
    Score prompt effectiveness on multiple dimensions
    """
    if criteria is None:
        criteria = {
            "length": {"target": 150, "weight": 0.1},
            "clarity": {"weight": 0.2},
            "accuracy": {"weight": 0.3},
            "completeness": {"weight": 0.2},
            "relevance": {"weight": 0.2}
        }
    
    scores = {}
    
    # Length appropriateness
    response_length = len(response.split())
    target_length = criteria["length"]["target"]
    length_score = 1 - abs(response_length - target_length) / target_length
    scores["length"] = max(0, min(length_score, 1))
    
    # Clarity (presence of clear language markers)
    clarity_markers = ["clearly", "specifically", "because", "therefore", "however"]
    clarity_score = sum(1 for marker in clarity_markers if marker in response.lower()) / len(clarity_markers)
    scores["clarity"] = clarity_score
    
    # Accuracy (against reference if provided)
    if reference:
        from difflib import SequenceMatcher
        accuracy_score = SequenceMatcher(None, reference.lower(), response.lower()).ratio()
        scores["accuracy"] = accuracy_score
    else:
        scores["accuracy"] = 0.5  # Neutral if no reference
    
    # Completeness (multiple sentences, sections)
    sentence_count = len(response.split('.'))
    completeness_score = min(sentence_count / 3, 1.0)  # Expect 3+ sentences
    scores["completeness"] = completeness_score
    
    # Relevance (keyword presence)
    # In real implementation, use semantic similarity
    scores["relevance"] = 0.7  # Mock score
    
    # Weighted average
    total_score = sum(
        scores[criterion] * criteria[criterion]["weight"]
        for criterion in criteria
        if criterion in scores
    )
    
    return {
        "component_scores": scores,
        "overall_score": total_score,
        "summary": f"Score: {total_score:.2%}"
    }

# Usage
response = "The capital of France is Paris. It's located in the north-central part of the country."
reference = "Paris"

scoring = score_prompt_effectiveness(response, reference)
print(scoring["summary"])
print(f"Breakdown: {scoring['component_scores']}")
```

### 2. Comparison Scoring

```python
def compare_prompt_scores(
    responses: dict[str, str],  # {prompt_name: response}
    reference: str,
    criteria: dict = None
) -> pd.DataFrame:
    """
    Score multiple prompts and create comparison table
    """
    scores = []
    
    for prompt_name, response in responses.items():
        score_result = score_prompt_effectiveness(response, reference, criteria)
        
        row = {"prompt": prompt_name}
        row.update(score_result["component_scores"])
        row["overall"] = score_result["overall_score"]
        
        scores.append(row)
    
    df = pd.DataFrame(scores)
    return df.sort_values("overall", ascending=False)

# Usage
responses = {
    "prompt_a": "Paris is the capital of France.",
    "prompt_b": "The capital of France is Paris, a major European city.",
    "prompt_c": "France's capital: Paris",
}

comparison_df = compare_prompt_scores(responses, reference="Paris")
print(comparison_df)
```

---

## Finding Optimal Prompts

### 1. Exhaustive Search

```python
from itertools import product

class ExhaustivePromptSearch:
    def __init__(self, test_cases: list[dict]):
        self.test_cases = test_cases
    
    def search(
        self,
        instructions: list[str],
        formats: list[str],
        examples: list[str],
        model_func
    ) -> dict:
        """
        Try all combinations of prompt components
        """
        best_prompt = None
        best_score = -1
        all_results = []
        
        total_combinations = len(instructions) * len(formats) * len(examples)
        print(f"🔍 Searching {total_combinations} prompt combinations...")
        
        for i, (instruction, format_style, example) in enumerate(
            product(instructions, formats, examples)
        ):
            # Construct prompt
            prompt = f"{instruction}\n{format_style}\n{example}"
            
            # Evaluate on test set
            scores = []
            for test_case in self.test_cases:
                # Mock evaluation
                score = 0.7  # Replace with real scoring
                scores.append(score)
            
            avg_score = sum(scores) / len(scores)
            
            # Track best
            if avg_score > best_score:
                best_score = avg_score
                best_prompt = prompt
            
            all_results.append({
                "prompt": prompt,
                "score": avg_score,
                "components": {
                    "instruction": instruction[:20] + "...",
                    "format": format_style[:20] + "...",
                    "example": example[:20] + "..."
                }
            })
            
            if (i + 1) % max(1, total_combinations // 10) == 0:
                print(f"  Progress: {i+1}/{total_combinations}")
        
        return {
            "best_prompt": best_prompt,
            "best_score": best_score,
            "all_results": sorted(all_results, key=lambda x: x["score"], reverse=True)[:10]
        }
```

### 2. Bayesian Optimization

```python
from scipy.optimize import minimize
import numpy as np

class BayesianPromptOptimization:
    """Find optimal prompt using Bayesian methods"""
    
    def __init__(self, test_cases: list[dict]):
        self.test_cases = test_cases
    
    def prompt_quality_function(self, params: np.ndarray) -> float:
        """
        Function to optimize
        params: [temperature, instruction_index, format_index]
        """
        temperature = params[0]
        instruction_idx = int(params[1])
        format_idx = int(params[2])
        
        # Evaluate prompt
        score = self._evaluate_prompt(temperature, instruction_idx, format_idx)
        return -score  # Negative because we're minimizing
    
    def _evaluate_prompt(self, temp: float, inst_idx: int, fmt_idx: int) -> float:
        """Mock evaluation"""
        return 0.8 + temp * 0.1  # Simplified scoring
    
    def optimize(self):
        """Run Bayesian optimization"""
        from scipy.optimize import basinhopping
        
        # Initial guess
        x0 = np.array([0.5, 0, 0])
        
        # Bounds
        bounds = [(0, 1), (0, 5), (0, 5)]
        
        # Run optimization
        result = minimize(
            self.prompt_quality_function,
            x0,
            bounds=bounds,
            method='L-BFGS-B'
        )
        
        return {
            "optimal_params": result.x,
            "score": -result.fun
        }
```

---

## Advanced Testing Techniques

### 1. Prompt Sensitivity Analysis

```python
def analyze_prompt_sensitivity(
    base_prompt: str,
    query: str,
    variations_generator,
    model_func,
    num_variations: int = 10
) -> dict:
    """
    Test how sensitive model is to small prompt changes
    """
    results = []
    
    for i in range(num_variations):
        # Generate variation
        variation = variations_generator(base_prompt, i)
        
        # Get response
        response = model_func(variation, query)
        
        # Score similarity to base
        from difflib import SequenceMatcher
        base_response = model_func(base_prompt, query)
        similarity = SequenceMatcher(None, base_response, response).ratio()
        
        results.append({
            "variation_index": i,
            "prompt": variation[:50] + "...",
            "response_similarity": similarity
        })
    
    avg_similarity = sum(r["response_similarity"] for r in results) / len(results)
    sensitivity = 1 - avg_similarity  # Lower similarity = higher sensitivity
    
    return {
        "average_response_similarity": avg_similarity,
        "sensitivity": sensitivity,
        "interpretation": "Prompt is sensitive to changes" if sensitivity > 0.3 else "Prompt is robust"
    }
```

### 2. Prompt Chain Testing

```python
class PromptChainTester:
    """Test sequences of prompts (chain-of-thought)"""
    
    def __init__(self, test_cases: list[dict]):
        self.test_cases = test_cases
    
    def test_chain(self, prompts: list[str], query: str, model_func) -> dict:
        """
        Test chain of prompts where output of one becomes input to next
        """
        current_input = query
        chain_results = []
        
        for i, prompt in enumerate(prompts):
            # Run prompt
            output = model_func(prompt, current_input)
            
            chain_results.append({
                "step": i + 1,
                "prompt": prompt[:50] + "...",
                "output": output
            })
            
            # Next input is previous output
            current_input = output
        
        final_output = chain_results[-1]["output"]
        
        return {
            "chain": chain_results,
            "final_output": final_output,
            "steps": len(prompts)
        }
    
    def compare_chains(
        self,
        chains: dict[str, list[str]],  # {chain_name: [prompts]}
        query: str,
        model_func,
        scoring_func
    ) -> pd.DataFrame:
        """
        Compare different prompt chains
        """
        results = []
        
        for chain_name, prompts in chains.items():
            chain_result = self.test_chain(prompts, query, model_func)
            score = scoring_func(chain_result["final_output"])
            
            results.append({
                "chain_name": chain_name,
                "final_output": chain_result["final_output"],
                "score": score,
                "steps": len(prompts)
            })
        
        return pd.DataFrame(results).sort_values("score", ascending=False)
```

---

## Systematic Prompt Optimization

### Complete Optimization Framework

```python
class PromptOptimizer:
    def __init__(self, test_cases: list[dict], model_func, scoring_func):
        self.test_cases = test_cases
        self.model_func = model_func
        self.scoring_func = scoring_func
        self.history = []
    
    def optimize_iteratively(
        self,
        initial_prompt: str,
        max_iterations: int = 5,
        variations_per_iteration: int = 5
    ) -> dict:
        """
        Iteratively improve prompt
        """
        current_best_prompt = initial_prompt
        current_best_score = self.evaluate_prompt(initial_prompt)
        
        print(f"📈 Starting Iterative Optimization")
        print(f"   Initial score: {current_best_score:.3f}\n")
        
        for iteration in range(max_iterations):
            print(f"Iteration {iteration + 1}/{max_iterations}")
            
            # Generate variations
            variations = self.generate_variations(
                current_best_prompt,
                variations_per_iteration
            )
            
            # Evaluate each variation
            best_variation = None
            best_variation_score = current_best_score
            
            for variation in variations:
                score = self.evaluate_prompt(variation)
                
                if score > best_variation_score:
                    best_variation_score = score
                    best_variation = variation
            
            # Update if improvement found
            if best_variation and best_variation_score > current_best_score:
                current_best_prompt = best_variation
                current_best_score = best_variation_score
                print(f"  ✅ Improvement found: {best_variation_score:.3f} (+{best_variation_score - current_best_score:.3f})")
            else:
                print(f"  ❌ No improvement in this iteration")
            
            # Record history
            self.history.append({
                "iteration": iteration + 1,
                "score": current_best_score,
                "prompt": current_best_prompt
            })
        
        return {
            "optimized_prompt": current_best_prompt,
            "final_score": current_best_score,
            "improvement": current_best_score - self.evaluate_prompt(initial_prompt),
            "history": self.history
        }
    
    def evaluate_prompt(self, prompt: str) -> float:
        """Evaluate prompt on all test cases"""
        scores = []
        for test_case in self.test_cases:
            response = self.model_func(prompt, test_case["query"])
            score = self.scoring_func(response, test_case)
            scores.append(score)
        return sum(scores) / len(scores)
    
    def generate_variations(self, prompt: str, num_variations: int) -> list[str]:
        """Generate prompt variations"""
        variations = []
        
        # Variation strategies
        strategies = [
            lambda p: p.replace(".", ""),  # Remove periods
            lambda p: p.upper(),  # Uppercase
            lambda p: "Please " + p,  # Add politeness
            lambda p: p + " Be concise.",  # Add constraint
            lambda p: "Act as an expert. " + p,  # Add role
        ]
        
        for i in range(num_variations):
            strategy = strategies[i % len(strategies)]
            variations.append(strategy(prompt))
        
        return variations
    
    def plot_optimization_history(self):
        """Visualize improvement over iterations"""
        import matplotlib.pyplot as plt
        
        iterations = [h["iteration"] for h in self.history]
        scores = [h["score"] for h in self.history]
        
        plt.figure(figsize=(10, 5))
        plt.plot(iterations, scores, marker='o', linewidth=2)
        plt.xlabel("Iteration")
        plt.ylabel("Average Score")
        plt.title("Prompt Optimization Progress")
        plt.grid(True, alpha=0.3)
        plt.show()

# Usage
optimizer = PromptOptimizer(test_cases, model_func, scoring_func)
result = optimizer.optimize_iteratively(
    initial_prompt="Answer the question: {query}",
    max_iterations=5,
    variations_per_iteration=5
)

print(f"\n🎯 Final optimized prompt:\n{result['optimized_prompt']}")
print(f"Score improvement: {result['improvement']:.1%}")
```

---

## Summary

| Technique | Use When | Complexity | Time |
|-----------|----------|-----------|------|
| **A/B Test** | Choosing between 2 prompts | Low | Fast |
| **Multi-variant** | Comparing 3+ prompts | Low | Fast |
| **Exhaustive Search** | Small prompt space | Medium | Medium |
| **Bayesian Optimization** | Large prompt space | High | Slow |
| **Iterative** | Continuous improvement | Medium | Medium |

**Key Principles:**
1. **Measure, don't guess**: Always use metrics
2. **Statistical rigor**: Check for significance
3. **Automate**: Run tests systematically
4. **Document**: Track what worked
5. **Iterate**: Small improvements compound

---

**Next**: [04_Human_in_the_Loop_Evaluation.md](04_Human_in_the_Loop_Evaluation.md)
