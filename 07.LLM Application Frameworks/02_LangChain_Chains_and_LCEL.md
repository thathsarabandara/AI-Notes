# LangChain: Chains & LangChain Expression Language (LCEL)

Chains are the fundamental building blocks of LangChain. They allow you to "chain" together different components (LLMs, Prompts, Output Parsers) into a single, unified workflow.

---

## 1. Beginner: What is a Chain?

At its simplest, a chain is a sequence of calls to components. In the early days of LangChain, this was done using legacy classes like `LLMChain`.

### The Legacy Way (LLMChain)
```python
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

llm = OpenAI(temperature=0.9)
prompt = PromptTemplate(
    input_variables=["product"],
    template="What is a good name for a company that makes {product}?",
)

# Creating the chain
chain = LLMChain(llm=llm, prompt=prompt)

# Running the chain
print(chain.run("colorful socks"))
```

### Why move away from legacy chains?
- **Opaque**: Hard to see what's happening inside.
- **Inflexible**: Difficult to modify the flow or add custom logic between steps.
- **Hard to Debug**: Error messages can be cryptic.

---

## 2. Intermediate: LangChain Expression Language (LCEL)

LCEL is a declarative way to compose chains. It uses the "pipe" operator (`|`) similar to Unix pipes. It is the modern, recommended way to build with LangChain.

### The LCEL Syntax
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("tell me a short joke about {topic}")
model = ChatOpenAI(model="gpt-3.5-turbo")
output_parser = StrOutputParser()

# The Chain
chain = prompt | model | output_parser

# Invocation
response = chain.invoke({"topic": "ice cream"})
print(response)
```

### Benefits of LCEL:
1. **Streaming Support**: Get tokens as they are generated.
2. **Async Support**: Native `ainvoke` for high-concurrency apps.
3. **Parallel Execution**: Run multiple steps at once using `RunnableParallel`.
4. **Retries and Fallbacks**: Easily add error handling.

---

## 3. Expert: Advanced Composition Patterns

Expert-level chains involve complex routing, parallel processing, and state management.

### Parallel Execution with `RunnableParallel`
Useful when you need to fetch multiple pieces of information simultaneously.

```python
from langchain_core.runnables import RunnableParallel

chain_a = prompt1 | model1
chain_b = prompt2 | model2

# Run both in parallel
map_chain = RunnableParallel(joke=chain_a, poem=chain_b)

results = map_chain.invoke({"topic": "bears"})
# Returns: {"joke": "...", "poem": "..."}
```

### Dynamic Routing with `RunnableBranch`
Route the input to different chains based on a condition (e.g., classifying user intent).

```python
from langchain_core.runnables import RunnableBranch

# Define sub-chains
math_chain = math_prompt | model
physics_chain = physics_prompt | model
general_chain = general_prompt | model

# Route based on classification
branch = RunnableBranch(
    (lambda x: "math" in x["topic"].lower(), math_chain),
    (lambda x: "physics" in x["topic"].lower(), physics_chain),
    general_chain,
)

full_chain = classification_chain | branch
```

### Custom Runnables (`RunnableLambda`)
If you need to execute arbitrary Python code within a chain.

```python
from langchain_core.runnables import RunnableLambda

def length_multiplier(text):
    return len(text) * 10

chain = prompt | model | StrOutputParser() | RunnableLambda(length_multiplier)
```

---

## 4. Key Concepts Comparison

| Feature | Legacy Chains | LCEL (Modern) |
| :--- | :--- | :--- |
| **Composition** | Class-based (`SequentialChain`) | Pipe operator (`|`) |
| **Flexibility** | Low (hard to customize) | High (fully modular) |
| **Performance** | Synchronous | Native Async/Streaming |
| **Debugging** | Difficult (black box) | Easier (step-by-step tracing) |

---

## Summary Checklist for Mastering Chains
- [ ] Understand the `input -> prompt -> model -> parser` flow.
- [ ] Master the `|` operator for simple compositions.
- [ ] Learn `RunnableParallel` for performance optimization.
- [ ] Use `RunnablePassthrough` to pass data through parts of the chain unchanged.
- [ ] Implement `RunnableBranch` for intelligent routing.
