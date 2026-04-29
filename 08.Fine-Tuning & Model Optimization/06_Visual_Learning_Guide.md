# Visual Learning Guide: Decision Trees & Diagrams

This file contains visual guides to help you understand and choose the right approach.

---

## 1. Decision Tree: Which Approach to Choose?

```
START: I need to adapt an LLM for my task
│
├─────────────────────────────────────────────────────────────┐
│ Question 1: Do I have labeled training data?                │
├─────────────────────────────────────────────────────────────┘
│
├─ NO
│  │
│  ├─────────────────────────────────────────────────────────┐
│  │ Question 2: Is knowledge static/retrievable?            │
│  ├─────────────────────────────────────────────────────────┘
│  │
│  ├─ YES → USE RAG ✅
│  │         (Knowledge base of documents)
│  │         Memory: 5GB | Speed: 0.1-0.3s | Cost: Low
│  │
│  └─ NO → USE PROMPTING ✅
│          (Few-shot examples in prompt)
│          Memory: 10GB | Speed: 0.2-0.5s | Cost: Low
│
│
└─ YES (I have data)
   │
   ├────────────────────────────────────────────────────────┐
   │ Question 2: Is resource availability critical?        │
   ├────────────────────────────────────────────────────────┘
   │
   ├─ NO (I have plenty of resources)
   │  └─ Full Fine-Tune ✅
   │     Memory: 80GB | Speed: Full model | Accuracy: Highest
   │     Best for: Unlimited resources
   │
   ├─ YES (Limited resources/GPU)
   │  │
   │  ├──────────────────────────────────────────────────────┐
   │  │ Question 3: Is model size critical? (edge/mobile)   │
   │  ├──────────────────────────────────────────────────────┘
   │  │
   │  ├─ NO → USE LoRA ✅
   │  │        Memory: 8GB | Accuracy: 95-98% | Best balance
   │  │
   │  └─ YES → USE LoRA + Quantization ✅
   │           Memory: 4GB | Accuracy: 91-94% | 10× smaller
```

---

## 2. Technique Landscape

```
                     ACCURACY
                        ▲
                        │
              Full FT   │     LoRA+QAT
              100%      │    96-99%
                ●───────┼────●───────
                        │   LoRA
                        │   95-98%
                        │    ●
                        │   
                        │   LoRA+INT8
              Distill   │   91-94%
              92-96%    │    ●
                ●───────┼────
                        │  Distill+INT8
                        │   88-92%
                        │    ●
                        │   Quantization
              Prompting │   85-90%
              75-80%    │    ●
                ●───────┼────
                        │   RAG
                        │   80-85%
                ●───────┼────────────────────────────→ EFFICIENCY
            NO           SIZE REDUCTION, SPEED, EASE
           RESOURCES    (left = expensive, right = efficient)
```

---

## 3. Memory Requirements Comparison

```
Model: 7B Parameters (28GB FP32)

Prompting:              ████████░░░░░░░░░░ 10GB  (Medium)
RAG:                    █████░░░░░░░░░░░░░░ 5GB   (Low)
Fine-Tuning LoRA:       ████████░░░░░░░░░░ 8GB   (Medium)
Fine-Tuning Full:       ████████████████░░ 80GB  (HUGE)
LoRA + INT8:            ████░░░░░░░░░░░░░░ 4GB   (Low)
LoRA + INT4:            ██░░░░░░░░░░░░░░░░ 2GB   (Very Low)

Accessible devices:
├─ A100 (80GB):  ✓ All methods
├─ RTX 4090 (24GB): ✓ FT, LoRA, RAG, Quantized
├─ RTX 3090 (24GB): ✓ LoRA, RAG, Quantized
├─ RTX 4060 (8GB):  ✓ LoRA+INT8, RAG, Quantized
└─ CPU (RAM):       ✓ Quantized only
```

---

## 4. Training Time vs Accuracy Trade-off

```
                    ACCURACY
                       │
            Full FT    │
            100%       │●─────────────────
                       │  \
            LoRA        │   ●────────── 95-98%
            95-98%      │    \
                        │     ●───────── 91-94% (LoRA+QAT)
            Distill     │    \
            92-96%      │●────────────  Distill
                        │\
            Prompting   │ ●─────────────── 75-80%
            75-80%      │
            ────────────┼─────────────────────────→ TRAINING TIME
                        │1h  4h   1d   7d  30d
                        
Legend:
- No training: Prompting, RAG
- Quick: LoRA (30min-1h)
- Medium: Distillation, QAT (4-8h)
- Slow: Full fine-tune (1-3 days)
```

---

## 5. Cost Analysis Breakdown

```
                Total Cost ($)
                     │
        Full FT:      │        ●─────── $50-200/GPU day
                      │       /
        Distill:      │      ●───────── $20-50
                      │     /
        LoRA:         │    ●─────────── $1-5
                      │   /
        LoRA+QAT:     │  ●──────────── $0.50-2
                      │ /
        RAG Setup:    │●───────────── $0 (one-time)
                      │
        Prompting:    │●─────────────── $0 (per-query pay)
                      │
                      ●────────────────────→ SCALABILITY
                    Low               High
                    (pay once)    (pay per query)

Break-even analysis:
- Prompting: $0.001 per query
- RAG: $0.0005 per query (after setup)
- LoRA: One-time $5 → Break-even at ~5000 queries
- LoRA+QAT: One-time $2 → Break-even at ~2000 queries
```

---

## 6. Technique Combination Matrix

```
                    What to Combine?

Base Methods:
├─ Prompting       (Few-shot examples)
├─ RAG             (Document retrieval)
├─ Fine-Tuning     (Weight updates)
└─ Quantization    (Precision reduction)

Recommended Combinations:

1. Prompting + RAG
   ┌─────────────────────────────────────┐
   │ Few-shot prompt + Retrieved context  │
   ├─────────────────────────────────────┤
   │ Use: Knowledge-heavy general tasks   │
   │ Accuracy: 85-92%                     │
   │ Memory: 5-10GB                       │
   └─────────────────────────────────────┘

2. LoRA + Quantization
   ┌─────────────────────────────────────┐
   │ Fine-tuned + Compressed              │
   ├─────────────────────────────────────┤
   │ Use: Production systems              │
   │ Accuracy: 91-95%                     │
   │ Memory: 4GB                          │
   │ Size: 10× smaller                    │
   └─────────────────────────────────────┘

3. RAG + LoRA + Quantization (Full Stack)
   ┌─────────────────────────────────────┐
   │ Retrieved knowledge + Finetuned +    │
   │ Compressed                           │
   ├─────────────────────────────────────┤
   │ Use: Complex production systems      │
   │ Accuracy: 92-96%                     │
   │ Memory: 4GB                          │
   │ Speed: 2-3× faster                   │
   └─────────────────────────────────────┘

4. Distillation + LoRA + Quantization
   ┌─────────────────────────────────────┐
   │ Small student + Fine-tuned +         │
   │ Compressed                           │
   ├─────────────────────────────────────┤
   │ Use: Mobile/edge deployment          │
   │ Accuracy: 88-92%                     │
   │ Memory: 2GB                          │
   │ Speed: 10× faster                    │
   └─────────────────────────────────────┘
```

---

## 7. Technique Feature Comparison

```
Feature Matrix (✓ = Strong, ◐ = Medium, ✗ = Weak)

                  Prompting  RAG  LoRA  Distill  Quantize
├─────────────────────────────────────────────────────────
Fast Setup        ✓         ◐     ✗     ✗       ✓
No Training       ✓         ✓     ✗     ✗       ◐
No Data Needed    ✓         ✓     ✗     ◐       ✓
High Accuracy     ✗         ◐     ✓     ◐       ◐
Fast Inference    ✗         ◐     ✓     ✓       ✓
Small Model       ✗         ✗     ◐     ✓       ✓
Deployable        ◐         ◐     ✓     ✓       ✓
Edge Compatible   ✗         ✗     ◐     ◐       ✓
Cost Effective    ✓         ✓     ✓     ✗       ✓
Explainable       ✓         ✓     ✗     ✗       ◐
├─────────────────────────────────────────────────────────
Best for:         Quick     Doc   Prod  Mobile  Deploy
                  Proto     QA    NLP   Devices  Edge
```

---

## 8. LoRA Rank Impact

```
                 ACCURACY (%)
                     │
           Rank 0    │●────────── 85% (no adaptation)
                     │
           Rank 4    │ ●─────────── 90%
                     │  \
           Rank 8    │   ●───────── 93%
                     │    \
           Rank 16   │     ●─────── 95% ← Sweet spot
                     │      \
           Rank 32   │       ●──── 95.2% (diminishing)
                     │
           Rank 64   │         ●─── 95.3% (not worth it)
                     │
           Full      │          ●── 96% (expensive)
                     │
                     └─────────────────────────→ MEMORY (GB)
                        0  1  2  3  4  5  10

Recommendation:
- Limited data (<1K): Use rank 4-8
- Medium data (1K-10K): Use rank 8-16 ← SWEET SPOT
- Large data (>10K): Use rank 16-32
- Rarely need higher than rank 16
```

---

## 9. Quantization Precision Trade-off

```
                SIZE (% of original)
                     │
           FP32      │●─────────────────────────── 100%
           (full)    │
                     │
           FP16      │ ●──────────────────────── 50%
                     │  (2× compression)
                     │
           INT8      │  ●───────────────────── 25%
           (PTQ)     │  (4× compression)
                     │
           INT8      │   ●──────────────────── 25%
           (QAT)     │   (4× compression, better quality)
                     │
           INT4      │    ●───────────────── 12.5%
                     │    (8× compression)
                     │
           INT2      │      ●─────────────── 6.25%
                     │      (16× compression, experimental)
                     │
                     └──────────────────────────────→ ACCURACY
                       85   90   95   98   99.5  100%
                     (low quality) ← → (high quality)
```

---

## 10. Production Deployment Path

```
Development → Testing → Production → Monitoring
     │           │          │           │
     ▼           ▼          ▼           ▼
  LoRA       Quantize    Deploy      Track
   
     Step 1: Development
     ┌──────────────────────────┐
     │ LoRA fine-tune model     │
     │ ├─ 8GB memory            │
     │ ├─ 1-2 hour training     │
     │ └─ 95% accuracy          │
     └──────────────────────────┘
              │
              ▼
     Step 2: Testing
     ┌──────────────────────────┐
     │ Evaluate accuracy        │
     │ ├─ 94% accuracy (OK!)    │
     │ ├─ Meets requirements    │
     │ └─ Ready to compress     │
     └──────────────────────────┘
              │
              ▼
     Step 3: Optimization
     ┌──────────────────────────┐
     │ Apply quantization       │
     │ ├─ INT8: 4× smaller      │
     │ ├─ 2× faster inference   │
     │ ├─ 94% accuracy (OK!)    │
     │ └─ Ready for deployment  │
     └──────────────────────────┘
              │
              ▼
     Step 4: Production Deployment
     ┌──────────────────────────┐
     │ Deploy to production      │
     │ ├─ 4GB memory usage       │
     │ ├─ 50ms latency          │
     │ ├─ Cost: $0.30/GPU hour  │
     │ └─ Serve 1000s users     │
     └──────────────────────────┘
              │
              ▼
     Step 5: Monitoring
     ┌──────────────────────────┐
     │ Track performance        │
     │ ├─ Accuracy: 93.8%       │
     │ ├─ Latency: 48ms         │
     │ ├─ GPU usage: 3.8GB      │
     │ └─ Cost: $240/month      │
     └──────────────────────────┘
```

---

## 11. Quick Reference: When to Use What

```
Task Type          Best Method        Why
────────────────────────────────────────────────────────
Q&A System         RAG                 Knowledge base + context
Translation        Prompting/LoRA      General language task
Sentiment          LoRA/QAT            Domain-specific patterns
Chatbot            RAG + LoRA          Knowledge + personality
Classification     LoRA                Supervised learning
Summarization      Prompting           Few-shot examples work
Code Generation    LoRA                Domain-specific code
Named Entity       LoRA                Structured prediction
Recommendation     LoRA + RAG          Hybrid approach
Real-time API      LoRA + Quant        Speed critical
Mobile App         Distill + Quant     Size critical
Edge Device        Distill + Quant     Resource critical
Research           Full Fine-Tune      Accuracy only
Prototype          Prompting/RAG       Speed important
```

---

## 12. Timeline: From Idea to Production

```
                    TIMELINE FOR FULL PIPELINE

Week 1: Planning & Prototyping
├─ Day 1: Prompting baseline
│         ⏱️ 30 minutes
│         ✓ Get quick sense of task difficulty
│
├─ Day 2-3: RAG prototype
│           ⏱️ 4-6 hours
│           ✓ Build knowledge base
│           ✓ Test retrieval quality
│
└─ Day 4: Decide approach
          ⏱️ 1 hour
          ✓ Gather requirements
          ✓ Choose development path

Week 2: Development
├─ Days 5-7: LoRA fine-tuning
│            ⏱️ 10-16 hours (includes training)
│            ✓ Train on task data
│            ✓ Optimize hyperparameters
│            ✓ Achieve target accuracy
│
└─ Days 8: Quantization & optimization
           ⏱️ 2-4 hours
           ✓ Reduce model size
           ✓ Test inference speed
           ✓ Verify accuracy maintained

Week 3: Deployment
├─ Day 9: Integration & testing
│        ⏱️ 4-8 hours
│        ✓ Set up serving infrastructure
│        ✓ Load testing
│        ✓ Error handling
│
├─ Day 10: Production deployment
│          ⏱️ 2-4 hours
│          ✓ Deploy to production
│          ✓ Monitor performance
│          ✓ Set up alerting
│
└─ Days 11-15: Monitoring & iteration
               ⏱️ Ongoing
               ✓ Track accuracy in production
               ✓ Monitor latency & costs
               ✓ Collect feedback
               ✓ Plan improvements

TOTAL: ~3 weeks from idea to production
```

---

## 13. Cost Calculator

```
Estimating costs for your project:

1. DEVELOPMENT COST
   ├─ Prompting prototype:    $0
   ├─ RAG setup:              $0
   ├─ LoRA training:          
   │  └─ 1× RTX 4090: $0.50/hr × 2 hrs = $1.00
   ├─ Quantization:           $0
   └─ Total dev: ~$1-5

2. INFRASTRUCTURE COST (monthly)
   ├─ Development server:     $0-50/month (if cloud)
   ├─ Production serving:     
   │  └─ 1 GPU (RTX 4090): $50-100/month
   ├─ Vector DB (RAG):        $0-50/month
   └─ Total infra: ~$50-150/month

3. OPERATIONAL COST (per inference)
   ├─ Model storage:          Amortized
   ├─ Inference:              $0.0001-0.0005
   ├─ RAG search:             $0.00005
   └─ Total per query: $0.00015-0.0005
   
   For 1M queries/month:      $150-500

EXAMPLE: Sentiment classifier
├─ Dev cost:        $5
├─ Monthly infra:   $80
├─ Cost per query:  $0.0002
└─ For 100K queries: $20 + $80 = $100/month
```

---

## 14. Troubleshooting Decision Tree

```
Problem: Model accuracy too low

├─ Step 1: Check accuracy baseline
│  ├─ Prompting accuracy > 80%?
│  │  └─ YES: Fine-tune should beat this
│  │  └─ NO: Task might be hard, check data quality
│  │
│  └─ Results after LoRA?
│     ├─ <90%: Need more data or training
│     ├─ 90-94%: Acceptable, optimize further
│     └─ 95%+: Excellent, proceed to quant
│
├─ Step 2: Memory issues?
│  ├─ Out of memory?
│  │  ├─ Try: Reduce batch size (8→4)
│  │  ├─ Try: Enable gradient checkpointing
│  │  └─ Try: Reduce LoRA rank (16→8)
│  │
│  └─ Still OOM?
│     └─ Try: Quantization first (INT8/INT4)
│
├─ Step 3: Training too slow?
│  ├─ Slow forward pass?
│  │  └─ Check: GPU utilization (should be >80%)
│  │
│  ├─ Slow data loading?
│  │  └─ Use: num_workers=4 in DataLoader
│  │
│  └─ Slow overall?
│     ├─ Try: Increase batch size (if memory allows)
│     └─ Try: Mixed precision (fp16)
│
└─ Step 4: Accuracy still low after LoRA?
   ├─ Try: More training epochs (3→5)
   ├─ Try: Lower learning rate (2e-4→1e-4)
   ├─ Try: Increase LoRA rank (8→16)
   ├─ Try: More training data
   └─ Last resort: Full fine-tune or larger model
```

---

## 15. Success Metrics Dashboard

```
Development Phase Checklist:

┌─────────────────────────────────────────┐
│ BASELINE METRICS (Before any training)  │
├─────────────────────────────────────────┤
│ □ Prompting accuracy: _____%            │
│ □ Inference time: ____ ms               │
│ □ Model size: _____ GB                  │
│ □ Memory usage: _____ GB                │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ AFTER LoRA TRAINING                     │
├─────────────────────────────────────────┤
│ □ Accuracy improved:        __% → ___%  │
│ □ Training time:            _____ min   │
│ □ Final model size:         _____ GB    │
│ □ Adapter size:             _____ MB    │
│ □ Inference time:           ____ ms     │
│ □ Memory during inference:  _____ GB    │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ AFTER QUANTIZATION                      │
├─────────────────────────────────────────┤
│ □ Model size:               ____ → __GB │
│ □ Compression ratio:        ____x       │
│ □ Accuracy retained:        ____%       │
│ □ Inference speedup:        ____x       │
│ □ Production ready?         YES / NO    │
│ □ Can deploy on edge?       YES / NO    │
└─────────────────────────────────────────┘

SUCCESS CRITERIA:
✓ Accuracy ≥ 90%
✓ Inference < 100ms
✓ Model size < 500MB
✓ Memory usage < 10GB
✓ Cost effective
```

---

## Summary Diagram

```
                    FULL LANDSCAPE

                    Prompting (Quick)
                         │
                         ├─ Few-shot
                         ├─ Zero-shot
                         └─ Chain-of-thought
                         
                    RAG (Knowledge-Heavy)
                         │
                         ├─ Vector DB
                         ├─ Retrieval
                         └─ Augmentation
                         
                    Fine-Tuning (Specialized)
                         │
                         ├─ Full (expensive)
                         │
                         ├─ LoRA ★ (best balance)
                         │  ├─ Rank 8
                         │  ├─ Rank 16
                         │  └─ Multi-LoRA
                         │
                         ├─ Other PEFT
                         │  ├─ Adapters
                         │  ├─ Prefix
                         │  └─ BitFit
                         │
                    Quantization (Deployment)
                         │
                         ├─ FP16
                         ├─ INT8
                         ├─ INT4
                         └─ INT2 (experimental)
                         
                    Compression (Extreme)
                         │
                         ├─ Pruning
                         ├─ Distillation
                         └─ Architecture search
                         
★ Most recommended for production
```

---

**Use this guide to navigate your model optimization journey!**
