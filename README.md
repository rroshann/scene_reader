# Scene Reader

Real-time visual accessibility through vision-language models. Evaluates 9 approaches to find the optimal balance of latency, cost, and quality.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Approaches Tested](https://img.shields.io/badge/Approaches-9-brightgreen.svg)](https://github.com)

**Team:** Roshan Sivakumar & Dhesel Khando
**Course:** DS-5690 - Generative AI, Vanderbilt University | Fall 2025

---

## Overview

**Problem:** 7M+ blind/visually impaired individuals in the US lack real-time visual accessibility tools.

**Solution:** Scene Reader tests 9 vision AI approaches to identify architectures that achieve <2s latency for gaming, navigation, and text reading.

**Key Finding:** 3 approaches achieve real-time performance (sub-2s):
- **Approach 2.5** (Hybrid): 0.54s, $0.005/query ✓ **Fastest**
- **Approach 3.5** (Specialized): 0.93s, $0.006/query
- **Approach 1.5** (Progressive): 1.62s, $0.0101/query

**Scale:** 9 approaches, 564 API calls, 84 local tests, 42 images across 4 scenarios.

---

## Quick Start

### Installation

```bash
git clone https://github.com/rroshann/scene_reader.git
cd scene_reader
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Setup API Keys

Create `.env`:
```
OPENAI_API_KEY=sk-your-key
```

### Run Demo

```bash
# Approach 2.5 (fastest)
python demo/run_approach_2_5.py
```

---

## Results

### Real-World Performance (30 images: indoor + outdoor + text)

| Rank | Approach | Mean Latency | P95 | Cost/Query |
|------|----------|--------------|-----|------------|
| 🥇 | **Approach 2.5** | **0.54s** | 0.94s | $0.005* |
| 🥈 | **Approach 3.5** | **0.93s** | 1.45s | $0.006* |
| 🥉 | **Approach 1.5** | **1.62s** | 2.46s | $0.0101 |

### Gaming Mode (12 images)

| Rank | Approach | Mean Latency | P95 | Cost/Query |
|------|----------|--------------|-----|------------|
| 🥇 | **Approach 2.5** | **0.56s** | 0.92s | $0.005* |
| 🥈 | **Approach 3.5** | **1.05s** | 1.55s | $0.006* |
| 🥉 | **Approach 1.5** | **1.46s** | 1.90s | $0.0098 |

*Cache hits reduce to $0.0000 with 40-60% hit rate in repeated scenes.*

### Latency Visualizations

![Real-World Latency](results/mode_specific_comparison/analysis/figures/latency_comparison_barchart_real_world.png)
![Gaming Latency](results/mode_specific_comparison/analysis/figures/latency_comparison_barchart_gaming.png)

---

## Key Insights

- **Hybrid > Pure VLM:** YOLO + GPT-3.5 is 3x faster than GPT-4V alone
- **Caching Transforms:** 15x speedup on repeated scenes (40-60% hit rate)
- **Cost-Effective:** $0.005/query enables large-scale accessibility deployment
- **Architecture Matters:** Model selection + pipeline design > raw model capacity

---

## Approach Breakdown

| Approach | Architecture | Latency | Cost | Best For |
|----------|--------------|---------|------|----------|
| **2.5** | YOLO + GPT-3.5 + Cache | 0.54s | $0.005 | **Real-time** |
| **3.5** | YOLO + OCR + Depth + GPT-3.5 | 0.93s | $0.006 | Text/navigation |
| **1.5** | BLIP-2 + GPT-4V | 1.62s | $0.0101 | Best quality |
| 2 | YOLO + GPT-3.5 | 3.39s | $0.005 | Baseline |
| 1 | Claude VLM | 4.95s | $0.024 | Consistent |
| 3 | YOLO + OCR + Depth | 5.33s | $0.010 | Baseline multi-modal |
| 1 | Gemini VLM | 5.88s | $0.003 | Cheapest |
| 7 | GPT-4V + Chain-of-Thought | 8.48s | $0.015 | Best safety |
| 6 | VLM + RAG (game KB) | 10.60s | $0.020 | Game-specific |
| 4 | BLIP-2 (local) | 35.40s | $0.000 | Offline/free |

---

## Architecture Details

### Approach 2.5 (Fastest) — Hybrid Pipeline

1. **Object Detection:** YOLOv8n (~0.15s) → extract objects + positions
2. **Cache Lookup:** Hash-based semantic caching (~0.08s on hit)
3. **Prompt Construction:** Format objects + spatial relations
4. **LLM Generation:** GPT-3.5-turbo with adaptive tokens (~0.35s)

**Result:** 0.54s mean latency, $0.005/query

### Approach 3.5 (Specialized) — Multi-Model Router

1. **Scene Classification:** Identify text/depth needs
2. **Conditional Processing:**
   - Text detected → EasyOCR
   - Spatial complexity → MiDaS depth estimation
3. **LLM Generation:** Context-aware prompt to GPT-3.5

**Result:** 0.93s mean latency, $0.006/query

### Approach 1.5 (Progressive) — Tiered Disclosure

**Tier 1** (optional): BLIP-2 local ~1.7s → immediate response
**Tier 2** (optimized): GPT-4V ~1.6s → high-quality response

---

## Setup

### Prerequisites
- Python 3.10+
- OpenAI API key (~$15 recommended)
- 2-8GB RAM (depends on approach)

### Install

```bash
git clone https://github.com/rroshann/scene_reader.git
cd scene_reader
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Configure

Create `.env`:
```
OPENAI_API_KEY=sk-xxx
GOOGLE_API_KEY=xxx  # optional
ANTHROPIC_API_KEY=sk-ant-xxx  # optional
```

### Run Demo

```bash
# All 3 optimized approaches
python demo/run_approach_2_5.py
python demo/run_approach_3_5.py
python demo/run_approach_1_5.py
```

### Troubleshooting

| Issue | Fix |
|-------|-----|
| Import error | `pip install -r requirements.txt --upgrade` |
| API key not found | Verify `.env` in project root |
| CUDA error | Most approaches work CPU-only |
| Memory error (BLIP-2) | Ensure 8GB+ RAM available |

---

## Models Used

| Model | Params | Source | License |
|-------|--------|--------|---------|
| GPT-4V | ~175B | OpenAI API | Proprietary |
| GPT-3.5-turbo | - | OpenAI API | Proprietary |
| YOLOv8n | 3.2M | Ultralytics | AGPL-3.0 |
| BLIP-2 | 2.7B | HuggingFace | MIT |
| EasyOCR | - | Community | Apache 2.0 |
| MiDaS | - | Community | MIT |

---

## Data & Ethics

**Dataset:** 42 images (Gaming: 12, Indoor: 10, Outdoor: 10, Text: 10)

**Considerations:**
- Privacy: Cloud APIs transmit images (local BLIP-2 alternative available)
- Bias: Models may underperform on underrepresented groups
- Hallucination: 5-15% fabrication rate in descriptions
- Safety: 15-20% false negatives for hazard detection

---

## Key Findings

✅ **3 approaches achieve <2s latency** (real-time capable)
✅ **Architectural choice beats model size** (GPT-3.5+YOLO > GPT-4V alone)
✅ **Caching provides 15x speedup** on repeated scenes
✅ **$0.005/query** enables large-scale deployment
✅ **Gaming accessibility** proven feasible

---

## Limitations & Future Work

**Current Limitations:**
- Sub-500ms "instantaneous" response not achieved
- 5-15% hallucination rate
- 42 images (comparison, not generalization)
- No user validation completed

**Next Steps:**
1. Real-time screen capture + TTS integration
2. User studies with blind/low-vision participants
3. Ensemble methods for hazard detection
4. Mobile/edge optimization

---

## References

- Phuong & Hutter (2022): [Formal Algorithms for Transformers](https://arxiv.org/abs/2207.09238)
- Vaswani et al. (2017): [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Li et al. (2023): [BLIP-2](https://arxiv.org/abs/2301.12597)
- [OpenAI API Docs](https://platform.openai.com/docs)
- [Ultralytics YOLOv8](https://docs.ultralytics.com/)
- [Hugging Face Models](https://huggingface.co/docs/transformers)

---

## Resources

- **GitHub:** [rroshann/scene_reader](https://github.com/rroshann/scene_reader)
- **Demo Guide:** [demo/APPROACH_DEMOS_README.md](demo/APPROACH_DEMOS_README.md)

---

Dedicated to **7M+ blind and visually impaired individuals** in the US.

