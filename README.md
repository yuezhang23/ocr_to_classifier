# auto-paper-review-2026

Automated, ICLR-style peer review and quality scoring for research papers.
Feed it a paper (PDF or pre-converted markdown) and it produces either a full
prose review with a rating + confidence, or integer 1–10 scores across 7 quality
dimensions.

This project is **built on [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR)**,
which it uses as the PDF → markdown stage. The bulk of the work lives in the
top-level [`review_pipeline/`](review_pipeline/) package. See
[`CLAUDE.md`](CLAUDE.md) for the full architecture reference.

## What it does

`review_pipeline/main.py` orchestrates a fixed sequence of cached stages:

1. **OCR** — PDF → markdown via DeepSeek-OCR (GPU + vLLM; skipped when a `.md`
   file is supplied — the common dev path).
2. **Query generation → search → metadata → relevance ranking** — find and rank
   related arXiv papers (DeepSeek + Tavily).
3. **Summarization** — per-paper related-work summaries.
4. **Review or Score** — an ICLR-style prose review (`reviewer.py`), *or* a
   7-dimension quality score (`scorer.py`, a multi-agent orchestration on the
   Claude Agent SDK).

## Setup

- Python 3.12. Put secrets in `.env` at repo root (git-ignored). Required keys:
  `ANTHROPIC_API_KEY`, `TAVILY_API_KEY`, `DEEPSEEK_API_KEY`. See
  `review_pipeline/config.py` for all optional overrides.
- OCR (PDF → markdown) needs a GPU + vLLM and the DeepSeek-OCR weights. The
  pipeline can skip OCR entirely by feeding pre-converted `.md`/`.mmd` files,
  which is the usual path on non-GPU machines.

## Running

All commands run from the repo root:

```bash
# Single markdown file → one review
python -m review_pipeline.main --markdown review_pipeline/test_files/505.md --output out/505.md

# Batch: every .md under a dir, parallelized
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/

# 7-dimension quality scores instead of a prose review
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/ --score-dimensions

# Single PDF (runs OCR — needs GPU)
python -m review_pipeline.main --pdf paper.pdf --output out/paper.md
```

## Built on DeepSeek-OCR

The OCR backend is vendored under [`DeepSeek-OCR-master/`](DeepSeek-OCR-master/)
(vLLM + transformers backends), largely unmodified from upstream. It is
MIT-licensed, © DeepSeek — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
Upstream docs are preserved at
[`DeepSeek-OCR-master/README.md`](DeepSeek-OCR-master/README.md).

```bibtex
@article{wei2025deepseek,
  title={DeepSeek-OCR: Contexts Optical Compression},
  author={Wei, Haoran and Sun, Yaofeng and Li, Yukun},
  journal={arXiv preprint arXiv:2510.18234},
  year={2025}
}
```
