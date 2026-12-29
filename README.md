# Does an LLM's confidence predict when it is wrong?

Two small pilots for my PhD proposal on runtime monitoring of LLMs in medical decision support.

**Key finding:** the model's own confidence is a weak warning signal. Answers it was over 90% sure of were correct only 48% of the time, and errors cluster where the evidence is missing. This motivates checking each answer against the retrieved evidence.

**Setup (both pilots):** the same 500 PubMedQA questions, Qwen2.5-7B-Instruct in 4-bit on Google Colab (T4 GPU).

## Data

[PubMedQA](https://pubmedqa.github.io/) (Jin et al., 2019), expert-labelled subset `pqa_labeled`: 1,000 biomedical yes/no/maybe questions, each with a PubMed abstract. The notebooks download it automatically from Hugging Face (`qiaojin/PubMedQA`). The same 500 questions (seed 42) are used in both pilots. Answer mix: 292 yes, 168 no, 40 maybe.

## Pilot 1: correct abstract given

Notebook: `pilot1_llm_confidence.ipynb` · Results: `pilot1_results.csv`

The model is given the question's own abstract (like RAG with perfect retrieval). Two confidence signals are compared: the probability of the answer word, and agreement across 10 sampled answers.

- Accuracy: 46%
- When the model answered yes or no, it was right 90% of the time (199 of 222)
- It answered "maybe" 278 times when only 40 questions needed it; only 32 were correct
- AUROC for spotting wrong answers: 0.58 (token probability), 0.51 (agreement across 10 samples)
- Answers it was over 90% sure of were correct only 48% of the time
- Only the 40 most confident answers (8%) were all correct; after that the error rate rose quickly to about 54%

![Pilot 1 plots](pilot1_plots.png)

## Pilot 2: retrieval added (RAG with PyTerrier)

Notebook: `pilot2_rag_pyterrier.ipynb`

All 1,000 PubMedQA abstracts indexed with PyTerrier (BM25); the model answers from the top 3 retrieved abstracts.

- The question's own abstract was ranked first 95% of the time (top 3: 98%)
- Accuracy: 51%
- When retrieval missed the right abstract (24 questions), accuracy fell to 29%
- When it answered yes or no, it was right 85% of the time (231 of 273)
- It still answered "maybe" 227 times when only 40 questions needed it
- AUROC for spotting wrong answers: 0.68 (token probability), 0.57 (BM25 score)

![Pilot 2 plots](pilot2_plots.png)

**Takeaway:** neither the model's confidence nor the retrieval score is enough on its own, and errors cluster where the evidence is missing. This motivates checking each answer against the retrieved evidence, which I test in [grounded-medical-rag](https://github.com/nishikant1744/grounded-medical-rag).

## Limitations

- One model, one prompt and 4-bit compression; results may differ for other models or prompts.
- 500 questions only, so AUROC values are approximate.
- The model overuses "maybe", which drives most of its errors in both pilots.
- Pilot 1 gives the correct abstract, which real systems cannot guarantee.
- Pilot 2 searches a small corpus (1,000 abstracts), so retrieval is easier than real PubMed search.

## How to run

1. Open a notebook in [Google Colab](https://colab.research.google.com/).
2. Runtime → Change runtime type → **T4 GPU**.
3. Run all cells. Packages, data and the model download automatically. Set `N_QUESTIONS = 20` for a quick test first. A full run of Pilot 1 takes about 30 to 60 minutes, Pilot 2 about 15 to 20 minutes. Results are saved as the run goes, so after a disconnect, run the cells again and it carries on.

To run locally with a CUDA GPU: `pip install -r requirements.txt` (Pilot 2 also needs Java for PyTerrier).

## Related work by me

- Grounded medical RAG with answer verification: [grounded-medical-rag](https://github.com/nishikant1744/grounded-medical-rag)
- Uncertainty-aware diabetic retinopathy screening: [retina-uncertainty-pilot](https://github.com/nishikant1744/retina-uncertainty-pilot)
- Uncertainty-aware MGMT prediction from brain MRI: [mgmt-uncertainty-pilot](https://github.com/nishikant1744/mgmt-uncertainty-pilot)

## Author

**Nishikant Nemade**, Data Scientist · [LinkedIn](https://www.linkedin.com/in/nishikant-nemade-36a66a176) · [Kaggle](https://www.kaggle.com/nishikantnemade) · [GitHub](https://github.com/nishikant1744)
