# Evaluation results

55 questions: 45 answerable (incl. 3 Ghana-vs-Rwanda comparisons), 10 not answerable from the documents.

## Retrieval

| Mode | k | Gold page in top k | MRR | Gold document recall |
|---|---:|---:|---:|---:|
| keyword | 3 | 42% | 0.31 | 88% |
| keyword | 5 | 49% | 0.32 | 93% |
| keyword | 10 | 64% | 0.34 | 97% |
| vector | 3 | 51% | 0.40 | 91% |
| vector | 5 | 62% | 0.43 | 93% |
| vector | 10 | 80% | 0.45 | 99% |
| hybrid | 3 | 69% | 0.49 | 94% |
| hybrid | 5 | 78% | 0.51 | 98% |
| hybrid | 10 | 91% | 0.51 | 99% |

## Answers

| Run | Correct | Partly correct | Score | Supported by citations | Answers with a citation | Citation precision | False refusals | Correct refusals | Median seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid-k5 | 69% | 7% | 72% | 92% | 82% | 93% | 18% | 100% | 11.3 |
