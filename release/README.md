# release/

| File | What it is |
|---|---|
| `DATASET_CARD.md` | Hugging Face dataset card; copied to `README.md` of the dataset repo |
| `REPRODUCE.md` | Steps from raw downloads to every table, figure and the compiled paper |
| `licence_requests/` | The requests sent to the dataset authors in October 2026 (all granted, see `data/LICENCES.md`) |

## Building and uploading the dataset

```
PYTHONPATH=src .venv/Scripts/python scripts/export_hf.py            # builds release/hf/
PYTHONPATH=src .venv/Scripts/python scripts/export_hf.py --upload Amine-CV/TypedMoral
```

The dataset repo `Amine-CV/TypedMoral` is private. It holds the dev and test items as parquet and, under `model_outputs/`, the score tables, the positive-control predictions and the full response cache (`responses.sqlite`). To regenerate the paper from the cache, download `model_outputs/responses.sqlite` to `outputs/cache/responses.sqlite` and follow `REPRODUCE.md`.
