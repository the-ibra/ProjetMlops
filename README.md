# Classificateur de feuilles

Modele baseline de classification d'especes d'arbres a partir des 14 features morphologiques du dataset [UCI Leaf](https://archive.ics.uci.edu/dataset/288/leaf) (`data/raw/leaf.csv`, 340 observations, 30 especes).

## Execution

```bash
uv sync
uv run python -m leaf_classifier.data.prepare
uv run python -m leaf_classifier.modeling.train
uv run python -m leaf_classifier.modeling.evaluate
```
