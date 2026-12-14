# dnnLightGBM

Train a PyTorch neural ranker with the two-objective LambdaRank rule from
[caldana20/LightGBM](https://github.com/caldana20/LightGBM/blob/53b4c711caa65a1a75c9a97fc697043d2b2830f2/src/objective/rank_objective.hpp#L373-L799).
It learns **one score per document**. Within each query, the first label determines
relevance. The second label teaches the model how to order documents with equal
primary relevance. An optional adapter feeds the same PyTorch gradients and
diagonal Hessians to a stock LightGBM tree learner.

## Quick start with pandas

Use Python 3.10+ and run these commands in the project root. The [example data](examples/datasets/README.md)
is included in the source distribution. Install
the library with `python -m pip install -e .`.

Each row in [the bike example](examples/datasets/bike_sharing/train.csv) is
one hour. We want a ranked list of hours **for each day**.

| Column | Meaning | Model input for prediction? |
|---|---|---|
| `query_id` | Date defining a ranked list | No |
| `label` | Registered demand grade from 0 to 4 | No |
| `label2` | Casual demand grade used to break primary ties | No |
| Columns in `features` | Calendar, hour and weather | Yes |

### Read the data and check query sizes

```python
from pathlib import Path
import pandas as pd

folder = Path("examples/datasets/bike_sharing")
train = pd.read_csv(folder / "train.csv")
valid = pd.read_csv(folder / "valid.csv")
test = pd.read_csv(folder / "test.csv")

print(train.head())
print(train.groupby("query_id", sort=False).size().head())
```

The first two dates have 24 and 23 rows. The first 24 rows are compared with
each other, then the next 23 form a separate list. Keep each query together.
For interleaved data, run `train = train.sort_values("query_id", kind="stable")`
and do the same for the other splits. Split by whole query before training.

### Train and inspect the top five hours per day

```python
from dnnlightgbm import LambdaRank2obj, fit, ndcg_by_query

features = [
    "hour", "working_day", "holiday", "temperature", "humidity", "wind",
    "weather", "month_sin", "month_cos", "hour_sin", "hour_cos",
]
objective = LambdaRank2obj(weight_obj2=0.3)
model = fit(
    train, valid, feature_names=features, objective=objective, eval_at=(5,), verbose=True
)

scores = model.predict(test[features])
scored = test.assign(score=scores)
top_five = (
    scored.sort_values(["query_id", "score"], ascending=[True, False], kind="stable")
    .groupby("query_id", sort=False)
    .head(5)
)
print(top_five[["query_id", "hour", "score", "label", "label2"]].head(10))
print(ndcg_by_query(test, scores, eval_at=(5,)).mean())
```

- `fit` reads `label` and `label2` by default. [Choose your own label names](#choose-your-own-label-names)
  with `label_col` and `label2_col`. Automatic feature selection excludes both
  configured labels, `query_id` and `score`. List features explicitly to
  exclude other IDs or metadata.
- `model.predict(test[features])` takes only the ordered feature columns and
  returns a Series named `score` with the same index. Higher scores rank first.
  Use finite numeric features and the same feature definitions at serving time.
- `ndcg_by_query` takes the labeled table and scores in the same order. Its
  result has one row per query and columns such as `label_ndcg@5` and
  `label2_ndcg@5`. Averaging the rows gives each query equal weight.
- The neural network standardizes features using training statistics. It uses
  SiLU activations, a linear output, AdamW and gradient clipping. The best
  epoch maximizes the weighted validation NDCG at the largest requested cutoff.
  With no validation data, `fit` returns the final epoch. See `model.history`
  and `model.best_epoch`.

### Monitor training

- `verbose=True` or `verbose=1` prints progress after each epoch.
- `verbose=5` prints the first epoch, every fifth epoch and the last one,
  including an early stop.
- `verbose=False` (default) or `verbose=0` keeps training quiet.

The training loss is the mean LambdaRank surrogate across queries. With validation,
the log also shows each label’s NDCG at the largest requested cutoff. The weighted
score combines them using `weight_obj2`. Higher scores reset the patience counter.
The final line identifies the restored epoch. Without validation only loss is shown.

All epochs are recorded regardless of verbosity. To see the full history, including
every cutoff and the weighted `validation_score` when validation is enabled, use
`pd.DataFrame(model.history)`.

### Choose your own label names

Use the column names already in your DataFrame. The first target determines
relevance and the second breaks ties. Both must be distinct from each other
and from `query_id`. This tiny example demonstrates the column mapping.
Use separate validation and test queries to measure ranking quality.

```python
import pandas as pd
from dnnlightgbm import LambdaRank2obj, fit

products = pd.DataFrame({
    "query_id": ["A", "A", "A", "B", "B", "B"],
    "order_grade": [2, 2, 0, 3, 1, 1],
    "revenue_grade": [1, 3, 0, 2, 0, 2],
    "orders_7d": [10, 12, 1, 18, 4, 6],
    "unit_price": [5, 18, 4, 7, 2, 12],
})
ranker = fit(products, label_col="order_grade", label2_col="revenue_grade",
             feature_names=["orders_7d", "unit_price"], epochs=2)
print(ranker.feature_names)
print(ranker.evaluate(products, LambdaRank2obj(), eval_at=(3,)))
```

The model remembers the names when evaluating a DataFrame and after a
PyTorch checkpoint reload. Metrics and training history use names such as
`order_grade_ndcg@3` and `revenue_grade_ndcg@3`. If the evaluation table has
different headings, pass `label_col` and `label2_col` to `ranker.evaluate`.
The standalone functions `ndcg_by_query`, `RankingData.from_pandas` and
`RankingData.from_csv` accept the same keywords. Prediction uses only features.

### Save and reload in PyTorch

Continue with the bike model from the quick start. The checkpoint stores the network,
feature names, training statistics and training history.

```python
from dnnlightgbm import Ranker

model.save("ranker.pt")
restored = Ranker.load("ranker.pt")
print(restored.predict(test[list(restored.feature_names)]).head())
```

## Executed notebooks

| Example | Ranking task | What to inspect |
|---|---|---|
| [Bike sharing](examples/01_bike_sharing.ipynb) | Rank hours by registered demand, then casual demand | [Validation sweep](examples/results/bike_validation.png), [top five hours](examples/results/bike_hours.png), [test metrics](examples/results/bike_test.csv) |
| [Online retail](examples/02_online_retail.ipynb) | Rank products by order count, then revenue | [Neural and tree models](examples/results/retail_depth.png), [daily changes](examples/results/retail_days.png), [test metrics](examples/results/retail_test.csv) |

![Held-out accuracy for deciding which item comes first when primary grades tie](examples/results/tie_accuracy.png)

The chart compares each two-objective model with a primary-only model of the same
type. Each eligible day counts equally. Pairs with equal secondary grades are
excluded. A score tie earns half credit. These results are from one chronological
split of each [UCI dataset](examples/datasets/README.md).

To rerun both notebooks in separate kernels from the repository root, use the
following commands. The prepared datasets work offline. The retail notebook
requires an OpenMP runtime for LightGBM, such as `libomp` on macOS.

```sh
python -m pip install -e '.[examples]'
python examples/run_notebooks.py
```

The runner refreshes the notebook outputs, [figures and metric tables](examples/results/)
and [example models](examples/models/). To work interactively, run
`python -m jupyter lab examples`.

## Production inference with ONNX

Install `python -m pip install -e '.[onnx]'` on the training machine. To export
the checkpoint from the quick start, run the following Python code.

```python
from dnnlightgbm import Ranker

model = Ranker.load("ranker.pt")
model.export_onnx("ranker.onnx")
```

Export builds a float32 CPU copy and checks the graph and its predictions
before replacing the target file. The single ONNX opset 18 file includes
normalization, weights and feature order. The graph maps a float32 matrix
`features` of shape `[documents, feature_count]` to a float32 vector `scores`
of shape `[documents]`. Metadata includes `format`, `feature_names` and
`best_epoch`.

### Score a request without training

This standalone example loads the bundled [bike model](examples/models/bike_sharing.onnx).
Replace the path with `ranker.onnx` to use your export. Load the session once
per worker. The test CSV supplies sample candidates. Only feature columns are
passed to inference.

```python
import pandas as pd
from dnnlightgbm import OnnxRanker

runtime = OnnxRanker.load("examples/models/bike_sharing.onnx")
rows = pd.read_csv("examples/datasets/bike_sharing/test.csv")
one_day = rows.loc[rows["query_id"] == rows["query_id"].iloc[0]]
request = one_day[list(runtime.feature_names)]
response = request.assign(score=runtime.predict(request))
print(response.nlargest(5, "score")[["hour", "score"]])
```

For a service without PyTorch, deploy the ONNX file with the standalone
[inference.py](src/dnnlightgbm/inference.py) module. Install `numpy` and
`onnxruntime>=1.20`, then use `from inference import OnnxRanker`. Install
pandas if your service uses DataFrames. The runtime also accepts a NumPy
array and returns a NumPy vector. With arrays, pass the ordered names via
`feature_names` to check the schema. Use trusted artifacts and verify scores
before rollout. Small numerical differences can affect near ties.

## Optional LightGBM trees

Install `python -m pip install -e '.[trees]'` and the OpenMP runtime required by
LightGBM. This standalone example trains the stock tree learner with the
PyTorch objective. The order of the primary and secondary grades must match
the order of the feature rows. The group vector contains counts, one per date.

```python
import lightgbm as lgb
import pandas as pd
from dnnlightgbm import LambdaRank2obj, lightgbm_objective

retail = pd.read_csv("examples/datasets/online_retail/train.csv")
features = retail.columns.drop(["query_id", "label", "label2"]).tolist()
group_sizes = retail.groupby("query_id", sort=False).size()
dataset = lgb.Dataset(
    retail[features], label=retail["label"], group=group_sizes.to_numpy()
)
loss = lightgbm_objective(retail["label2"], LambdaRank2obj(weight_obj2=0.3))
booster = lgb.train({"objective": loss, "verbosity": -1}, dataset, num_boost_round=20)
booster.save_model("retail.txt")

service = lgb.Booster(model_file="retail.txt")
candidates = pd.read_csv("examples/datasets/online_retail/test.csv")
inputs = candidates[service.feature_name()]
scores = service.predict(inputs, validate_features=True)
print(candidates.assign(score=scores)[["query_id", "score"]].head())
```

The callback applies row weights after blending. Bind a new callback for each
training split. LightGBM's built-in NDCG uses the primary label only. The
[retail notebook](examples/02_online_retail.ipynb) evaluates both outcomes,
selects the number of trees on validation dates and checks reloaded predictions.

## Optional lower-level data API

The quick start works entirely with DataFrames. To see what `fit` does
internally, compare the three equivalent ways of loading the bike data.

```python
import pandas as pd
from dnnlightgbm import RankingData

path = "examples/datasets/bike_sharing/train.csv"
frame = pd.read_csv(path)
features = frame.columns.drop(["query_id", "label", "label2"]).tolist()
groups = frame.groupby("query_id", sort=False).size()

packed = RankingData.from_pandas(frame, feature_names=features)
from_file = RankingData.from_csv(path, feature_names=features)
manual = RankingData(
    features=frame[features].to_numpy(dtype="float32", copy=True),
    label=frame["label"].to_numpy(copy=True),
    label2=frame["label2"].to_numpy(copy=True),
    group=groups.to_numpy(copy=True),
    feature_names=features,
)
print(packed.features.shape, packed.group[:5].tolist())
for other in (from_file, manual):
    assert packed.features.equal(other.features)
    assert packed.label.equal(other.label)
    assert packed.label2.equal(other.label2)
    assert packed.group.equal(other.group)
```

With `RankingData`, `predict` returns a CPU tensor and `ndcg_by_query` returns
a tensor with axes for query, objective and cutoff. The optional section of
each notebook also shows where the first query ends in the original rows.

## Command line and tests

Pass `--label-col` and `--label2-col` to match your CSV headers. Run a synthetic example or use the included CSV files. Pass `--device mps`
or `--device cuda` for a supported accelerator. CPU is the default.

```sh
python examples/train.py --label-col order_grade --label2-col revenue_grade --verbose --output demo.pt
python examples/train.py --train examples/datasets/bike_sharing/train.csv \
    --valid examples/datasets/bike_sharing/valid.csv --output bike.pt
```

Install `python -m pip install -e '.[dev,examples]'` to run the full tests
with `python -m pytest -q`. Run `python -m build` for the library wheel and
source distribution. The source archive includes the notebooks and data.

## Objective and compatibility

The [reference example](https://github.com/caldana20/LambdaRank2obj/tree/93050051cdf6ec96b51dd53024e22ece06c6a8af)
uses the fixed-weight `lambdarank2obj` branch. This implementation follows that rule.

1. Stable-sort each query by decreasing predicted score. For each objective,
   compare each of its top `k` documents with every lower-ranked document,
   including documents below `k`. Equal grades contribute zero. The secondary
   objective additionally requires equal **primary** grades.
2. Weight each logistic pair by the absolute gain difference times the absolute
   discount difference, divided by that objective's ideal DCG at its own cutoff.
   The default gains are `2**grade - 1` for integer grades 0 through 30.
   Supply `label_gain` to customize the shared nondecreasing gain table.
3. With `lambdarank_norm=True`, divide by `0.01 + abs(score_gap)` when the
   query has distinct scores. Scale each objective by `log2(1 + S) / S` for
   positive `S`, twice the sum of absolute pair lambdas.
4. Blend gradients and Hessians as `(1 - w) * primary + w * secondary`.
   The default `w=0.3` comes from the example. Zero gives standard LambdaRank.
   One trains only on primary ties. This training rule does not guarantee
   strict lexicographic ordering at inference.

**Normalization fix.** The [fork's initialization](https://github.com/caldana20/LightGBM/blob/53b4c711caa65a1a75c9a97fc697043d2b2830f2/src/objective/rank_objective.hpp#L527-L541)
inverts only the secondary ideal DCG. Multiplying by the primary ideal DCG
overweights high-gain queries. Both reciprocals are applied by default.
Use `legacy_primary_dcg=True` to reproduce the old scaling. PyTorch evaluates
the sigmoid directly, so small differences from the C++ lookup table are expected.

For a custom PyTorch model, call `loss = objective(scores, label, label2, lengths)`
and `loss.backward()`. The first three tensors have shape `[queries, documents]`.
The optional lengths vector specifies valid prefixes before right padding.
The returned scalar is a query-mean pairwise surrogate. Backward applies the
LambdaRank gradients with ranks and pair weights held fixed. Use
`objective.derivatives(...)` for unaveraged gradients and diagonal Hessians.
Singletons and queries with no eligible pairs contribute zero training signal.

Evaluation reports full-query NDCG separately for each label at 1, 3, 5 and 10.
It follows LightGBM's gain and stable tie conventions, including NDCG 1 for
zero ideal DCG. The secondary metric measures overall ordering even though the
secondary training signal applies only within primary ties.

## Scale and memory

The built-in data loader keeps a flat CPU feature matrix and groups queries by
length. Each training batch holds at most `batch_size=32` queries and normally
at most `max_docs=8192` padded documents. An oversized query runs alone.
Only the current batch moves to the device. For batch size B, padded width L
and maximum cutoff K, pair work is O(B K L) after sorting. Pair buffers use
O(B K min(L, chunk_size)) space with `chunk_size=256` by default. The backward
pass retains per-document lambdas. Reduce `chunk_size` or `max_docs` to lower
peak memory. The DataFrame and its packed training tensors both use host memory. For larger
sources, feed complete query batches to the objective from a custom loader.

See [LIGHTGBM_LICENSE](LIGHTGBM_LICENSE) for the upstream notice.
