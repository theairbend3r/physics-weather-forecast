# physics-weather-forecast

Short-horizon temperature forecasting over Dutch KNMI weather stations, from
classical baselines to spatio-temporal graph neural networks.

<!-- ![edges](./assets/edges.png) -->

<p align="center">
  <img src="./assets/edges.png" alt="plot" width="300"/>
</p>

## Problem

Given the last 6 hours of observations, forecast the temperature 3 hours ahead
at every station.

## Data

- **Source**: KNMI hourly observations from 28 stations across the Netherlands,
  2002-2024.
- **Features** (13): temp, dewpoint, wind u/v, radiation, log-precipitation,
  cyclical hour/day encodings, station x/y (RD New, centred), station altitude.
- **Splits**:
  - train: 2002-2022, val: 2022-2023, test: 2023-2025.

<!-- ![feats](./assets/feats.png) -->

## Graph construction

- Nodes: stations, projected to Dutch RD New (EPSG:28992) km coordinates.
- Edges: Delaunay triangulation, keeping pairs within 100 km (bidirectional).
- Edge attribute: geodesic distance decay `exp(-d / median(d))`.

## Models

| Category              | Models                                                          |
| --------------------- | --------------------------------------------------------------- |
| Per Station Baselines | Persistence, Linear Regression, HistGradientBoosting            |
| Shared-station NN     | MLP, GRU                                                        |
| Shared station GNN    | GNN with/without edge attributes, GNN-GRU spatio-temporal model |

## Results

Test-set performance (6 h history, +3 h temperature forecast, 2023–2025):

| Model                           | Model Type  | Test RMSE | Test MAE  | Test R-squared | Skill vs Persistence |
| ------------------------------- | ----------- | --------- | --------- | -------------- | -------------------- |
| persistence                     | per station | 2.080     | 1.481     | 0.892          | 0.000                |
| linear_regression (temp only)   | per station | 1.824     | 1.302     | 0.917          | 0.123                |
| linear_regression (all feats)   | per station | 1.417     | 1.064     | 0.950          | 0.319                |
| hist_gradientboosting           | per station | 1.124     | 0.830     | 0.968          | 0.459                |
| mlp                             | shared      | 1.083     | 0.798     | 0.971          | 0.479                |
| gru                             | shared      | 1.059     | 0.770     | 0.972          | 0.491                |
| gatedgraphconv                  | shared      | 0.897     | 0.661     | 0.980          | 0.568                |
| gatedgraphconv_edgeattr         | shared      | 0.863     | 0.633     | 0.981          | 0.585                |
| **gatedgraphconv_edgeattr_gru** | shared      | **0.857** | **0.627** | **0.982**      | **0.588**            |

![preds](./assets/preds.png)

## Reports

Checkout `./reports/` dir for more analysis.
