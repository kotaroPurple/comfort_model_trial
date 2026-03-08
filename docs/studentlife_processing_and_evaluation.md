# StudentLife: 処理フローと評価方法

## 1. 目的

本パイプラインは、主観指標（`stress` / `mood`）を、行動・環境由来の時系列データから推定する。
初期は全体モデルを使い、将来的にタイプ別・個人別へ拡張する前提で設計している。

## 2. データ処理

## 2.1 入力データ

- ルート: `data/raw/studentlife/`
- 再帰的に `*.csv`, `*.json` を読み込む
- ラベル: ファイル名に `stress` または `mood` を含むデータ
- 特徴量: ラベル以外のセンサCSV

## 2.2 日次ラベル生成

ユーザー $u$、日付 $d$ の主観ラベルを $y_{u,d}$ とする。
同日内で複数回答がある場合、日次平均を使う。

必要に応じて3日移動平均ラベルを作る:

$\tilde{y}_{u,d} = \frac{1}{k}\sum_{i=0}^{k-1} y_{u,d-i}, \quad k=\min(3,\text{利用可能日数})$

## 2.3 日次特徴量生成

センサイベントを日単位でカウントし、ユーザー・日付で集約する。
センサー名はユーザーID依存部分を取り除いて正規化する（例: `feature_audio`）。

## 2.4 ローリングウィンドウ化（リーク防止）

窓長を $W$ 日（通常14日）として、予測日 $t$ の特徴量は $[t-W, t-1]$ の履歴のみから作る。

- 目的変数: $y_t$
- 例: `label_prev_mean`, `label_prev_std`, `label_prev_last`, `label_prev_trend`
- センサ特徴: 各センサについて `mean/std/last/ma3/ma7/trend`

`trend` は単回帰の傾き:

$\text{trend}(x_{1:n}) = \arg\min_{a,b}\sum_{i=1}^n (x_i-(a+bi))^2$ の $b$

## 2.5 傾向タイプ（クラスタリング）

ユーザーごとにウィンドウ特徴を平均し、ユーザープロファイル $p_u$ を作る。
その後、標準化した $p_u$ に対して KMeans を適用する。

KMeans 目的関数:

$\min_{\{c_u\}, \{\mu_k\}} \sum_{u} \left\| p_u - \mu_{c_u} \right\|_2^2$

`min_users_per_type` を満たさない小規模クラスタは、最近傍の大規模クラスタへ統合する。
最終タイプは one-hot 特徴 `type_k` としてモデル入力へ追加する。

## 2.6 ユーザー別標準化

学習データでユーザーごとの平均・標準偏差を計算し、特徴量とラベルを標準化する。
未知ユーザーには学習全体統計をフォールバックとして使う。

$z_{u,i} = \frac{x_{u,i}-\mu_u}{\sigma_u}$

## 2.7 不均衡補正（タイプ重み）

タイプ頻度の逆数でサンプル重みを与える。
タイプ $k$ の学習サンプル数を $n_k$ とすると、重みは概ね:

$w_i \propto \frac{1}{n_{t_i}}$

（実装では全体平均重みが1になるよう再スケーリング）

## 3. モデル

比較対象:

1. `baseline_prev_label`: 直前ラベルをそのまま予測
2. `ridge`: Ridge回帰（標準化パイプライン）
3. `random_forest`: RandomForest回帰
4. `ridge_user_std`: ユーザー標準化特徴・ラベルで学習
5. `ridge_residual`: $y - y_{\text{prev}}$ を学習して復元
6. `ridge_type_residual`: 全体Ridgeの残差をタイプ別Ridgeで補正

残差復元の例:

$\hat{y} = \hat{r} + y_{\text{prev}}$

タイプ残差補正の例:

$\hat{y} = \hat{y}_{global} + \hat{r}_{type}$

## 4. 評価設計

## 4.1 Time Split

時系列順に先頭80%を学習、後半20%をテストにする。
将来情報リークを避ける目的。

## 4.2 LOUO（Leave-One-User-Out）

各ユーザー $u$ をテストにし、他ユーザーを学習にする。
未知ユーザーへの汎化性能を測る目的。

## 4.3 指標

真値 $y_i$、予測 $\hat{y}_i$、サンプル数 $N$:

- MAE:
  $\text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|y_i-\hat{y}_i|$
- RMSE:
  $\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2}$
- $R^2$:
  $R^2 = 1-\frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2}$

方向一致率（前回値に対して上がったか下がったか）:

$\text{DirectionAcc} = \frac{1}{N'}\sum_{i=1}^{N'} \mathbf{1}\left[\text{sign}(y_i-y_{prev,i})=\text{sign}(\hat{y}_i-y_{prev,i})\right]$

タイプ平均誤差（macro MAE）:

$\text{MacroMAE} = \frac{1}{K}\sum_{k=1}^{K} \text{MAE}_k$

ここで $K$ はタイプ数、$\text{MAE}_k$ はタイプ $k$ のMAE。

## 5. 出力ファイル

- モデル評価:
  - `data/external/studentlife/studentlife_model_metrics_<target>_<transform>.csv`
  - `data/external/studentlife/studentlife_model_metrics_louo_<target>_<transform>.csv`
  - `data/external/studentlife/studentlife_model_metrics_by_type_<target>_<transform>.csv`
- 予測:
  - `data/external/studentlife/studentlife_predictions_<target>_<transform>.csv`
- タイプ情報:
  - `data/external/studentlife/studentlife_type_profiles_<target>_<transform>.csv`
- 図:
  - `data/external/studentlife/figures/studentlife_model_eval_<target>_<transform>.png`
  - `data/external/studentlife/figures/studentlife_type_eval_<target>_<transform>.png`
  - `data/external/studentlife/figures/studentlife_cluster_profile_<target>_<transform>.png`
  - `data/external/studentlife/figures/studentlife_pred_by_type_<target>_<transform>.png`

## 6. 再現コマンド

```bash
uv run python scripts/run_studentlife_pipeline.py --target stress --target-transform raw --window-days 14 --min-days 7 --n-tendency-types 4 --min-users-per-type 3
uv run python scripts/run_studentlife_pipeline.py --target stress --target-transform ma3 --window-days 14 --min-days 7 --n-tendency-types 4 --min-users-per-type 3
uv run python scripts/plot_studentlife.py --target stress --target-transform raw
uv run python scripts/plot_studentlife.py --target stress --target-transform ma3
```
