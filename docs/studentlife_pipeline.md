# StudentLife Pipeline: 目的と実施内容

## 1. 目的

このプロジェクトの目的は、`SRH/主観的健康感` の代理として扱える主観指標
（まず `stress`）を、環境・行動・バイタル由来の時系列特徴から推定することです。

サービス設計上の前提として、以下を目指しました。

1. 初期は全体モデルで推定する
2. その中間として「傾向タイプ（例: 睡眠重視/活動重視）」を導入する
3. 将来は個人データ蓄積後に個人最適化へ移行する

## 2. データ配置

- ルート: `data/raw/studentlife/`
- 読み込み対象: `*.csv` と `*.json`（再帰探索）
- ラベル: ファイル名に `stress` または `mood` を含むデータ
- 特徴量: それ以外のセンサCSVを日次カウント集約

## 3. これまでに実施したこと

### Phase A: 基本時系列推定

1. 日次ラベル・日次特徴量を構築
2. 14日ローリングウィンドウ（リーク防止で `t-1` まで）を作成
3. `baseline_prev_label`, `ridge`, `random_forest` を比較

### Phase B: 評価設計の強化

1. Time Split 評価に加えて `LOUO`（Leave-One-User-Out）を追加
2. 指標を `MAE/RMSE/R2` に加えて `direction_acc`（変化方向一致率）を追加

### Phase C: 個人差モデリング

1. ユーザー別標準化（train統計のみ使用）
2. `ridge_user_std`（ユーザー標準化Ridge）
3. `ridge_residual`（直前値に対する残差学習）

### Phase D: 傾向タイプ導入（GlobalとPersonalの中間）

1. ユーザー傾向クラスタリング（KMeans）で `tendency_type` 付与
2. モデル特徴量に `type one-hot` を追加
3. `type別MAE` を time split / LOUO の両方で出力

### Phase E: 高誤差タイプ対策（実装済み）

1. 小規模クラスタ統合: `min_users_per_type` を導入して不安定タイプを統合
2. タイプ内残差補正: `ridge_type_residual` を追加
3. タイプ不均衡重み: `1/type_frequency` 重みで学習
4. 指標追加: `macro_mae`（タイプ平均MAE）

## 4. 現時点で分かったこと

1. `stress_raw` は `ridge_user_std` が最良（同一ユーザー内推定は改善）
2. `stress_ma3` は `baseline_prev_label` が最良（自己相関が非常に強い）
3. タイプ導入により「当てやすいタイプ/難しいタイプ」の可視化は可能になった
4. ただし未知ユーザー汎化（LOUO）では baseline 優位な場面がまだ残る
5. `ridge_type_residual` は現構成では改善せず、過学習または信号不足の可能性が高い

## 5. 実行コマンド

学習（14日窓、最小7日、4クラスタ、最小クラスタ人数3）:

```bash
uv run python scripts/run_studentlife_pipeline.py --target stress --target-transform raw --window-days 14 --min-days 7 --n-tendency-types 4 --min-users-per-type 3
uv run python scripts/run_studentlife_pipeline.py --target stress --target-transform ma3 --window-days 14 --min-days 7 --n-tendency-types 4 --min-users-per-type 3
```

可視化:

```bash
uv run python scripts/plot_studentlife.py --target stress --target-transform raw
uv run python scripts/plot_studentlife.py --target stress --target-transform ma3
```

## 6. 主要出力

- 推定/評価
  - `data/external/studentlife/studentlife_model_metrics_<target>_<transform>.csv`
  - `data/external/studentlife/studentlife_model_metrics_louo_<target>_<transform>.csv`
  - `data/external/studentlife/studentlife_model_metrics_by_type_<target>_<transform>.csv`
  - `data/external/studentlife/studentlife_predictions_<target>_<transform>.csv`
- クラスタ
  - `data/external/studentlife/studentlife_type_profiles_<target>_<transform>.csv`
- 図
  - `data/external/studentlife/figures/studentlife_model_eval_<target>_<transform>.png`
  - `data/external/studentlife/figures/studentlife_type_eval_<target>_<transform>.png`
  - `data/external/studentlife/figures/studentlife_cluster_profile_<target>_<transform>.png`
  - `data/external/studentlife/figures/studentlife_pred_by_type_<target>_<transform>.png`
