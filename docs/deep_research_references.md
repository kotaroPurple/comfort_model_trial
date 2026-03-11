# Deep Research 参考文献まとめ

本ファイルは、今回のSRH/主観的健康感モデリングで参照した主要ソースを、
`タイトル / リンク / 重要情報` の形で整理したものです。

## 1. 共有された Deep Research

| タイトル | リンク | 重要情報 |
|---|---|---|
| Deep Research共有ページ | https://chatgpt.com/share/69abe23f-9c04-8007-8324-1ab75d01815b | 調査の出発点。SRHと環境・バイタル・行動データの関連探索、利用可能データセット候補の整理に使用。 |

## 2. StudentLife（時系列主観指標の中心データ）

| タイトル | リンク | 重要情報 |
|---|---|---|
| StudentLife Dataset | https://studentlife.cs.dartmouth.edu/dataset/ | センサ、EMA、survey、education を含む公開データセット。今回の時系列推定（stress/mood）の主データ。 |
| StudentLife Study – Dataset Details | https://studentlife.cs.dartmouth.edu/datasets.html | 2013 studyの規模・期間・変数概要（例: 10週間、48名）と後続研究情報を確認。 |
| StudentLife: Assessing Mental Health, Academic Performance and Behavioral Trends of College Students using Smartphones (UbiComp 2014) | https://www.cs.dartmouth.edu/~xia/publication/ubicomp14-studentlife/ | StudentLifeの代表論文。スマホ受動センシングと主観・学業指標の関連、時系列変化の基本知見を提供。 |
| 同論文メタ情報（DOI） | https://maplab.stanford.edu/publications/smartphone/studentlife-assessing-mental-health-academic-performance-and-behavioral | DOI `10.1145/2632048.2632054` を確認。引用情報整備に利用。 |

## 3. SRH × 環境データ（補助分析で利用）

| タイトル | リンク | 重要情報 |
|---|---|---|
| CDC BRFSS Annual Survey Data | https://www.cdc.gov/brfss/annual_data/annual_data.htm | SRH（GENHLTH）を含む州別大規模調査。個票から poor/fair 健康割合を作成して環境変数と統合。 |
| EPA AirData Download Files | https://aqs.epa.gov/aqsweb/airdata/download_files.html | PM2.5 (`daily_88101_<year>.zip`) を取得。BRFSS州月パネルへの環境曝露として使用。 |
| EPA: Obtaining AQS Data | https://www.epa.gov/aqs/obtaining-aqs-data | AirData/AQS API の取得経路と仕様確認に使用。 |
| NOAA NCEI Climate at a Glance (Statewide Time Series) | https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/statewide/time-series/ | 州別・月別気温系列を取得。BRFSSパネルへ気温共変量として結合。 |

## 4. このプロジェクトでの位置づけ

1. `StudentLife` は「同一人物の短期時系列推定」を検証する主軸。
2. `BRFSS + EPA + NOAA` は「集団レベルSRHと環境要因」の補助的検証軸。
3. 両軸を組み合わせ、最終的に `Global -> Type-aware -> Personal` の設計に接続する。

## 5. 引用時メモ

- StudentLife論文を学術引用する場合は DOI `10.1145/2632048.2632054` を併記する。
- BRFSS, EPA, NOAA は更新されるため、取得日と対象年を明記する。
