# StudentLife モデルの確率的定式化

## 1. 目的

本ドキュメントは、現在の `stress` 推定パイプラインを
確率分布 $p(\cdot)$ と条件付き確率で記述する。
対象は「モデル」「評価」「妥当性」「失敗要因」の4点である。

## 2. 記号

- ユーザー: $u \in \mathcal{U}$
- 日付（時点）: $t \in \mathcal{T}$
- 主観ラベル: $Y_{u,t} \in \mathbb{R}$（例: stress）
- 観測特徴: $X_{u,t} \in \mathbb{R}^d$
- タイプ（クラスタ）: $Z_u \in \{1,\dots,K\}$
- 履歴: $\mathcal{H}_{u,t-1} = \{(X_{u,s},Y_{u,s})\}_{s \le t-1}$

予測は leakage を避けるため、$Y_{u,t}$ を
$\mathcal{H}_{u,t-1}$ のみで推定する。

## 3. データ生成の見方

時系列・個人差を持つ生成過程を次で表す:

$p(\{X_{u,t},Y_{u,t}\}_{u,t}) = \prod_{u \in \mathcal{U}} p(Z_u)\prod_{t \in \mathcal{T}_u} p(X_{u,t}\mid Z_u,\mathcal{H}_{u,t-1})\,p(Y_{u,t}\mid X_{u,t},Z_u,\mathcal{H}_{u,t-1})$

本パイプラインは最終因子
$p(Y_{u,t}\mid X_{u,t},Z_u,\mathcal{H}_{u,t-1})$
を近似する。

## 4. 予測モデルの確率表現

## 4.1 ベースライン（直前値）

`baseline_prev_label` は

$\hat{Y}_{u,t} = Y_{u,t-1}$

に対応する。
確率的には、

$p_{\text{base}}(Y_{u,t}\mid \mathcal{H}_{u,t-1}) = \delta(Y_{u,t}-Y_{u,t-1})$

（$\delta$ はデルタ分布）に相当する。

## 4.2 回帰モデル（Ridge / RF）

Ridge は条件付き平均モデル:

$\hat{m}(x) \approx \mathbb{E}[Y\mid X=x]$

平方損失最小化は、ガウス誤差仮定の負対数尤度最小化に一致する:

$Y = w^\top X + \epsilon,\quad \epsilon \sim \mathcal{N}(0,\sigma^2)$

Ridge は事前分布
$w \sim \mathcal{N}(0,\lambda^{-1}I)$
を置いた MAP 推定と解釈できる。

RandomForest は非線形に
$\mathbb{E}[Y\mid X]$
を近似するノンパラメトリック推定器。

## 4.3 タイプ付きモデル

タイプを潜在離散変数 $Z_u$ とみなすと、

$p(Y\mid X,\mathcal{H}) = \sum_{k=1}^K p(Y\mid X,Z=k,\mathcal{H})\,p(Z=k\mid \mathcal{H})$

現在の実装は hard assignment（$Z_u$ を1つに固定）なので、
$p(Z=k\mid \mathcal{H})$ は one-hot に近似される。

## 4.4 タイプ残差モデル

`ridge_type_residual` は加法分解:

$Y_{u,t} = m_g(X_{u,t}) + r_{Z_u}(X_{u,t}) + \epsilon_{u,t}$

- $m_g$: 全体（global）平均効果
- $r_{Z_u}$: タイプ固有の補正

これは階層モデルの固定効果近似と解釈できる。

## 4.5 ユーザー標準化

ユーザーごとの位置・尺度差を除去する変換:

$\tilde{X}_{u,t} = \frac{X_{u,t}-\mu_u^X}{\sigma_u^X},\quad
\tilde{Y}_{u,t} = \frac{Y_{u,t}-\mu_u^Y}{\sigma_u^Y}$

未知ユーザーでは $(\mu_u,\sigma_u)$ の代わりに
学習全体統計を使う。

## 5. 学習の重み付け（タイプ不均衡補正）

タイプ頻度 $n_k$ に対して重み
$w_i \propto 1/n_{z_i}$
を用いると、目的関数は

$\min_\theta \sum_{i=1}^N w_i\,\ell(y_i,f_\theta(x_i))$

となる。
これは経験分布を
$\hat{p}_{\text{train}}(x,y)$
から、タイプ一様に近い再重み付き分布
$\hat{p}_{\text{reweighted}}(x,y)$
へ近似的に変換する操作である。

## 6. 評価の確率的意味

## 6.1 Time Split

時系列順分割は、同一分布（同一ユーザー群）で将来予測する設定:

$(X,Y)_{\text{train}} \sim p_{\text{past}},\quad
(X,Y)_{\text{test}} \sim p_{\text{future}}$

ただし通常は $p_{\text{past}} \approx p_{\text{future}}$ を期待する。

## 6.2 LOUO

LOUO は未知ユーザー一般化の評価であり、
学習・評価分布のユーザー混合比が異なる:

$p_{\text{train}}(x,y) = \sum_{u \ne u^*} p(x,y\mid u)\,p(u),\quad
p_{\text{test}}(x,y) = p(x,y\mid u^*)$

これは分布シフト（domain shift）下の評価に対応する。

## 6.3 指標とリスク

予測関数 $f$ の真のリスク:

$R(f) = \mathbb{E}_{(X,Y)\sim p_{\text{target}}}[L(Y,f(X))]$

MAE は $L_1$ 損失:

$R_{\text{MAE}}(f)=\mathbb{E}[|Y-f(X)|]$

RMSE は $L_2$ 損失:

$R_{\text{RMSE}}(f)=\sqrt{\mathbb{E}[(Y-f(X))^2]}$

タイプ平均誤差（macro MAE）は
タイプ条件付きリスクの平均:

$R_{\text{macro}}(f)=\frac{1}{K}\sum_{k=1}^K \mathbb{E}[|Y-f(X)|\mid Z=k]$

方向一致率は符号確率:

$\text{DirAcc}=\mathbb{P}\left(\text{sign}(Y-Y_{\text{prev}})=\text{sign}(f(X)-Y_{\text{prev}})\right)$

## 7. 妥当性の数学的主張

「妥当性あり」を主張するには、少なくとも次を示す。

1. ベースライン改善  
   $R(f) < R(f_{\text{base}})$ が Time Split と LOUO の双方で成立
2. 公平性（タイプ偏り抑制）  
   $\max_k R_k(f)$ が許容範囲内、または $R_{\text{macro}}(f)$ 改善
3. 頑健性  
   窓幅やラベル変換を変えても優劣関係が安定

ここで
$R_k(f)=\mathbb{E}[|Y-f(X)|\mid Z=k]$。

## 8. 失敗要因を確率的に説明する

## 8.1 ラベルノイズ

$Y = Y^\star + \eta$（$\eta$ は主観評価ノイズ）とすると、
不可約誤差 $\mathbb{E}[\eta^2]$ が下限を作る。

## 8.2 自己相関優位

$p(Y_t\mid Y_{t-1},X_t) \approx p(Y_t\mid Y_{t-1})$
なら、外部特徴 $X_t$ の追加利得は小さい。
`ma3` で baseline が強いのはこの状況に整合する。

## 8.3 ユーザー間分布シフト

$p(X,Y\mid u)$ がユーザーで大きく異なると、
LOUO で
$R_{\text{test}}(f)$
が上昇する。

## 8.4 タイプ内異質性

同一タイプでも
$p(Y\mid X,Z=k,u)$
がユーザーごとに異なると、
タイプ残差モデルは過小適合/過学習を起こしうる。

## 9. 今後の数理的改善案

1. ソフトクラスタ化  
   $p(Z=k\mid X)$ を確率で持ち、混合専門家モデルへ拡張
2. 階層ベイズ  
   $w_u \sim \mathcal{N}(w_{\text{type}(u)},\Sigma)$ で個人差を連続表現
3. 分布頑健最適化  
   $\sup_{q\in\mathcal{Q}} \mathbb{E}_q[L]$ を最小化して LOUO 耐性を高める

## 10. 実務での最終判断

現状の結果は次の確率的解釈になる。

1. 同一ユーザー将来予測（Time Split）では、条件付き平均推定が一定有効
2. 未知ユーザー分布（LOUO）では、依然として
   $p(Y_t\mid Y_{t-1})$ に近いベースラインが強い
3. よって、現段階は「部分妥当」。
   運用時はタイプ別リスク管理とフォールバックを併用するのが妥当
