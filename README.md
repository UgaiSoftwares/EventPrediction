# EventPrediction

## データの準備（#1）

JDK 21 を用意し、[KGRC4SI-RDF 5.0.0](https://github.com/KnowledgeGraphJapan/KGRC-RDF/tree/5.0.0) の `RDF` と `Program` ディレクトリを展開する。データは Shusaku Egami らによる VirtualHome2KG データセットで、ライセンスは [CC BY 4.0](https://github.com/KnowledgeGraphJapan/KGRC-RDF/blob/5.0.0/LICENSE)。

```sh
./gradlew installDist
build/install/EventPrediction/bin/EventPrediction split /path/to/KGRC-RDF split.tsv 42
```

既定は学習 100 件・評価 20 件。末尾に件数を指定して変更できる。`Program/<カテゴリ>/program/<scene>/<スクリプト>.txt` と RDF ファイル名を照合し、定義済みカテゴリを均等に巡回する。照合できないファイルは `Unknown` として記録する。公開タグにはシナリオ RDF が 706 件とカテゴリディレクトリが 12 件あり、論文の 704 件・7 カテゴリの抽出条件との差を実験記録に残す。

同一シナリオ名のシーン・連番違いと同一 SHA-256 の RDF が分割をまたがないようにする。マニフェストには ID、カテゴリ、グループ、分割、相対パス、SHA-256、seed を保存する。CLI はカテゴリ別件数を標準出力に表示する。

## アクション中心グラフへの変換（#2）

```sh
./gradlew installDist
build/install/EventPrediction/bin/EventPrediction convert input.ttl graph.tsv
```

イベントノードは行動でラベル付けし、時系列の `nextEvent` と対象への辺を保持する。複数行動はソートした複合ラベルにし、行動が欠けているイベントは文脈ノードにする。対象はイベント直前の状態を採用し、直後に別状態へ移ったときはその状態への辺も追加する。状態の対応がない対象は元のオブジェクト ID を使う。TSV のノード行には内部 ID、種別、ラベル、元 RDF の識別子があり、後ろの 2 フィールドは Base64 URL 形式で格納する。

## Walk と学習・評価コーパス（#3）

```sh
build/install/EventPrediction/bin/EventPrediction prepare /path/to/KGRC-RDF split.tsv corpus 42 4 100
```

jRDF2Vec 1.2 のトリプル索引を使用し、前後方向の隣接辺から Kotlin の seed 付き乱数で Walk を選ぶ。逆向き述語には `^` を付ける。同じ辺の直後の折り返しを除き、続行できなければ打ち切る。深さは辺数を指定する。マスク数は対象数の 20% を四捨五入し、対象がある場合は最低 1 件。学習時は対象を含む Walk ごとに 5 回抽出し、評価時はグラフ中の欠損対象を決めてから同一 ID の全出現をマスクする。設定と学習、評価入力、正解を別ファイルに保存する。

## DJL で BERT を学習（#4）

```sh
build/install/EventPrediction/bin/EventPrediction train corpus/train.tsv checkpoint
build/install/EventPrediction/bin/EventPrediction fill checkpoint 'ACTION:walk' 'REL:mainObject' '[MASK]'
```

DJL の BERT エンコーダーと PyTorch エンジンを使用する。既定の実行デバイスは CPU。初回に対応するネイティブライブラリを DJL が取得する場合がある。語彙は学習 Walk の入力と正解のみから構築する。任意の Java properties ファイルを第 4 引数に指定すると、`length`、`width`、`heads`、`layers`、`batch`、`epochs`、`learningRate`、`seed` を変更できる。設定、語彙、学習ログとモデルをチェックポイントディレクトリに保存する。

## 3 Walk による予測（#5）

```sh
build/install/EventPrediction/bin/EventPrediction predict checkpoint corpus predictions.tsv
```

欠損ノードを含む先頭の異なる Walk を最大 3 本選び、対象の最初の位置を保持して各 Walk を切り詰め、区切りトークン付きで連結する。各 Walk は対象の最初の位置から同じ種別の候補に 1 票を投じる。同票は先頭の票を優先する。Walk が 1〜2 本しかない場合はその票を用い、0 本の場合は予測不能とする。`targets.tsv` はグラフ ID・ノード ID・種別のみを含み、予測コマンドは `truth.tsv` を読み込まない。

## Hits@1 と再実行（#6）

一つのマニフェストから `prepare` で生成したコーパスを使い回すと、各試行で同じ学習・評価分割と欠損位置を使える。以下は既定の seed 42〜46 で学習から評価まで実行する。

```sh
OMP_NUM_THREADS=2 build/install/EventPrediction/bin/EventPrediction experiment corpus experiment-results
build/install/EventPrediction/bin/EventPrediction evaluate corpus/truth.tsv predictions.tsv checkpoint/vocabulary.txt
```

`results.tsv` に各 seed の全体・行動・対象物の Hits@1、学習時間、推論・評価を含む時間と 5 回平均を出力する。未知語や予測できなかった対象も分母に含まれる。

## 比較実験（#7）

```sh
OMP_NUM_THREADS=2 build/install/EventPrediction/bin/EventPrediction baselines corpus baseline-results 42 5
```

同じ学習 Walk と評価対象を使い、TransE、ComplEx、CBOW、Skip-gram を評価する。TransE・ComplEx は Kotlin の負例サンプリングによる学習、CBOW・Skip-gram は Kotlin の単語埋め込みと DJL の head・tail 別 32 層全結合ネットワークを使う。TransE のスコアは二乗 L2 距離を使う。評価対象に隣接する最初の可視リンクをクエリとし、相手ノードと述語を学習で観測済みの場合に、学習語彙の同種候補を順位付けする。基準は BERT と同じ対象単位の Hits@1。結果は `comparison.tsv` に出力する。

### KGRC4SI-RDF 5.0.0 での結果

分割 seed とコーパス seed はともに 42、Walk の深さは 4、BERT の学習 seed は 42〜46、各 3 epoch。分割マニフェストの SHA-256 は `85533b9d7db4d7b7b111dd0ce571b99e66f5dbb208ecdd19c07522cdf4403a87`。評価対象は行動 40 件・対象物 43 件。CPU 上で BERT を学習し、比較手法も同じ対象で各 5 回評価した。

| 手法 | seed 42 | 43 | 44 | 45 | 46 | 平均 Hits@1 | 論文 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BERT | 0.253 | 0.373 | 0.301 | 0.253 | 0.361 | 0.308 | 0.82 |
| TransE | 0.120 | 0.145 | 0.145 | 0.133 | 0.133 | 0.135 | 0.43 |
| ComplEx | 0.120 | 0.157 | 0.169 | 0.157 | 0.133 | 0.147 | 0.52 |
| CBOW | 0.012 | 0.036 | 0.036 | 0.036 | 0.024 | 0.029 | 0.48 |
| Skip-gram | 0.000 | 0.181 | 0.000 | 0.024 | 0.000 | 0.041 | 0.38 |

BERT の学習は各回約 52〜53 秒（ログの作成・更新時刻から計測）。論文の元の分割、Walk 生成の条件、モデル構成の詳細は入手できておらず、上表の論文列は別条件の参照値。比較実装では OpenKE の代わりに Kotlin で TransE・ComplEx を学習し、CBOW・Skip-gram の予測器も DJL で構成した。

## GPU での計測

CUDA 対応の DJL PyTorch ネイティブライブラリを使用する。この環境では NVIDIA RTX 6000 Ada と PyTorch 2.5.1 / CUDA 12.4 の組み合わせを使用した。

```sh
CUDA_VISIBLE_DEVICES=3 EVENT_PREDICTION_DEVICE=gpu \
  PYTORCH_VERSION=2.5.1 PYTORCH_FLAVOR=cu124 \
  build/install/EventPrediction/bin/EventPrediction experiment corpus gpu-results
```

`gpu` はプロセスから見える最初の GPU を指す。`gpu:N` で可視 GPU の番号を指定できる。同じ指定は `train`、`fill`、`predict` と、`baselines` の DJL 全結合ネットワークにも適用される。要求した GPU が使えない場合はエラーを返す。

`train_seconds` は学習データの読み込みからモデル保存までの実時間。`end_to_end_seconds` は推論と Hits@1 の評価も含む。

同じ 50,000 件のマスク済み学習 Walk（3 epoch、バッチ 64）を RTX 6000 Ada 1 枚で学習した。

| seed | 学習（秒） | 推論・評価込み（秒） |
| ---: | ---: | ---: |
| 42 | 22.129 | 22.327 |
| 43 | 17.357 | 17.497 |
| 44 | 16.985 | 17.121 |
| 45 | 16.759 | 16.890 |
| 46 | 16.837 | 16.964 |
| 平均 | 18.013 | 18.160 |

最初の試行は同じ JVM での CUDA 初期化を含む。既定設定の GPU 上での平均 Hits@1 は 0.280（評価対象 83 件）。

## GPU でのハイパーパラメータ探索

元の学習 100 グラフをシナリオ単位で学習 80・検証 20 に分けた。元の評価 20 グラフは設定の選定に使わず、採用設定を学習 100 グラフで再学習した後に評価した。探索コーパスは seed 42、最大深さ 4 辺、グラフ当たり 100 Walk。検証対象は 75 件。論文では Walk 数が指定されているが、深さは記載されていない。

| 埋め込み幅 | 層 | epoch | 学習率 | 検証 Hits@1 (42) | 43 | 44 | 3 回平均 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2 | 3 | 0.001 | 0.347 | 0.360 | 0.373 | 0.360 |
| 32 | 2 | 10 | 0.001 | 0.440 | | | |
| 32 | 2 | 10 | 0.0005 | 0.387 | | | |
| 64 | 2 | 8 | 0.001 | 0.453 | | | |
| 64 | 2 | 8 | 0.002 | 0.493 | 0.480 | 0.493 | 0.489 |
| **64** | **3** | **8** | **0.001** | **0.467** | **0.507** | **0.493** | **0.489** |

seed 42 の上位 2 構成と既定設定を seed 43・44 で追加評価した。上位 2 構成は 3 回の合計で 110/225 件の正解となったため、事前に指定した構成名の辞書順により、3 層の構成を採用した。ヘッド数は 4、バッチサイズは 64 で固定した。

検証用には元の学習マニフェストから以下のグループを移した。再作成したマニフェストの SHA-256 は `da86424a23c502a9b70d695ad4b180c9612029e0a6ae10e0ffc15949749366b3`。

```text
Clean_fridge
Clean_sofa
Drink_alcohol
Fall_while_standing_quietly
Get_out_of_bed
Hand_washing
LegOpp
Put_away_groceries_from_fridge
Read_textbook
Workout
Write_notes
```

採用設定で元のコーパスを評価するコマンドは以下のとおり。

```sh
CUDA_VISIBLE_DEVICES=3 EVENT_PREDICTION_DEVICE=gpu \
  PYTORCH_VERSION=2.5.1 PYTORCH_FLAVOR=cu124 \
  build/install/EventPrediction/bin/EventPrediction experiment corpus gpu-tuned-results config/bert-gpu-tuned.properties
```

深さ 4 辺での最終評価では、83 対象に対して次の Hits@1 を得た。

| 設定 | 42 | 43 | 44 | 45 | 46 | 平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU 既定 | 0.289 | 0.265 | 0.277 | 0.289 | 0.277 | 0.280 |
| 幅・層・学習率・epoch の探索後 | 0.386 | 0.398 | 0.434 | 0.446 | 0.386 | 0.410 |

深さとエポック数を比較する場合は、`prepare` の深さ引数で検証コーパスを作り直す。以下の例では設定ファイルで `epochs=12` とし、同一の学習中に 3・5・8 epoch 時点のモデルを保存する。12 epoch 時点のモデルはチェックポイントディレクトリ直下に保存される。

```sh
build/install/EventPrediction/bin/EventPrediction train corpus/train.tsv checkpoint sweep.properties 3,5,8
```

### Walk の最大深さとエポック数の追加探索

埋め込み幅 64・3 層・学習率 0.001 に固定し、最大深さ 2、3、4、6 辺とエポック数 3、5、8、12 を組み合わせた。各深さで同じ 75 件をマスクし、モデルの入力長上限は 32 トークンのままにした。各 Walk は上限に収まるよう対象位置の前後で切り詰める。以下は seed 42 での検証 Hits@1。

| 最大深さ | 3 epoch | 5 epoch | 8 epoch | 12 epoch |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.387 | 0.413 | 0.493 | 0.507 |
| 3 | 0.387 | 0.453 | 0.480 | 0.480 |
| 4 | 0.373 | 0.480 | 0.467 | 0.520 |
| 6 | 0.400 | 0.507 | 0.493 | 0.520 |

| 最大深さ | epoch | seed 42 | 43 | 44 | 検証平均 Hits@1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 12 | 0.520 | 0.467 | 0.507 | 0.498 |
| 6 | 12 | 0.520 | 0.400 | 0.400 | 0.440 |

検証 3 回の平均で深さ 4 辺・12 epoch を選んだ。比較対象の深さ 4 辺・8 epoch は 0.489。深さ 4 辺で生成した元の学習・評価コーパスを再使用する。

```sh
CUDA_VISIBLE_DEVICES=3 EVENT_PREDICTION_DEVICE=gpu \
  PYTORCH_VERSION=2.5.1 PYTORCH_FLAVOR=cu124 \
  build/install/EventPrediction/bin/EventPrediction experiment corpus gpu-depth-epoch-results config/bert-gpu-depth-epoch.properties
```

元の評価 20 グラフ（83 対象）での最終結果。各 seed を専用の JVM で実行したため、各回の学習時間には CUDA 初期化とモデル保存を含む。

| seed | Hits@1 | 学習（秒） | 推論・評価込み（秒） |
| ---: | ---: | ---: | ---: |
| 42 | 0.434 | 106.64 | 106.85 |
| 43 | 0.446 | 105.82 | 106.03 |
| 44 | 0.361 | 103.49 | 103.70 |
| 45 | 0.434 | 105.65 | 105.85 |
| 46 | 0.373 | 105.98 | 106.19 |
| 平均 | 0.410 | 105.52 | 105.72 |

### BERT サイズの探索

Walk の最大深さ 4 辺、8 epoch、attention head 4、バッチ 64、学習率 0.001 を固定し、埋め込み幅と層数を変更した。同じ検証対象 75 件を使用した。表は seed 42 での検証結果。モデルファイルのサイズは学習後の DJL パラメータファイルの実測値。

| 幅 | 層 | 検証 Hits@1 | 学習（秒） | パラメータファイル（MiB） |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 2 | 0.387 | 42.24 | 0.14 |
| 32 | 3 | 0.413 | 57.74 | 0.19 |
| 32 | 4 | 0.360 | 75.96 | 0.24 |
| 64 | 2 | 0.453 | 42.13 | 0.48 |
| 64 | 3 | 0.467 | 58.79 | 0.67 |
| 64 | 4 | 0.493 | 79.33 | 0.87 |
| 128 | 2 | 0.493 | 43.86 | 1.77 |
| 128 | 3 | 0.480 | 59.31 | 2.53 |
| 128 | 4 | 0.587 | 77.20 | 3.29 |

| 幅 | 層 | seed 42 | 43 | 44 | 検証平均 Hits@1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 3 | 0.467 | 0.507 | 0.493 | 0.489 |
| 64 | 4 | 0.493 | 0.493 | 0.453 | 0.480 |
| 128 | 4 | 0.587 | 0.440 | 0.453 | 0.493 |

seed 42 の上位 2 構成を seed 43 と 44 で追加評価した。同点の次点は幅が小さい方を選んだ。幅 128・4 層の検証平均が現行設定の幅 64・3 層を上回った差は、延べ 225 件で正解 1 件分。幅 128・4 層を最終評価の候補に選んだ。

```sh
CUDA_VISIBLE_DEVICES=3 EVENT_PREDICTION_DEVICE=gpu \
  PYTORCH_VERSION=2.5.1 PYTORCH_FLAVOR=cu124 \
  build/install/EventPrediction/bin/EventPrediction experiment corpus gpu-size-results config/bert-gpu-size-sweep.properties
```

元の評価 20 グラフの 83 対象に対する結果。

| 幅・層 | seed 42 | 43 | 44 | 45 | 46 | 平均 Hits@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64・3 | 0.386 | 0.398 | 0.434 | 0.446 | 0.386 | 0.410 |
| 128・4 | 0.494 | 0.434 | 0.398 | 0.494 | 0.458 | 0.455 |

幅 128・4 層の学習時間は RTX 6000 Ada 1 枚で平均 93.81 秒。各回の CUDA 初期化とモデル保存を含む。既存設定に対する平均 Hits@1 の差は +0.046。

### 学習時のマスク方法

`prepare` の最後の引数に、学習用のマスク率と選び方を指定できる。

```sh
build/install/EventPrediction/bin/EventPrediction prepare /path/to/KGRC-RDF split.tsv corpus-balanced 42 4 100 0.35 balanced
```

- `position` は Walk 内の対象位置を一様に選ぶ。既定設定は `position`、マスク率 0.20。
- `node` は Walk 内の対象ノード ID を一様に選び、その ID の出現をすべて隠す。マスク率はユニークな対象ノード数に適用する。
- `balanced` は行動と対象物を交互に選ぶ。先に選ぶ種別を乱数で決め、片方の種別が尽きたら残りから選ぶ。

どの方法も Walk ごとに 5 通りを生成する。評価側は従来どおり対象ノードを約 20% 隠し、学習側の引数は評価側に適用しない。

幅 128・4 層、8 epoch、Walk の最大深さ 4 辺で、同じ検証対象 75 件を比較した。各候補のマスク済み Walk は 40,000 行。学習は各マスク位置に対して損失を計算するため、マスク率によって教師ラベル総数と更新回数が異なる。評価入力、対象一覧、正解は全候補でバイト単位で一致することを確認した。

| 学習マスク | 教師ラベル数 | 検証 Hits@1 (seed 42) | 学習（秒） |
| --- | ---: | ---: | ---: |
| 位置 20% | 40,000 | 0.587 | 77.20 |
| 位置 35% | 64,385 | 0.507 | 114.25 |
| 位置 50% | 100,280 | 0.520 | 188.48 |
| ノード 20% | 42,374 | 0.480 | 82.38 |
| 種別交互 35% | 64,385 | 0.520 | 126.24 |

上位の変更案 2 件を seed 43・44 でも検証した。

| 学習マスク | seed 42 | 43 | 44 | 検証平均 Hits@1 |
| --- | ---: | ---: | ---: | ---: |
| 位置 20% | 0.587 | 0.440 | 0.453 | 0.493 |
| 位置 50% | 0.520 | 0.440 | 0.507 | 0.489 |
| 種別交互 35% | 0.520 | 0.480 | 0.493 | 0.498 |

種別交互 35% を検証結果から選び、元の評価 20 グラフ（83 対象）で各 5 回を比較した。

| 学習マスク | 42 | 43 | 44 | 45 | 46 | 平均 Hits@1 | 平均学習（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 位置 20% | 0.494 | 0.434 | 0.398 | 0.494 | 0.458 | 0.455 | 93.81 |
| 種別交互 35% | 0.458 | 0.446 | 0.410 | 0.506 | 0.386 | 0.441 | 147.44 |

種別交互 35% の位置 20% に対する平均 Hits@1 の差は -0.014。
