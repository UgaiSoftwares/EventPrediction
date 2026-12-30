# EventPrediction

このリポジトリは、論文 [Event Prediction in Event-Centric Knowledge Graphs Using BERT](https://ieeexplore.ieee.org/document/10475659)（IEEE ICSC 2024）の参照実装と、論文の結果を再現するための実験プログラムを提供します。Kotlin/JVM で実装しており、生活行動の RDF グラフから欠損した行動ラベルと対象物ラベルを予測します。

パラメータ探索の設定、seed 別の測定値、追加実験の記録は [EXPERIMENTS.md](EXPERIMENTS.md) にまとめています。

## KGRC4SI-RDF 5.0.0 での結果

分割 seed とコーパス seed はともに 42、Walk の深さは 4、BERT の学習 seed は 42〜46、各 3 epoch。分割マニフェストの SHA-256 は `85533b9d7db4d7b7b111dd0ce571b99e66f5dbb208ecdd19c07522cdf4403a87`。評価対象は行動 40 件・対象物 43 件。CPU 上で BERT を学習し、比較手法も同じ対象で各 5 回評価した。全体・行動・オブジェクトの Hits@1 は seed 42〜46 の平均。

| 手法 | 全体 Hits@1 | 行動 Hits@1 | オブジェクト Hits@1 | 論文（全体） |
| --- | ---: | ---: | ---: | ---: |
| BERT | 0.308 | 0.410 | 0.214 | 0.82 |
| TransE | 0.135 | 0.220 | 0.056 | 0.43 |
| ComplEx | 0.147 | 0.280 | 0.023 | 0.52 |
| CBOW | 0.029 | 0.020 | 0.037 | 0.48 |
| Skip-gram | 0.041 | 0.075 | 0.009 | 0.38 |

BERT の学習は各回約 52〜53 秒（ログの作成・更新時刻から計測）。論文の元の分割、Walk 生成の条件、モデル構成の詳細は入手できておらず、上表の論文列は別条件の参照値。比較実装では OpenKE の代わりに Kotlin で TransE・ComplEx を学習し、CBOW・Skip-gram の予測器も DJL で構成した。

## 探索後のベストスコア

初期評価と同じ学習 100 グラフ・評価 20 グラフの 83 対象を使用し、seed 42〜46 の平均 Hits@1 を記載しています。探索で選んだ設定が識別用の検証分割で上回っても、この表では元の評価分割で実際に得たスコアを使っています。

| 手法 | 全体 Hits@1 | 行動 Hits@1 | オブジェクト Hits@1 | 設定の概要 |
| --- | ---: | ---: | ---: | --- |
| BERT（参照 CLI） | 0.641 | 0.725 | 0.563 | 幅 256・6 層・4 attention heads・8 epoch・学習率 0.0005。学習・推論ともに深さ 4、位置単位マスク 20%。最大 5 Walk の候補確率を平均 |
| TransE | 0.135 | 0.220 | 0.056 | 初期設定の 200 次元、学習率 0.05、30 epoch、head・tail 各側で負例候補を 1 回抽出 |
| ComplEx | 0.157 | 0.265 | 0.056 | 実部と虚部を合わせて 100 次元、学習率 0.05、90 epoch、head・tail 各側で負例候補を 1 回抽出。[設定](config/complex-validation-best.properties) |
| CBOW | 0.157 | 0.325 | 0.000 | 200 次元、文脈窓は左右 1 トークン、全結合 32 層、隠れ幅 64。[設定](config/cbow-validation-best.properties) |
| Skip-gram | 0.181 | 0.365 | 0.009 | 200 次元、文脈窓は左右 4 トークン、全結合 2 層、隠れ幅 64。[設定](config/skip-gram-validation-best.properties) |

TransE の検証 1 位は元の評価で 0.118 だったため、表には初期設定を載せています。[探索の詳細](EXPERIMENTS.md)

## 追加実験

論文の再現実験に加え、欠損ノードの周囲の部分グラフを直接入力する手法と、参照 BERT の推論時に使う Walk の集約方法を変更した手法を評価しました。以下は上の表と同じ評価 20 グラフ・83 対象における seed 42〜46 の平均です。

| 手法 | 全体 Hits@1 | 行動 Hits@1 | オブジェクト Hits@1 | 設定の概要 |
| --- | ---: | ---: | ---: | --- |
| 部分グラフ | **0.778** | 0.915 | 0.651 | 欠損ノードの周囲 2 辺、最大 24 ノード。関係種別と向きを保持し、幅 64・12 epoch・Adam 学習率 0.001 で学習 |
| BERT（推論の試作） | **0.651** | 0.740 | 0.567 | 参照 BERT で最大 10 Walk を個別に推論し、各 Walk の最大候補確率を重みにして集約 |

通常の `predict` は最大 5 Walk を使います。

全 706 グラフをシナリオ単位で 2 分割し、同じ欠損 2,897 件を評価した別実験では、部分グラフが **0.777**、BERT は参照 CLI が **0.393**、最大 10 Walk の試作が **0.399** でした。[全件評価の記録](EXPERIMENTS.md#公開データ全件での-bert-評価)

### 埋め込みベースの手法で最大 5 本の Walk を利用

探索後のベストスコア表と同じ設定・評価分割（行動 40 件、オブジェクト 43 件）を使い、CPU で seed 42〜46 の Hits@1 を比較しました。従来方式では最初にスコア化できる 1 本を使います。試作では、欠損ノードを含む重複のない Walk を生成順に最大 5 本選びます。各 Walk で最初に見つかったスコア化可能な隣接リンクを使い、予測対象と同じ種別の候補内で softmax を取り、Walk 間で確率を平均します。

| 手法 | 全体（1 本） | 行動（1 本） | オブジェクト（1 本） | 全体（最大 5 本） | 行動（最大 5 本） | オブジェクト（最大 5 本） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TransE | 0.135 | 0.220 | 0.056 | 0.173 | 0.275 | 0.079 |
| ComplEx | 0.157 | 0.265 | 0.056 | 0.193 | 0.330 | 0.065 |
| CBOW | 0.157 | 0.325 | 0.000 | 0.157 | 0.325 | 0.000 |
| Skip-gram | 0.181 | 0.365 | 0.009 | 0.181 | 0.375 | 0.000 |

## CLI の使い方

JDK 21 を用意し、[KGRC4SI-RDF 5.0.0](https://github.com/KnowledgeGraphJapan/KGRC-RDF/tree/5.0.0) の `RDF` と `Program` ディレクトリを展開します。データは Shusaku Egami らの VirtualHome2KG データセットです。[CC BY 4.0 ライセンス](https://github.com/KnowledgeGraphJapan/KGRC-RDF/blob/5.0.0/LICENSE)

### データ分割とコーパス生成

```sh
./gradlew installDist
app=build/install/EventPrediction/bin/EventPrediction
dataset=/path/to/KGRC-RDF

"$app" split "$dataset" split.tsv 42 100 20
"$app" prepare "$dataset" split.tsv corpus 42 4 100 0.2 position
```

`split` は同じシナリオや同一チェックサムの RDF が両側に入らないように分割します。`prepare` の末尾は seed、最大 Walk 深さ、グラフあたりの Walk 数、学習側のマスク率、方式の順です。方式は `position`、`node`、`balanced` から選べます。評価側のマスク率は 20% で、入力と正解は別ファイルです。個別 RDF の変換には `"$app" convert input.ttl graph.tsv` を使います。

### BERT の学習・推論・評価

```sh
"$app" train corpus/train.tsv checkpoint
"$app" predict checkpoint corpus predictions.tsv
"$app" evaluate corpus/truth.tsv predictions.tsv checkpoint/vocabulary.txt

# 学習から評価までを seed 42〜46 で実行
"$app" experiment corpus bert-results
```

`train` と `experiment` は Java properties 形式の設定を受け取ります。[参照モデルの設定](config/bert-gpu-extended-size.properties)。既定の EarlyStop は平均学習損失が 0.001 を超えて改善しない状態が 2 epoch 続くと終了し、最小損失のモデルを残します。表の固定 epoch の実験を再現するには、設定のコピーに `earlyStopPatience=0` を追加します。`predict` の末尾に `paper` を付けると論文方式の 3 Walk 連結・多数決を使います。`experiment corpus output settings.properties 5 paper` でも指定できます。

単一のマスクを補う例は `"$app" fill checkpoint 'ACTION:walk' 'REL:mainObject' '[MASK]'` です。

### PyTorch 2.16.0 を使う（Linux x86-64）

DJL 0.41.0 に対応する JNI を、使用する公式 LibTorch 2.16.0 に対してビルドします。JDK 21 を `JAVA_HOME` に設定し、Git、CMake、C++ コンパイラを用意してください。JNI のビルド手順は [TUGraph PR #423](https://github.com/takanori-ugai/TUGraph/pull/423) に基づきます。

```bash
flavor=cpu                            # NVIDIA GPU では cu132
curl -fL -o libtorch.zip "https://download.pytorch.org/libtorch/${flavor}/libtorch-shared-with-deps-2.16.0%2B${flavor}.zip"
unzip -q libtorch.zip -d pytorch216
libtorch="$PWD/pytorch216/libtorch"
./scripts/build-pytorch-2.16-jni.sh "$flavor" "$libtorch"
export PYTORCH_LIBRARY_PATH="$libtorch/lib"
export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:+$JAVA_TOOL_OPTIONS }-DPYTORCH_VERSION=2.16.0 -DPYTORCH_FLAVOR=$flavor"
export EVENT_PREDICTION_DEVICE=cpu   # NVIDIA GPU では gpu:0
EVENT_PREDICTION_TEST_PYTORCH_VERSION=2.16.0 ./gradlew test --rerun --tests eventprediction.PyTorchRuntimeTest
```

GPU では、CUDA 13.2 と互換性のある NVIDIA ドライバーを用意し、JNI のビルド前に CUDA Toolkit の `nvcc` を `PATH` に追加してください。CUDA 13.1 Toolkit で JNI のビルドを確認しています。LibTorch に `libcudnn_ops.so.9` などの分割ライブラリが含まれていない場合は、PyTorch 2.16.0 に対応する NVIDIA の cuDNN 9.28.1.4 を取得し、スモークテストの前にそのライブラリディレクトリを `LD_LIBRARY_PATH` の先頭に追加します。

```bash
python3 -m pip install --no-deps --target "$PWD/pytorch216/cudnn" nvidia-cudnn-cu13==9.28.1.4
export LD_LIBRARY_PATH="$PWD/pytorch216/cudnn/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

テストは DJL がロードした PyTorch のバージョンを照合し、指定したデバイスで BERT を1エポック学習して保存・再読み込みします。同じ環境変数を設定したシェルから、上記の `train`、`predict`、`experiment` を実行できます。

### 部分グラフと埋め込みベースの比較手法

```sh
"$app" subgraph-experiment "$dataset" split.tsv corpus subgraph-results 2 42 5
"$app" baselines corpus baseline-results 42 5
"$app" transe corpus transe-results
"$app" complex corpus complex-results config/complex-validation-best.properties 42 5
"$app" cbow corpus cbow-results config/cbow-validation-best.properties 42 5
"$app" skip-gram corpus skip-gram-results config/skip-gram-validation-best.properties 42 5
"$app" baselines corpus baseline-five-walk-results 42 5 5
```

`subgraph-experiment` は欠損周辺の部分グラフを直接使い、末尾で半径、開始 seed、実行回数を指定します。`baselines` は 4 手法を既定設定で実行します。単独コマンドには設定ファイル、開始 seed、実行回数を指定できます。`baselines` と単独コマンドでは、実行回数の後に `5` を指定すると最大 5 本の Walk を使う推論を有効にできます。省略時は従来どおり最初にスコア化できる 1 本を使います。

### GPU と試作コマンド

既定の実行デバイスは CPU です。GPU では `EVENT_PREDICTION_DEVICE=gpu` または `gpu:N` を指定します。N はプロセスに見える GPU の番号です。RTX 6000 Ada で使った例です。

```sh
CUDA_VISIBLE_DEVICES=3 EVENT_PREDICTION_DEVICE=gpu \
  PYTORCH_VERSION=2.5.1 PYTORCH_FLAVOR=cu124 \
  "$app" experiment corpus gpu-results
```

- 複数 Walk をまとめて学習する `prepare-groups` と `train-groups` の実行例は [試作記録](EXPERIMENTS.md#複数-walk-をまとめて学習する試作) を参照してください。
- Ettin のモデル取得と `ettin-score`、`ettin-select` の実行例は [再順位付けの記録](EXPERIMENTS.md#ettin-encoder-による候補の再順位付け) を参照してください。

## 引用

```bibtex
@inproceedings{ugai2024eventprediction,
  author    = {Ugai, Takanori and Egami, Shusaku and Fukuda, Ken},
  title     = {Event Prediction in Event-Centric Knowledge Graphs Using {BERT}},
  booktitle = {2024 IEEE 18th International Conference on Semantic Computing (ICSC)},
  year      = {2024},
  pages     = {306--310},
  doi       = {10.1109/ICSC59802.2024.00055}
}
```
