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

DJL の BERT エンコーダーと PyTorch CPU エンジンを使用する。初回に対応するネイティブライブラリを DJL が取得する場合がある。語彙は学習 Walk の入力と正解のみから構築する。任意の Java properties ファイルを第 4 引数に指定すると、`length`、`width`、`heads`、`layers`、`batch`、`epochs`、`learningRate`、`seed` を変更できる。設定、語彙、学習ログとモデルをチェックポイントディレクトリに保存する。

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

`results.tsv` に各 seed の全体・行動・対象物の Hits@1 と所要時間、全体の 5 回平均を出力する。未知語や予測できなかった対象も分母に含まれる。
