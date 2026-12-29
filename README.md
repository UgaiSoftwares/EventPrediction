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
