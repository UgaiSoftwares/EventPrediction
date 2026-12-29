# EventPrediction

## データの準備（#1）

JDK 21 を用意し、[KGRC4SI-RDF 5.0.0](https://github.com/KnowledgeGraphJapan/KGRC-RDF/tree/5.0.0) の `RDF` と `Program` ディレクトリを展開する。データは Shusaku Egami らによる VirtualHome2KG データセットで、ライセンスは [CC BY 4.0](https://github.com/KnowledgeGraphJapan/KGRC-RDF/blob/5.0.0/LICENSE)。

```sh
./gradlew installDist
build/install/EventPrediction/bin/EventPrediction split /path/to/KGRC-RDF split.tsv 42
```

既定は学習 100 件・評価 20 件。末尾に件数を指定して変更できる。`Program/<カテゴリ>/program/<scene>/<スクリプト>.txt` と RDF ファイル名を照合し、定義済みカテゴリを均等に巡回する。照合できないファイルは `Unknown` として記録する。公開タグにはシナリオ RDF が 706 件とカテゴリディレクトリが 12 件あり、論文の 704 件・7 カテゴリの抽出条件との差を実験記録に残す。

同一シナリオ名のシーン・連番違いと同一 SHA-256 の RDF が分割をまたがないようにする。マニフェストには ID、カテゴリ、グループ、分割、相対パス、SHA-256、seed を保存する。CLI はカテゴリ別件数を標準出力に表示する。
