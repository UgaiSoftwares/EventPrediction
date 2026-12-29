# EventPrediction の開発ガイド

## 実装方針

- イベント予測は Kotlin/JVM で実装する。実装順と各工程の完了条件は [Plan.md](Plan.md) と、そこに記載した GitHub Issues を参照する。
- ビルドには JDK 21 とリポジトリの Gradle Wrapper を使う。ビルド設定は Gradle Kotlin DSL で管理する。初期構成は [TranSPARQL の coroutine ブランチ](https://github.com/UgaiSoftwares/TranSPARQL/blob/coroutine/build.gradle.kts) を参照している。
- RDF の読み込みと変換には Apache Jena を使い、Walk の生成には jRDF2Vec を使う。
- BERT のマスク言語モデルの学習と推論には DJL（Deep Java Library）と PyTorch エンジンを使う。語彙は学習用 RDF から構築する。

## 整形と確認

- Kotlin ソースと Gradle Kotlin DSL の整形には ktlint を使う。変更後はリポジトリのルートで `./gradlew ktlintFormat` を実行する。
- `./gradlew build` でビルド、テスト、整形チェックを実行する。
