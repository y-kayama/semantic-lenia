# verifierフォルダ

実行するファイルは`run_portable_replication.py`です。

`decimal_cleanroom_core.py`はAA14 sourceの同一snapshotで、portable runnerが区間演算関数をimportするために収録しています。元研究フォルダ用のpath constantsも証拠として保持しているため、このcoreファイルを直接実行しないでください。

portable runnerは`sealed_reference/`を読みません。入力は`primary_inputs/`の6件だけで、実行前に`metadata/PRIMARY_INPUTS_SHA256_MANIFEST.csv`を検証します。

