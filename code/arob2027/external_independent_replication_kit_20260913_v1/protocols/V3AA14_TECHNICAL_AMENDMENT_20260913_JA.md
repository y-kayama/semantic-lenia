# v3-AA14 technical amendment

作成日: 2026-09-13  
失敗run: `SL8B-AV3AA14-DECIMAL-CLEANROOM-REPLICATION-20260913-001`  
再実行run: `SL8B-AV3AA14-DECIMAL-CLEANROOM-REPLICATION-20260913-002`

## 発生した問題

初回runはinterval計算開始前に`TypeError: bad operand type for unary -: 'str'`で停止した。AA14 configではexact decimal literalを保持するため`feedback_eta`をJSON stringとして保存していたが、ソースがこれを`Decimal`へ明示変換せず`-eta`を評価したことが原因である。

## 許可する技術修正

1. `eta = Decimal(config["feedback_eta"])`とする。
2. config入力を`v3aa14_decimal_cleanroom_config_r2.json`へ変更する。
3. run IDを末尾`-002`へ変更する。
4. 新しいprotocol入力として本amendmentのSHA-256もrun lockに記録する。

候補box、basis、coupling、target、Decimal精度80、最大depth 14、判定閾値、task、証明命題、PASS/FAIL条件は変更しない。初回runから科学的結果は得られておらず、科学的解釈を禁止する。

