# v3-AA15 binary64-exact input robustness 事前登録

作成日: 2026-09-13  
run ID: `SL8B-AV3AA15-BINARY64-EXACT-ROBUSTNESS-20260913-001`

## 1. 目的

AA14はAA10 JSONの最短10進表記をexact realとしてDecimal区間認証した。一方、実際のPython/NumPy実装は同じ表記をIEEE-754 binary64へround-tripして保持する。両者の微小差が証明結果に影響しないことを確認するため、すべてのJSON floating valueと実装パラメータを`Decimal.from_float(float(literal))`でbinary64の正確な有理値へ展開し、同じcertificateを再計算する。

## 2. 固定条件

- AA10のbasis、coupling、branch center、half-width、orientation、targetを変更しない。
- Decimal精度80、adaptive binary subdivision最大depth 14を変更しない。
- feedback etaは実run configのbinary64 `0.01`を使用し、`exp([-eta,eta])`を外向きに包む。
- `dt`、`mu`、`sigma`も実装で用いるbinary64 round-trip値とする。
- AA14のinterval arithmetic helperをそのまま用い、候補探索や再最適化は行わない。
- AA12、AA13、AA14の結果値をPASS/FAIL判定入力として使用しない。

## 3. PASS条件

両taskで全構造ゲート、全12 faceの区間認証、exact-real global-attractor接続ゲートが成立した場合のみ、

`BINARY64_EXACT_COUPLED_ATTRACTOR_CERTIFICATE_ROBUST`

とする。一つでも成立しなければFAILとし、同run内でdepth・box・閾値を変更しない。

## 4. 解釈範囲

PASSはAA14の結論が入力数値の10進表記とbinary64実値との差に依存しないことを示す。有限精度の逐次丸めを含むbit-state dynamicsそのものの無限時間カオスを示すものではない。

GPU/model forward、network、download、package変更、paid costはいずれも0とする。

