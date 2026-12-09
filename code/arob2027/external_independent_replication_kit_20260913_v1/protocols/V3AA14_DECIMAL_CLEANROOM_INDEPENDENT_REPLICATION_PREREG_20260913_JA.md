# v3-AA14 Decimal clean-room独立再実装 事前登録

作成日: 2026-09-13  
run ID: `SL8B-AV3AA14-DECIMAL-CLEANROOM-REPLICATION-20260913-001`

## 1. 目的

AA12/AA13の実装から独立した計算経路で、AA10に固定されたrotated two-branch boxesが、両fixed-context taskについてuniform covering条件を満たすかを再計算する。さらに、同じ証明条件からexact-real coupled global attractor上のpositive topological entropy下界へ接続できるかを独立監査する。

これは同一研究者・同一計算機内のclean-room再実装であり、外部第三者による独立追試とは区別する。

## 2. 独立性条件

- `run_v3aa11_rotated_box_interval_certificate.py`をimportまたは実行しない。
- `run_v3aa12_subdivided_rotated_box_interval_certificate.py`をimportまたは実行しない。
- `run_v3aa13_coupled_attractor_positive_entropy_theorem.py`をimportまたは実行しない。
- AA11、AA12、AA13の`result.json`を判定入力として読まない。
- NumPyのinterval primitiveを使わない。
- Python標準ライブラリ`decimal`により、10進80桁精度で区間四則演算と指数関数を再実装する。
- 各演算結果を`next_minus()` / `next_plus()`で外向きに拡張する。
- AA14の判定完了後にのみAA12/AA13の結論と照合する。

## 3. 固定入力

- AA14 config：Decimal精度、最大depth、閾値、expected task、run ID。
- AA10 `result.json`：task別basis、coupling、branch center、half-width、orientation、target box。
- v3-T `result.json`：`dt`、`mu`、`sigma`のdecimal literal。
- AA5 `result.json`：compact exact-real global attractorの前提確認。
- AA2 `run_lock.json`：taskとcouplingの固定値照合。
- fixed-context coupled sourceおよびfield source：写像構造の静的照合。

すべての入力SHA-256をrun開始時に固定する。

## 4. Decimal区間計算

区間`[a,b]`に対して加算、減算、積、除算、指数関数を独立実装する。growthは

`g(q) = 2 exp(-((q-mu)^2)/(2 sigma^2)) - 1`

とする。区間が`mu`を含む場合の上端は厳密に`1`、下端は両端値の小さい方を用いる。

feedback multiplierは全candidate embeddingに共通な

`m in exp([-0.01, 0.01])`

を外向きに包む。

各branch boxの12 faceをadaptive binary subdivisionする。相対幅が最大の自由軸を二分し、最大depthは14とする。全leafで次を要求する。

1. oriented face marginが厳密に正。
2. 更新後physical field intervalが`(0,1)`内に入り、clipが非作動。

## 5. 独立構造ゲート

- basis determinantの絶対値が`0.5`より大きい。
- targetおよび両branch domainがopen field cube内。
- branch domainがtarget box内。
- 二branchが正距離で分離。
- AA10とAA2のcouplingがdecimal literalとして一致。
- couplingは非負、各row sum誤差は`1e-14`以下。
- actual sourceにnormalized spatial convolution、spatially constant channel coupling、bounded feedback、expected-embedding convex combination、fixed-context/no-cache構造が存在。
- AA5 exact-real global-attractor gatesが成立。

## 6. PASS条件

両taskについて全構造ゲート、全12 faceのDecimal区間認証、global-attractor接続ゲートが成立した場合のみ、

`INDEPENDENT_DECIMAL_COUPLED_ATTRACTOR_POSITIVE_ENTROPY_REPLICATED`

とする。

PASS時の主張は、各事前登録fixed-context taskのexact-real coupled global attractorが`h_top >= ln(2)`を持ち、one-sided full two-shiftをcontinuous factorに持つcompact forward-invariant subsystemを含む、という範囲に限定する。

## 7. 不一致時の扱い

AA12/AA13との結論不一致、margin非正、depth不足、入力不一致、source前提不一致のいずれかがあればFAILとして停止する。候補boxの再最適化、閾値変更、depth変更は同run内で行わない。

## 8. 主張しない事項

- full shiftとのconjugacy。
- symbolic subsystemがpositive-volume attracting componentであること。
- attractor全体のtransitivity、mixing、Devaney chaos、ergodicity、SRB measure。
- BF16 bit-state mapの無限時間continuous chaos。
- 元公開natural-language generation loopへの自動適用。
- 外部第三者による再現完了。

GPU/model forward、network、download、package変更、paid costはいずれも0とする。
