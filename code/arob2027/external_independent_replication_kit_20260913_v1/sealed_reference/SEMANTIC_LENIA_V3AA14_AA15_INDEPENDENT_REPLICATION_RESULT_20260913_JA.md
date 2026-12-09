# Semantic Lenia v3-AA14/AA15 独立再実装・binary64堅牢性確認報告

作成日: 2026-09-13  
対象: Semantic Lenia fixed-context exact-real coupled map  
費用: 0円  
GPU/model forward: 0

## 1. 結論

AA12/AA13とは別の数値実装により、両事前登録taskのuniform rotated two-branch covering certificateとpositive-entropy theorem gatesを再計算し、再現した。

- AA14-002: `PASS`
- classification: `INDEPENDENT_DECIMAL_COUPLED_ATTRACTOR_POSITIVE_ENTROPY_REPLICATED`
- AA15-001: `PASS`
- classification: `BINARY64_EXACT_COUPLED_ATTRACTOR_CERTIFICATE_ROBUST`

したがって、現在の確認済み範囲では、各taskのfixed-context exact-real coupled global attractorは、one-sided full two-shiftをcontinuous factorに持つcompact forward-invariant subsystemを含み、

`h_top >= ln(2) = 0.6931471805599453... nats/step`

を満たすというAA13結論が、元のAA12区間コードとは独立なDecimal再実装でも成立した。また、JSONの最短10進表記と実装上のIEEE-754 binary64実値との差にも依存しなかった。

これは同一研究環境内でのclean-room再実装であり、外部第三者による独立再現ではない。

## 2. 検証目的

AA13までの証明はAA12のbinary64 outward interval arithmeticに依存していた。独立確認では、次の二つの共通原因を切り分けた。

1. AA11/AA12のinterval primitiveや制御フローに共通バグがないか。
2. JSONに記録された10進値と実装が保持するbinary64値の微小差が認証を左右しないか。

AA14は1を、AA15は2を検証した。

## 3. 固定した力学系

spatially constantな3-channel fieldを`p in R^3`とする。この部分空間ではnormalized convolutionが定数場を保存するため、potentialはtask別coupling matrix`C`を用いて

`q = C p`

となる。growthはchannelごとに

`g(q_c) = 2 exp(-((q_c - mu)^2)/(2 sigma^2)) - 1`

である。LLM側feedbackの各channel multiplierは`tanh`の値域から

`m_c in exp([-eta, eta]), eta = 0.01`

に一様に含まれる。clipが非作動なbox内ではfield updateは

`p'_c = p_c + dt m_c g(q_c)`

である。

AA10で固定したtask別basisを`B`、branch中心を`c_s`、rotated coordinateを`x`とすると

`p = c_s 1 + Bx,  x in [-r_s, r_s]`

でbranch box`B_s`を表す。共通target boxは

`R = p_target + B[-R_half, R_half]`

である。

## 4. covering certificate

各branch、各axis、lower/upper faceについて、更新後のtarget coordinate

`z'_j = B_j^T (p' - p_target)`

を区間評価した。branch orientationが正ならlower faceで`z'_j < -R_j`、upper faceで`z'_j > R_j`を要求し、orientationが負なら不等号の役割を反転した。

faceの残り2自由coordinateを最大depth 14までadaptive binary subdivisionし、各leafで次を同時に要求した。

- oriented face marginが厳密に正。
- 各physical channelの更新区間が`(0,1)`内にありclipが非作動。

これにより、各candidate embedding、各許容feedback multiplierについてface signが一様に成立する。

## 5. AA14 clean-room独立性

AA14は次を満たした。

- AA11、AA12、AA13のPythonモジュールをimportしていない。
- AA11、AA12、AA13の`result.json`を判定入力として読んでいない。
- NumPyをimportしていない。
- Python標準ライブラリ`decimal`だけでinterval add/subtract/multiply/divide/expを再実装した。
- Decimal precisionは80桁。
- 各endpoint演算後に`next_minus()` / `next_plus()`で外向きに拡張した。
- AA14の結果確定後にだけAA12/AA13と照合した。

入力したのはAA10 candidate geometry、v3-T parameter literals、AA5 global-attractor result、AA2 run lock、actual coupled/field sourceである。

## 6. AA14 technical failureの記録

初回run

`SL8B-AV3AA14-DECIMAL-CLEANROOM-REPLICATION-20260913-001`

は、interval計算開始前に`feedback_eta`のJSON stringへ単項マイナスを適用し、`TypeError`で停止した。

- 科学的解釈: 禁止
- candidate、閾値、depthの変更: なし
- 修正: `Decimal(config["feedback_eta"])`という明示変換のみ
- 失敗runは削除せず`failure.json`を保存
- technical amendmentを作成してrun IDを`-002`へ変更

この失敗は科学条件のFAILではない。

## 7. AA14-002結果

run ID:

`SL8B-AV3AA14-DECIMAL-CLEANROOM-REPLICATION-20260913-002`

全10 theorem gatesは`true`であった。

| task | PASS | Decimal最小認証leaf margin | visited cells |
|---|---:|---:|---:|
| brain-symphony | true | 0.00000448866417515231021173971470304667... | 2,672 |
| happy-computer | true | 0.00001948648592660724162869422308628497... | 2,618 |

AA14 result SHA-256:

`eaeee7735f1d4672ad2dfd0eac09e73a8d88493e5a9f99aaf3e52cab6b5b5419`

`complete.json`に記録されたresult hashとの再照合も一致した。

## 8. AA12/AA13との事後照合

判定結果は一致した。

| run | interval実装 | 結果 |
|---|---|---|
| AA12 | binary64 + `nextafter` | PASS |
| AA13 | AA12から定理接続 | PASS |
| AA14 | clean-room Decimal 80桁 | PASS |

`brain-symphony`の最小marginはAA12の`4.488664173449286e-6`とAA14の`4.488664175152310...e-6`で近接した。

`happy-computer`ではAA12の最小値`5.138520505416563e-6`とAA14の`1.948648592660724...e-5`が異なる。ただし、これは結論不一致ではない。「minimum certified leaf margin」は力学系固有の最小値ではなく、区間の鋭さと、どのcellがどのdepthで認証されて分割終了したかに依存する診断量である。実際にvisited cellsもAA12の3,150からAA14の2,618へ変化した。両実装とも全leafのstrict marginが正である。

Decimalの高精度区間がより早いdepthでcellを認証したことがmargin差の主因と考えられるが、これは実装挙動の説明仮説であり、定理に必要なのは全leaf marginの正値性である。

## 9. AA15 binary64-exact robustness

AA14がJSONの10進表記をexact realとして扱う一方、actual implementationはその値をbinary64へround-tripする。AA15では各JSON floatを一度binary64としてparseし、`Decimal.from_float`によりそのbinary64値を10進で正確に展開した。`dt`、`mu`、`sigma`、`eta`にも同じ処理を行った。

run ID:

`SL8B-AV3AA15-BINARY64-EXACT-ROBUSTNESS-20260913-001`

全9 gatesは`true`であった。

| task | PASS | binary64-exact最小認証leaf margin | visited cells |
|---|---:|---:|---:|
| brain-symphony | true | 0.00000448866417510836606376657569223827... | 2,672 |
| happy-computer | true | 0.00001948648592658092341473669073073925... | 2,618 |

AA15 result SHA-256:

`dae9ad537ae57f64ea415239bc8649c1d3a0840f807dd6d93a9176d204e5a1c3`

AA14とAA15のmargin差は約`10^-17`以下であり、両taskともstrict positive marginを維持した。これにより、AA14のPASSは10進literalとbinary64実値の選択に依存しないことを確認した。

## 10. global attractorとentropyへの接続

AA5で`X=[0,1]^3072 x C`上のcontinuous self-map`T`と

`A* = intersection_(n>=0) T^n(X)`

によるnonempty compact strictly invariant global attractorを確認している。

AA14/AA15の二branch coveringから、任意の有限binary wordについてPoincare--Miranda theoremをblock-triangular orbit residualへ適用し、そのwordを訪れるorbit segmentを構成できる。任意に長いprefixを付けたsegmentの中央点をcompactnessで極限化すると`A*`内で任意のfuture itineraryを実現できる。

二branch boxは正距離で分離しているため、長さ`N`について少なくとも`2^N`個のseparated orbitが存在する。従って

`h_top(T restricted to A*) >= lim_(N->infinity) log(2^N)/N = ln(2)`

である。全one-sided itineraryを実現する点の集合を閉包して得るcompact forward-invariant set`K subset A*`から、one-sided full two-shiftへのcontinuous onto coding mapが得られる。

## 11. 確認済み事実

- AA14 clean-room Decimal certificateは両taskでPASS。
- AA14はAA11～AA13コードおよび結果を判定入力として使用していない。
- AA14判定確定後のAA12/AA13照合はclassificationレベルで完全一致。
- AA15 binary64-exact certificateは両taskでPASS。
- AA14/AA15の全source-structure、coupling、global-attractor、input-hash gatesはtrue。
- AA14/AA15の`result.json` hashは各`complete.json`と一致。
- GPU/model forward、network、download、package change、paid costはいずれも0。

## 12. 仮説・解釈

- AA12とAA14のvisited cell数と一部minimum leaf marginの差は、Decimal区間の鋭さと、それに伴うadaptive subdivision treeの差によると考えられる。
- AA14/AA15によって共通実装バグと入力表現依存の可能性は大きく低下した。
- 認証したsymbolic subsystemと実際に観察された非一様field/LLM軌道との力学的関係は、別の接続問題である。

## 13. 未検証事項・主張境界

以下は今回も未証明である。

- 外部第三者が別言語・別interval libraryで再現したこと。
- full shiftとのconjugacy。
- symbolic subsystemが正体積近傍を引き込むattracting componentであること。
- global attractor全体のtransitivity、mixing、Devaney chaos、ergodicity。
- SRB measureおよびpositive-volume strange attractor。
- 各stepでbinary roundingするBF16/FP16/FP32 bit-state mapの無限時間continuous chaos。
- 元公開natural-language generation loopそのものへの自動適用。

論文では「fixed-context exact-real coupled mapについて、global attractor上のpositive topological entropy下界を二つの区間実装で計算機支援認証した」と主張できる。外部第三者再現や元公開自然言語生成コード全体の証明としては記載しない。

## 14. 主要証拠

- AA14 prereg: `protocol/V3AA14_DECIMAL_CLEANROOM_INDEPENDENT_REPLICATION_PREREG_20260913_JA.md`
- AA14 technical amendment: `protocol/V3AA14_TECHNICAL_AMENDMENT_20260913_JA.md`
- AA14 source: `src/run_v3aa14_decimal_cleanroom_independent_replication.py`
- AA14-001 failure: `runs/SL8B-AV3AA14-DECIMAL-CLEANROOM-REPLICATION-20260913-001/failure.json`
- AA14-002 result: `runs/SL8B-AV3AA14-DECIMAL-CLEANROOM-REPLICATION-20260913-002/result.json`
- AA15 prereg: `protocol/V3AA15_BINARY64_EXACT_INPUT_ROBUSTNESS_PREREG_20260913_JA.md`
- AA15 source: `src/run_v3aa15_binary64_exact_input_robustness.py`
- AA15 result: `runs/SL8B-AV3AA15-BINARY64-EXACT-ROBUSTNESS-20260913-001/result.json`

