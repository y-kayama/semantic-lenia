# Semantic Lenia AA14/AA15 外部独立再現キット

## このZIPの目的

fixed-context exact-real coupled Semantic Leniaについて報告された、次の計算機支援証明を別環境で確認するための最小パッケージです。

- 両taskのglobal attractor上で`h_top >= ln(2)`。
- global attractor内のcompact forward-invariant subsystemからone-sided full two-shiftへのcontinuous factor mapが存在。

モデル本体、GPU、ネットワーク、外部データ、追加Python packageは不要です。

## 最も重要な区別

このZIPには二つの確認方法があります。

1. **実行再現**：同梱verifierを別環境で実行する。同じコードが別環境でも同じ判定を出すか確認できます。
2. **真正な独立再実装**：`protocols/`と`primary_inputs/`だけを読み、`verifier/`を参照せず別言語・別interval libraryで実装する。論文上、より強い独立確認はこちらです。

同梱コードを実行するだけでは、作者コードから完全に独立した第三者実装とは呼びません。

## 推奨手順

1. ZIPのSHA-256を送付者から別経路で受け取り照合してください。
2. 展開後、`metadata/PUBLIC_RELEASE_SHA256_MANIFEST.csv`（および由来記録 `metadata/PUBLIC_DERIVATIVE_PROVENANCE.md`）を照合してください。
3. `sealed_reference/`はまだ開かないでください。
4. `protocols/`の事前登録と`REVIEWER_CHECKLIST_JA.md`を読んでください。
5. Python 3.11以降でportable verifierを実行してください。
6. `participant_outputs/`に生成された`result.json`のSHA-256を記録してください。
7. 判定を固定してから`sealed_reference/`を開き、既存結果と比較してください。

Windows PowerShell例：

```powershell
py -3 verifier\run_portable_replication.py --output participant_outputs\reviewer_001 --reviewer-id reviewer_001
```

macOS/Linux例：

```bash
python3 verifier/run_portable_replication.py --output participant_outputs/reviewer_001 --reviewer-id reviewer_001
```

期待する実行時間は一般的なCPUで数秒から数十秒程度です。実行先が既に存在する場合は上書きせず停止します。

## 読む順序

1. `README_FIRST_JA.md`
2. `PACKAGE_BOUNDARY.json`
3. `REVIEWER_CHECKLIST_JA.md`
4. `protocols/V3AA14_DECIMAL_CLEANROOM_INDEPENDENT_REPLICATION_PREREG_20260913_JA.md`
5. `protocols/V3AA15_BINARY64_EXACT_INPUT_ROBUSTNESS_PREREG_20260913_JA.md`
6. `metadata/PRIMARY_INPUTS_SHA256_MANIFEST.csv`
7. `primary_inputs/`
8. `verifier/run_portable_replication.py`または独自実装
9. 自分の判定固定後に`sealed_reference/`

## PASS時にも主張できないこと

- full shiftとのconjugacy。
- symbolic subsystemが正体積近傍を引き込むこと。
- attractor全体のtransitivity、mixing、ergodicity、SRB measure。
- 有限精度bit-state mapの無限時間continuous chaos。
- 元公開natural-language generation loopへの自動適用。

