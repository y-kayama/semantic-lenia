# 外部確認者チェックリスト

## 確認者情報

- reviewer ID:
- 実施日・timezone:
- OS:
- Pythonまたは使用言語・version:
- interval library・version（独自実装の場合）:

## 事前確認

- [ ] ZIP SHA-256を照合した。
- [ ] package manifestを照合した。
- [ ] primary input manifestを照合した。
- [ ] 判定固定前に`sealed_reference/`を見ていない。
- [ ] 事前登録のPASS/FAIL条件を変更していない。
- [ ] candidate box、最大depth 14、Decimal精度80を変更していない。

## 確認方式

- [ ] A: 同梱portable verifierを別環境で実行した。
- [ ] B: verifierを参照せず独自再実装した。

該当するものだけにチェックしてください。Aは実行再現、Bはより強い独立再実装です。

## 結果記録

- overall status:
- classification:
- `brain-symphony` decimal-literal minimum margin:
- `happy-computer` decimal-literal minimum margin:
- `brain-symphony` binary64-exact minimum margin:
- `happy-computer` binary64-exact minimum margin:
- result file SHA-256:
- primary inputの欠落・hash不一致:
- 既存結果とのclassification一致:
- 差異・例外・警告:

## 主張境界確認

- [ ] PASSをfull-shift conjugacyとは解釈していない。
- [ ] PASSをSRB measureまたはpositive-volume attractionとは解釈していない。
- [ ] PASSを有限精度bit-state dynamicsの無限時間カオスとは解釈していない。
- [ ] PASSを元公開自然言語生成ループ全体の証明とは解釈していない。

## 署名欄

- reviewer nameまたはpseudonym:
- 署名・確認方法:
- 備考:

