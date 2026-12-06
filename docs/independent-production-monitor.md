# 本番の独立監視

`ops/production_monitor.py` は売買コードとDBをimportせず、標準ライブラリだけで
毎分チェックし、SMTPへ直接通知する。通知キュー・通知状態はDBに依存しない。
監視自体は本番サーバー上で動くため、サーバー停止・ネットワーク断は検知通知できない。
それらには別ホストからの外形監視が必要。

## 判定と通知

- DB: PostgreSQLサービスがactive、かつpg_isreadyが5432番で接続受付を確認。
  実SQLの実行や全テーブルの整合性検査ではない。
- 容量: アプリの置かれたディスクの空きが2 GiB未満で異常。
- 分析: ボットがactive、かつ通常ログの分析サイクル完了時刻が15分以内。
  起動直後に完了記録がない場合も異常扱い。JSTのログ時刻をUTCと比較する。
- 状態変化ごとに異常・復旧を各1通。SMTP送信失敗時は5分間隔で再試行。
  通知履歴は `/var/lib/crypto-production-monitor/state.json` に原子的に保存する。
  状態ファイル破損は黙って初期化せず、unitの失敗として検出する。
- SMTP受付成功は受信箱への到着保証ではない。通知先側も確認する。
- 売買・DBの起動停止や修復は実行しない。常時異常の定期リマインダーは未実装。

## 配置

`production_monitor.py` を `/usr/local/libexec/crypto-production-monitor.py` に、
service/timerを `/etc/systemd/system/` に配置する。配置前に既存ファイルを比較・保全する。
設定ファイル `/etc/crypto-production-monitor.env` はroot所有・0600で管理し、
`EMAIL_ADDRESS_PIP`、`EMAIL_PASSWORD_PIP`、`MONITOR_RECIPIENT` を設定する。
認証情報はGitやログに含めない。通知先は既存の本番通知先を使う。

```sh
python3 tests/test_production_monitor.py
sudo /usr/bin/python3 /usr/local/libexec/crypto-production-monitor.py --dry-run
sudo systemd-analyze verify /etc/systemd/system/crypto-production-monitor.service /etc/systemd/system/crypto-production-monitor.timer
sudo systemctl daemon-reload
sudo systemctl enable --now crypto-production-monitor.timer
sudo systemctl start crypto-production-monitor.service
systemctl status crypto-production-monitor.timer --no-pager
sudo journalctl -u crypto-production-monitor.service -n 30 --no-pager
```

dry-runはメール送信・監視状態の書き換えを行わない。通常実行は設定ファイルを読む
systemd経由で行う。監視unitのexit 1は異常検知または通知失敗を表す。
通知を止める場合はtimerを `disable --now` する。売買サービスは停止しない。

2026-12-06の導入時はDBを実際に停止せず、模擬異常・模擬復旧を本番SMTPへ送る
試験を実施する。テストの通知履歴は通常の監視状態と分離する。
建玉照合・シャドー更新・外部からの死活監視は今後の対象。
