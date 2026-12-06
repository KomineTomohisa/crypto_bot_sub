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
建玉照合・シャドー更新の監視は今後の対象。

## 外部の生存監視

Healthchecks.ioのUUID形式のPing URLを同じ保護設定ファイルの
`MONITOR_HEARTBEAT_URL` に設定する。URLは秘密情報として扱い、Git・ログ・コマンド引数に
残さない。チェックはPeriod 1分、Grace 5分とし、メール通知先を設定する。
公式仕様: https://healthchecks.io/docs/http_api/

DB・容量・分析のすべてが正常な場合だけ、診断データを添付せずHTTPS GETで通知する。
HTTPSとhc-ping.comのUUID URLに限定し、リダイレクトを拒否、タイムアウト8秒。
HTTP 200かつ本文OKを検証し、not foundやrate limitedを成功として扱わない。
送信失敗でもローカルのメール監視を継続する。URL未設定なら外部通知は無効。
dry-runは外部通知も送らない。

通知断の試験では `MONITOR_HEARTBEAT_PAUSED=1` を一時設定し、外部画面のDownと
通知メール到着を確認する。ローカル監視と売買は継続する。試験後は必ず設定を解除し、
外部画面のUpと復旧通知を確認する。定期送信の成功だけではこの通知経路試験の代わりにならない。
外部の検知時間にはチェック間隔・猶予時間・本番側の異常判定時間が加わる。

## 通知断試験の復旧予約

`ops/restore_monitor_heartbeat.py` をroot所有0755で
`/usr/local/libexec/crypto-restore-heartbeat.py` に配置する。
複数行のPythonを別のPython文字列から生成しない。2026-12-06の最初の試験では
リモート実行ラッパーのインデント加工が生成した復旧スクリプトを壊した。
復旧処理を独立したファイルにし、設定編集のテストとsystemdの予約実行試験を行う。

停止前に構文・起動確認を行い、一意なunit名で次を予約する。
`systemd-run --unit=crypto-heartbeat-resume-TESTID --on-active=8min /usr/bin/python3 /usr/local/libexec/crypto-restore-heartbeat.py`
timerがactiveであることを確認してから保護設定にpauseを追加する。
復旧処理はpauseの設定行だけを除き、他の値・権限を保って原子的に置換し、
監視サービスを実行する。売買ボットは操作しない。
予約済みでも必ず実行結果と生存通知再開を確認する。失敗時は同じコマンドを手動実行する。

予約実行の事前テストはダミー設定を指定し、`--skip-monitor-start` を使って
本番通知を止めずに実施する。実際の試験にこのオプションを付けない。
2026-12-06は利用者がDownの警告メールとUpの復旧メールの到着を確認済み。
外部画面の猶予時間は初回1時間だったため、5分への設定確認が必要だった。
