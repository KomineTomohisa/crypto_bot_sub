# Recording disk recovery

The 2026-12-03 PostgreSQL outage was caused by ENOSPC on the shared root disk.
The recovery keeps the production trading policy and code unchanged.

`ops/preserve_recording_space.py` compresses normal rotated logs, input journals,
and shadow observation journals that have been inactive for at least 48 hours.
It excludes open files and checks for changes again before removing the original.
SHA-256 of decompressed content must equal SHA-256 of the original. Archives
remain on the server; blobs, DB data, positions and shadow state are untouched.
Replay of an archived journal requires decompressing its `.gz` file first.
Incomplete sessions remain incomplete; compression does not certify them.

Install the Python file at `/usr/local/libexec/crypto-preserve-recordings.py`
and the supplied service/timer under `/etc/systemd/system`. The hourly service
has low I/O and CPU priority. Below 2 GiB free it exits with status 2 so systemd
records a failure; it never stops the bot or deletes additional data. This is a
local capacity check, not an external alert or a hard storage quota.

Compressed archives continue to accumulate. Long term, move verified archives
to separate storage, define backup retention and configure external disk/DB
alerts. No automatic historical-record deletion is configured.

Disable only the maintenance job with `systemctl disable --now crypto-recording-space.timer`;
this does not stop trading. Do not delete DB
files, blobs or shadow state to recover disk space.

## 配置・確認手順

専用ブランチで変更し、対象コミットとサーバー上の既存ファイルを比較する。
既存ファイルを更新する場合は先にバックアップする。売買コードの配置とは分ける。
以下はリポジトリのルートから実行するLinux側の手順。SSHの認証情報は記載しない。

```sh
python3 tests/test_preserve_recording_space.py
sudo install -d /usr/local/libexec
sudo install -o root -g root -m 0755 ops/preserve_recording_space.py /usr/local/libexec/crypto-preserve-recordings.py
sudo install -o root -g root -m 0644 ops/crypto-recording-space.service /etc/systemd/system/crypto-recording-space.service
sudo install -o root -g root -m 0644 ops/crypto-recording-space.timer /etc/systemd/system/crypto-recording-space.timer
sudo systemd-analyze verify /etc/systemd/system/crypto-recording-space.service /etc/systemd/system/crypto-recording-space.timer
sudo systemctl daemon-reload
sudo systemctl enable --now crypto-recording-space.timer
sudo systemctl start --no-block crypto-recording-space.service
systemctl status crypto-recording-space.service crypto-recording-space.timer --no-pager
sudo journalctl -u crypto-recording-space.service -n 30 --no-pager
df -h /
```

初回は大量の記録を低優先度で圧縮するため時間がかかる。oneshot処理の成功後は
serviceがinactiveになるのが正常。timerはactive/waitingを確認する。
exit status 2は空き容量不足、その他の失敗は権限・ファイル変化・検証失敗などを調べる。
`.pending`や既存の`.gz`が衝突した場合は、元データとの対応を確認するまで削除しない。

## DB容量障害の復旧手順

1. ディスク容量・inode・DBログで原因を確定する。通知経路もDB障害の影響を受け得る。
2. 取引所の建玉を確認し、ボット停止中はボットの利確・損切り監視が止まることを考慮する。
3. ボットを停止して障害ログと保存状態を保全する。過去ログは検証付きで圧縮する。
4. DBが完全停止していることを確認し、データ領域と設定をオフラインバックアップする。
   稼働中のDBに同じファイルコピー手順を使わない。別ストレージにも保全しハッシュを照合する。
5. 十分な空きを確保してからPostgreSQLを起動し、接続受付と復旧ログを確認する。
6. アプリDBユーザーの読み取り専用接続で台帳を確認する。口座識別子で対象を限定し、
   SIM・旧運用のpositions行を本番建玉と混同しない。
7. 取引所の建玉・未約定注文・未確定注文台帳を照合する。一覧APIの想定外の空形式だけで
   建玉なしと断定しない。サマリー・使用証拠金で補強し、確認不能な事項を明記する。
8. 同じ売買バージョンで再開し、PID・再起動回数・複数サイクル・DB保存・シャドー更新を確認する。

本番障害時にDB行やWALを直接削除しない。復元や修復が必要なら元データを保全し、
別環境で検証してから行う。損益計算が一致することは、全DBの整合性検査の代替にはならない。

## 管理対象

運用コード・unit・テスト・手順だけをGit管理する。DBバックアップ、認証情報、
アプリの.env、取引記録、障害調査の生ログはコミットしない。
2026-12-06の復旧記録とバックアップの場所は作業環境の
`outputs/recovery/20261206/report.md`に記録している。
