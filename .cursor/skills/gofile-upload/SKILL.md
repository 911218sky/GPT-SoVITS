---
name: gofile-upload
description: >-
  Uploads finished TTS/audio (and other large files) to GoFile only: guest
  token creation, multipart upload, Chinese filenames, optional ~100MB split
  parts, and downloadPage reporting. Use when the user asks to upload, share,
  or transfer merged MP3/WAV via GoFile, guest token, gofile.io, or file
  delivery after finish_audio.
---

# GoFile 成品上傳

之後所有合併音檔／對外大檔分享，**一律使用 GoFile**。不要改用其他臨時檔案站。

詳細 playbook 也可對照 [`local_tts/README.md`](../../../local_tts/README.md)「成品音檔上傳（GoFile）」。

## 免費方案要點

| 項目 | 說明 |
|------|------|
| 註冊 | 不需註冊；guest 或上傳時自動建帳 |
| 單檔大小 | 官方未公布上限；實測約 462MB MP3 可上傳 |
| 流量 | 約 **100 GB／30 天**；可能按**出口 IP** 計 |
| 超限 | FAQ：主要**暫限部分下載**；上傳仍可能成功 |
| 保存 | 閒置約 **10 天**過期；有下載會續命 |
| 內容數 | 免費約最多 10,000 個物件 |

## 1. 建立 guest token（建議先做一次並重用）

```http
POST https://api.gofile.io/accounts
Content-Type: application/json

{}
```

```bash
curl -sS -X POST https://api.gofile.io/accounts \
  -H "Content-Type: application/json" \
  -d '{}'
```

成功回應：

```json
{
  "status": "ok",
  "data": {
    "id": "<account-uuid>",
    "rootFolder": "<root-folder-uuid>",
    "tier": "guest",
    "token": "<guest-token>"
  }
}
```

- 憑證欄位：`data.token`（上傳未帶 token 時回應為 `data.guestToken`，角色相同）
- 之後：`Authorization: Bearer <token>`
- **勿提交 Git**；不要對 guest 呼叫 `resettoken`

## 2. 上傳檔案

官方上傳**不在** `api.gofile.io` 本體，而在上傳艦隊：

1. （可選）`GET https://api.gofile.io/servers` → `data.servers[0].name`
2. `POST https://{server}.gofile.io/uploadFile`  
   或聚合端點：`POST https://upload.gofile.io/uploadfile`
3. `multipart/form-data`，欄位名 **`file`**
4. 建議 Header：`Authorization: Bearer <token>`；可選表單欄位 `folderId`

```bash
TOKEN='<guest-token>'
SERVER=$(curl -sS https://api.gofile.io/servers \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["servers"][0]["name"])')
curl -sS \
  -H "Authorization: Bearer ${TOKEN}" \
  -F "file=@/path/to/output.mp3" \
  "https://${SERVER}.gofile.io/uploadFile"
```

成功時至少回報給使用者：

| 欄位 | 用途 |
|------|------|
| `data.downloadPage` | 下載頁（必給） |
| `data.name` / fileName | 實際上傳檔名 |
| `data.size` / fileSize | 位元組大小 |
| `data.code` | 檔案／內容代碼 |
| `status` | 應為 `ok` |

## 3. 中文檔名

- GoFile **支援** UTF-8 中文檔名。
- Linux curl／Python：可直接用中文 basename。
- **Windows curl** 易亂碼 → 改用 Python multipart（`filename` + `filename*=UTF-8''…`），或先改英文檔名。
- 建議：先中文；失敗或回傳名不符再改英文重傳。

## 4. 大檔分片（可選）

單檔通常可直接上。需要分段時：

```bash
tar czf output.mp3.tar.gz output.mp3
split -b 100m -d -a 3 output.mp3.tar.gz output.mp3.tar.gz.part
# → …part000、part001、part002 …
```

每片都上傳 GoFile，回傳各片（或同一資料夾）的 `downloadPage`。還原：

```bash
cat output.mp3.tar.gz.part000 output.mp3.tar.gz.part001 … > output.mp3.tar.gz
tar xzf output.mp3.tar.gz
```

## 5. 查額度（可選）

```bash
TOKEN='<guest-token>'
ACCOUNT_ID=$(curl -sS https://api.gofile.io/accounts/getid \
  -H "Authorization: Bearer ${TOKEN}" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["id"])')
curl -sS "https://api.gofile.io/accounts/${ACCOUNT_ID}" \
  -H "Authorization: Bearer ${TOKEN}"
```

| 欄位 | 說明 |
|------|------|
| `statsCurrent.storage` | 此 guest 已用儲存 |
| `statsCurrent.fileCount`／`folderCount` | 檔／夾數量 |
| `ipTraffic` | 按日流量日曆（常跟出口 IP 綁定） |

無單獨 `remainingTraffic` 欄位；用日曆加總對照約 100GB／30 天。

## 6. 完成檢查清單

- [ ] 只用 GoFile
- [ ] 有可重用的 guest `token`（或接受單次 `guestToken`）
- [ ] 上傳 `status=ok`
- [ ] 已回傳 `downloadPage`、檔名、大小（及 `code` 若有）
- [ ] 中文檔名已核對；Windows 不穩則改 Python／英文名
- [ ] 使用者確認下載前保留本機／遠端合併成品

## License

MIT — see [LICENSE](./LICENSE).
