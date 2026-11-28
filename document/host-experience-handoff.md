# 主機經驗與交接（通用版）

> **對象：** 下一位人類／AI 接手安裝、小說 TTS、影片訓練、環境隔離時先讀這份。  
> **原則：** 本檔不寫死任何特定主機名、帳號或絕對路徑；請先填好下方「本機路徑表」，再操作。

正式操作 playbook 仍以這些為準（本檔補「常見踩坑與通用解法」）：

- [`../GPT-SoVITS-AI-Workflow.md`](../GPT-SoVITS-AI-Workflow.md) — Workflow A／B／C、閘門、顯存控管  
- [`../local_tts/README.md`](../local_tts/README.md) — 小說批次 TTS  
- [`../GPT-SoVITS-Training-Guide.md`](../GPT-SoVITS-Training-Guide.md) — 訓練命令  
- [`../GPT-SoVITS-TTS-Speed-Tuning.md`](../GPT-SoVITS-TTS-Speed-Tuning.md) — 速度調校  

---

## 0. 請先填自己的路徑（佔位符）

複製下表到私人筆記或本機未進 Git 的 `local_tts/host_<hostname>.env`，把佔位符換成你的值：

| 用途 | 佔位符 | 你要填的內容 |
|------|--------|--------------|
| 專案根目錄 | `<PROJECT_ROOT>` | 含 `api_v2.py`、`local_tts/` 的目錄 |
| 使用者資料姊妹目錄 | `<DATA_DIR>` | 小說／素材等（建議與專案同層，例如 `…/GPT-SoVITS-DATA`） |
| Python（venv 底層） | `<PYTHON_PATH>` | uv／conda 安裝的 Python 3.10 可執行檔 |
| ffmpeg／ffprobe／yt-dlp／uv | `<FFMPEG_PATH>` 等 | 通常在 `~/.local/bin` 或系統 PATH |
| Secrets | `<SECRETS_PATH>` | 例如含 `HF_TOKEN=` 的 env 檔（**勿提交 Git**） |
| Hugging Face cache | `<HF_CACHE>` | 例如 `~/.cache/huggingface` |
| NLTK data | `<PROJECT_ROOT>/.nltk_data` | 建議只認專案內目錄，避免混到 `$HOME/nltk_data` |
| TTS API | `127.0.0.1:9880` | 預設僅本機迴環；雙卡時再加 `9881` |
| 第二張 GPU 的 API | `127.0.0.1:9881` | 僅雙 API 方案使用 |

啟動腳本可 `source` 一份本機專用的 `local_tts/host_<hostname>.env`（該檔含真實路徑，**不要 push**）。

---

## 1. 常見問題類型與通用解法

### 1.1 路徑不一致

- **現象：** 文件／範例寫了別台路徑（例如舊機器的 `$HOME/code/...`），在新機器直接找錯目錄。  
- **解法：** 所有操作以 `<PROJECT_ROOT>`／`<DATA_DIR>` 為準；每台機器一份 `host_*.env`，不要假設別人的 home 布局。  
- **教訓：** 換機先改「主機鎖定」區塊，不要假設固定字串路徑。

### 1.2 參考音檔名繁簡／編碼不一致

- **現象：** `local_tts/common.py` 寫的檔名與磁碟上 `.wav` 不一致（繁簡、全半形），權重都在但角色顯示不可用。  
- **解法：** 讓 `ref_audio_path`／`prompt_text` 與實際檔名一致。  
- **教訓：** 可用性檢查三件齊：`*.ckpt` + `*.pth` + ref `.wav`。

### 1.3 角色名稱口誤

- 口語／ASR 可能聽錯角色名。以 `local_tts/common.py` 的 `ROLE_PROFILES` 與磁碟資產為準，不要憑印象新建別名。

### 1.4 SSH／帳號／密碼

- 金鑰、密碼、主機別名**一律不要寫進 Git**。  
- 多帳號共機時注意專案擁有者與 ACL；`git` 若報 dubious ownership，單次可用 `git -c safe.directory=<PROJECT_ROOT>`（勿隨意改全局 git config，除非使用者要求）。

### 1.5 依賴並非 100% 關在專案目錄內

| 通常在專案內 | 常在專案外（需自行對齊） |
|--------------|--------------------------|
| `.venv`、`local_tts/.venv` | `<PYTHON_PATH>`（uv 安裝的直譯器） |
| `local_tts/assets` 角色權重與參考音 | `<FFMPEG_PATH>`／yt-dlp／uv |
| `GPT_SoVITS/pretrained_models` | `<HF_CACHE>`、`<SECRETS_PATH>` |
| | 姊妹目錄 `<DATA_DIR>` |

搬專案＝搬程式＋assets＋venv；**仍要**帶工具鏈、secrets／HF，或在目標機重裝。

### 1.6 其他坑

- **PyPI `LangSegment`：** 與專案內建 `GPT_SoVITS/text/LangSegmenter` 衝突；應使用專案內 `LangSegmenter`，不要裝錯套件覆寫。  
- **`local_tts/.venv` 很瘦：** `start_api.sh` 靠 `PYTHONPATH` 串主 `.venv`。單獨開 `local_tts/.venv` 的 python 可能缺 `torch`／`numpy`，屬預期。  
- **`pyannote`／torchcodec 警告：** 靜態 ffmpeg 缺 shared libs 時可能出現；WhisperX 多半仍可用 soundfile 路徑。  
- **`resampy` 等執行期依賴：** API 回 400／缺模組時，裝進實際跑 API 的那個 venv 後重啟。

---

## 2. GPU 參數調整思路（不要抄死數字）

依顯存帶（見 Performance-Guide）調整，不要盲目複製別台的 batch：

| 項目 | 調整原則 |
|------|----------|
| TTS `batch_size` | 從文件建議值起跳；OOM 只降 batch（例如逐步 −8），**不要**關 `parallel_infer` |
| `max_text_length` | 與小說切段策略一致（常見鎖在約 5000 字／段） |
| `GPT_SOVITS_VITS_MICROBATCH`／`V5_*_BATCH` | 隨 VRAM 上調／回退 |
| 精度 | 常見 `fp16`（`is_half: true`） |
| TTS 使用 GPU | 預設單卡：`CUDA_VISIBLE_DEVICES=0`（避免雙 API 搶同一張卡） |
| 訓練 SoVITS／GPT batch | 可粗估 ≈ VRAM_GB/2 當起點，再依 OOM 微調 |
| UVR | HP3 → DeEchoAggressive（分開 process）等既有流程不變 |

寫入位置：本機 `host_*.env`、`local_tts/start_api.sh` 相關變數、以及你維護的 workflow 文件「主機表」（仍用佔位符描述）。

---

## 3. 缺項補齊清單（換機時核對）

| 項目 | 核對方式 |
|------|----------|
| `yt-dlp` | `command -v yt-dlp`；優先 standalone binary，避免舊系統 Python 跑壞 zipapp |
| `ffmpeg`／`ffprobe` | `command -v ffmpeg ffprobe` |
| `opencv-python-headless`（cv2） | 主 `.venv` 可 `import cv2` |
| UVR `HP3_all_vocals.pth` | 在 `tools/uvr5/uvr5_weights/` |
| secrets | `<SECRETS_PATH>` 存在；`HF_TOKEN` 由使用者自填 |
| `<DATA_DIR>/{01..05}_*` | 建好空目錄結構即可 |
| `.nltk_data` | 專案內目錄；內容可 symlink 到共用 nltk 資料 |
| 預設角色 | 與你實際有的權重／ref 一致（見 `ROLE_PROFILES`） |

---

## 4. 模型／角色管理

- 權重實體多在 `local_tts/assets/`；`GPT_weights_*`／`SoVITS_weights_*` 常為 symlink。  
- 新角色必須：權重 + 參考音 + `common.py` 註冊一致。  
- 缺資產的角色不要當預設；清理誤註冊可避免批次誤用。

---

## 5. 兩個工作流（怎麼跑）

### 5.1 Workflow B — TXT 小說 → 語音

```bash
cd <PROJECT_ROOT>
# 終端 1
./local_tts/start_api.sh --role <ROLE>   # 監聽 127.0.0.1:9880

# 終端 2
./local_tts/batch_tts.sh \
  --file-path <DATA_DIR>/03_novels/你的書.txt \
  --role <ROLE> \
  --output-dir local_tts/output/你的書_<ROLE> \
  --no-set-model

./local_tts/finish_audio.sh all \
  --input local_tts/output/你的書_<ROLE> \
  --max-size-mb 1024
```

停止 API（釋放顯存，轉完常要關）：

```bash
pkill -f api_v2.py; pkill -f local_tts.start_api
```

### 5.3 雙卡加速（給長篇／約 10MB 級小說）

#### 單埠 + `CUDA_VISIBLE_DEVICES=0,1`？**不可行**

GPT-SoVITS 的 `api_v2`／`TTS.py` 是**單一 `device`**（通常 `cuda`＝可見列表裡的 **cuda:0**）。把環境設成 `CUDA_VISIBLE_DEVICES=0,1` 只會讓行程「看得到」兩張卡，模型與推理仍全部在第一張；第二張會閒置，**不會**自動分載、也沒有 DataParallel 推理路徑。  
結論：**不能**靠「一個埠接兩張 GPU」加速；那不是設定問題，是架構如此。

若要單進程真雙卡，需大改（同一進程載兩份引擎分別 `.to("cuda:0")`／`.to("cuda:1")` 再自己排程）——目前專案**沒有**這條現成開關。

#### 可行做法：雙 API（兩埠）＝一卡一埠

實務上要雙卡並行，仍須開 **兩個 API 實例**（各綁一卡、各佔一埠），再用 `batch_dual_tts` 把同一本小說的 chunk **對半／交錯**丟給兩邊，寫進**同一個**輸出目錄（`0.wav`、`1.wav`…），最後 `finish_audio.sh all`。

**預期加速：** 約 **1.7×–1.9×** 牆鐘（不是整整 2×）。兩張卡各載一份模型。

**啟動（預設 GPU0→9880、GPU1→9881）：**

```bash
cd <PROJECT_ROOT>
./local_tts/start_dual_api.sh --role <ROLE>
# 自訂：--port0 9880 --port1 9881 --gpu0 0 --gpu1 1
# 埠被占時先停舊 API，或明確加 --force
```

**並行轉換 + 合併：**

```bash
./local_tts/batch_dual_tts.sh \
  --file-path <DATA_DIR>/03_novels/你的書.txt \
  --role <ROLE> \
  --output-dir local_tts/output/你的書_<ROLE>_dual \
  --server-url-a http://127.0.0.1:9880 \
  --server-url-b http://127.0.0.1:9881 \
  --partition half \
  --finish
```

- `--partition half`：前半／後半 chunk（預設）  
- `--partition interleave`：偶數／奇數 chunk  
- `--finish`：轉完自動 `finish_audio.sh all`  
- 過小 wav（預設 &lt;100KB）會拒絕，避免「HTTP 200 但 1 秒靜音」

**切段：** 不要手剪 TXT 再各跑一次 `batch_tts`（邊界會錯）。用 `batch_dual_tts`。

**停止：** `pkill -f api_v2.py; pkill -f local_tts.start_api`

單卡長篇仍用 §5.1。

### 5.2 Workflow C → A — 影片 URL → 抽音 → 清洗 → ASR → 訓練

1. **C：** `yt-dlp` 抽音 → `ffmpeg` 44.1k stereo（見 AI-Workflow）  
2. **品質閘門：** 必讀 Audio-Quality-Guide；未過禁止開訓  
3. **A：** UVR → WhisperX（`tools/whisperx_transcribe.sh`）→ 切片 → 特徵 → SoVITS／GPT  
4. 需要：`HF_TOKEN` 填進 secrets；接受 HF 門禁模型條款  

**限制：** secrets 空則部分 WhisperX／diarize 會卡；一次只跑一個重 GPU 任務。

---

## 6. 依賴怎麼裝／怎麼驗

```bash
cd <PROJECT_ROOT>
# 主環境（訓練／WebUI／WhisperX）
uv venv --allow-existing --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# 另需匹配的 torch/cuda 輪子

./local_tts/setup_uv.sh   # local_tts 工具 venv
```

快速檢查：`.venv` 能 `import torch, whisperx, cv2, librosa`；`ffmpeg`／`yt-dlp` 在 PATH；UVR HP3 權重存在；`local_tts` 腳本經 `PYTHONPATH` 能吃到主 venv。

---

## 7. 隔離／可搬遷建議

1. 程式＋`local_tts/assets`＋`pretrained_models`＋兩個 `.venv` 留在專案樹。  
2. 工具：在目標機重裝 ffmpeg／yt-dlp／uv，或改本機 `host_*.env`。  
3. 資料與輸出只寫 `<DATA_DIR>` 與 `local_tts/output`。  
4. Secrets／HF cache 不要進 Git。  
5. 每台機器一份 `local_tts/host_<hostname>.env`（gitignore），啟動腳本 source 它。

---

## 8. API 啟動／停止

- **單卡啟動：** `./local_tts/start_api.sh --role <ROLE>` → `http://127.0.0.1:9880/docs`  
- **雙卡啟動：** `./local_tts/start_dual_api.sh --role <ROLE>` → `:9880`（GPU0）+ `:9881`（GPU1）  
- **停止：** `pkill -f api_v2.py; pkill -f local_tts.start_api`  

`batch_tts.sh`／`batch_dual_tts.sh`／`finish_audio.sh` 可直接跑；API 必須在**同一台**（綁 `127.0.0.1`）。埠與 GPU 對應見 §5.3。

---

## 9. 交接檢查清單

- [ ] 本機路徑表／`host_*.env` 已填且未進 Git  
- [ ] `HF_TOKEN` 是否已填（要跑 diarize／門禁模型時）  
- [ ] 角色三件套是否齊（尤其 ref 檔名編碼）  
- [ ] 開 API 前 `nvidia-smi` 是否空閒  
- [ ] 小說流程：start_api → batch_tts → finish_audio → **停 API**  
- [ ] 長篇雙卡：start_dual_api → batch_dual_tts（--finish）→ **停 API**；抽查 wav 不是 ~32KB 靜音 stub  
- [ ] 訓練前過 Audio-Quality-Guide 閘門
- [ ] 成品外送：GoFile only；回傳 downloadPage／檔名／大小  

---

## 10. 成品音檔上傳（一律 GoFile）

之後所有 TTS／合併音檔對外分享，**只使用 GoFile**（`gofile.io`）。不要改用其他臨時檔案站。

### 10.1 能力與限制（官方／實測）

| 項目 | 說明 |
|------|------|
| 註冊 | 免注册即可 guest 上傳；API 亦可無 token 建立 guest |
| 單檔大小 | **無公布單檔上限**（曾實測上傳約 462MB 合併 mp3 成功） |
| 流量 | 免費約 **100 GB／30 天**（可能按 IP 計） |
| 保存 | 免費為 ephemeral：**閒置約 10 天過期**；期間有下載會續命 |
| Premium | 永久儲存與更高流量（見官網 Premium 頁）；本流程預設用免費 guest |

### 10.2 API 上傳方式

1. 取上傳節點：`GET https://api.gofile.io/servers` → 取 `data.servers[0].name`  
2. 上傳：`POST https://{server}.gofile.io/uploadFile`，`multipart/form-data`，欄位名 `file`  
3. 成功回應含 `data.downloadPage`（例如 `https://gofile.io/d/...`）→ **把這個連結回給使用者**

```bash
SERVER=$(curl -sS https://api.gofile.io/servers | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["servers"][0]["name"])')
curl -sS -F "file=@/path/to/audio.mp3" "https://${SERVER}.gofile.io/uploadFile"
```

也可用官方聚合端點：`POST https://upload.gofile.io/uploadfile`（行為相同，由上傳艦隊路由）。

### 10.3 中文檔名

- GoFile **支援中文檔名**（不是只能英文）。multipart 以 **UTF-8** 傳送時，回應的 `data.name` 會與送出的檔名一致。  
- **Python**（自組 multipart 或 Linux 上對含中文 basename 的檔案呼叫 curl）可直接用中文檔名。  
- **Windows 上的 curl** 常把中文檔名弄成亂碼（客戶端編碼問題，不是 GoFile 拒收）。不穩時：  
  - 上傳前把對外檔名改成英文（例如 `class_nightmare_game_137_realman.mp3`），或  
  - 用 Python 上傳並帶 `filename` + `filename*=UTF-8''…`（RFC 8187）。  
- 不需要對「整段檔名」做無意義的 URL encode；`filename*` 的 percent-encoding 僅用於 multipart 標頭。

建議腳本策略：**先試中文檔名 → 若失敗或回傳名不符再自動改英文檔名重傳**。

### 10.4 大檔分片（可選）

單檔通常可直接上。若環境不穩或需要分段傳：

1. `tar czf name.mp3.tar.gz name.mp3`（或既有壓縮包）  
2. 再切成約 **100MB** 一片：`split -b 100m -d -a 3 name.mp3.tar.gz name.mp3.tar.gz.part`  
   → 得到 `…part000`、`…part001`、`…part002`…  
3. **每一片都上傳到 GoFile**（可同一 guest folder），把各片下載頁或資料夾頁回給使用者。  
4. 對方下載齊後：`cat …part000 …part001 … > name.mp3.tar.gz` → `tar xzf` 還原。

### 10.5 上傳完成後給使用者的流程

1. 確認回應 `status=ok` 且有 `downloadPage`。  
2. 回報：**平台=GoFile**、**連結**、**實際上傳檔名**、**位元組大小**、**成功與否**。  
3. 遠端合併檔在使用者確認已下載前先保留；確認後再清工作產物（專案／設定／參考音保留）。

### 10.6 檢查清單（音檔外送）

- [ ] 只用 GoFile  
- [ ] 中文檔名優先；Windows curl 亂碼則改英文或改 Python  
- [ ] 超大或不穩時才分片（tar.gz → ~100MB parts）  
- [ ] 把 `downloadPage` 明確回給使用者  
