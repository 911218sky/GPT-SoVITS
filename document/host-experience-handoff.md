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
| TTS API | `127.0.0.1:9880` | 預設僅本機迴環 |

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

- **啟動：** `./local_tts/start_api.sh --role <ROLE>`（約十餘秒後 `http://127.0.0.1:9880/docs` 應可連；閒置載入會佔部分 VRAM）  
- **停止：** `pkill -f api_v2.py; pkill -f local_tts.start_api`  

`batch_tts.sh`／`finish_audio.sh` 可直接跑；API 必須在**同一台**（綁 `127.0.0.1`）。

---

## 9. 交接檢查清單

- [ ] 本機路徑表／`host_*.env` 已填且未進 Git  
- [ ] `HF_TOKEN` 是否已填（要跑 diarize／門禁模型時）  
- [ ] 角色三件套是否齊（尤其 ref 檔名編碼）  
- [ ] 開 API 前 `nvidia-smi` 是否空閒  
- [ ] 小說流程：start_api → batch_tts → finish_audio → **停 API**  
- [ ] 訓練前過 Audio-Quality-Guide 閘門  
