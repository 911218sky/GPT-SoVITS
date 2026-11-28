# 主機交接與常見問題

給接手安裝、換機或排查環境問題的人類／AI。操作步驟以正式 playbook 為準，本文件只補路徑約定與常見踩坑。

| 主題 | 文件 |
|------|------|
| Workflow A／B／C、閘門、顯存 | [`../GPT-SoVITS-AI-Workflow.md`](../GPT-SoVITS-AI-Workflow.md) |
| 專案總覽與資料夾 | [`../GPT-SoVITS-Operations-Guide.md`](../GPT-SoVITS-Operations-Guide.md) |
| 小說批次 TTS、合併、**GoFile 上傳** | [`../local_tts/README.md`](../local_tts/README.md) |
| 訓練指令 | [`../GPT-SoVITS-Training-Guide.md`](../GPT-SoVITS-Training-Guide.md) |
| 語速／吞吐調校 | [`../GPT-SoVITS-TTS-Speed-Tuning.md`](../GPT-SoVITS-TTS-Speed-Tuning.md) |
| 環境安裝 | [`../GPT-SoVITS-Environment-Setup.md`](../GPT-SoVITS-Environment-Setup.md) |

---

## 1. 本機路徑約定

每台機器維護一份未進 Git 的 `local_tts/host_<hostname>.env`（可由啟動腳本 `source`）。建議欄位：

| 用途 | 佔位符 | 說明 |
|------|--------|------|
| 專案根目錄 | `<PROJECT_ROOT>` | 含 `api_v2.py`、`local_tts/` |
| 使用者資料目錄 | `<DATA_DIR>` | 建議與專案同層的 `GPT-SoVITS-DATA` |
| Python 3.10 | `<PYTHON_PATH>` | uv／conda 安裝的直譯器 |
| 工具 PATH | — | `ffmpeg`、`ffprobe`、`yt-dlp`、`uv` |
| Secrets | `<SECRETS_PATH>` | 如 `HF_TOKEN=`（**勿提交 Git**） |
| Hugging Face cache | `<HF_CACHE>` | 例如 `~/.cache/huggingface` |
| NLTK data | `<PROJECT_ROOT>/.nltk_data` | 優先使用專案內目錄 |
| TTS API | `127.0.0.1:9880` | 預設本機迴環 |

操作一律以佔位符對應的實際路徑為準，不要假設其他機器的 home 布局。

---

## 2. 常見問題

### 2.1 路徑不一致

文件或舊筆記中的絕對路徑在新機器上無效。先填路徑表／`host_*.env`，再執行腳本。

### 2.2 參考音檔名編碼

`local_tts/common.py` 的 `ref_audio_path`／`prompt_text` 必須與磁碟上的 `.wav` 檔名完全一致（繁簡、全半形）。角色可用條件：`*.ckpt` + `*.pth` + ref `.wav` 三者齊備。

### 2.3 角色名稱

以 `ROLE_PROFILES` 與 `local_tts/assets/` 為準，不要依口誤或 ASR 結果任意新增別名。

### 2.4 憑證與權限

SSH 金鑰、密碼、主機別名、Token **不得寫入 Git**。共機時注意目錄擁有者與 ACL；若 `git` 報 dubious ownership，單次可使用 `git -c safe.directory=<PROJECT_ROOT>`（非經使用者要求勿改全局 git config）。

### 2.5 依賴位置

| 通常在專案內 | 常在專案外 |
|--------------|------------|
| `.venv`、`local_tts/.venv` | `<PYTHON_PATH>` |
| `local_tts/assets` | `ffmpeg`／`yt-dlp`／`uv` |
| `GPT_SoVITS/pretrained_models` | `<HF_CACHE>`、`<SECRETS_PATH>`、`<DATA_DIR>` |

搬遷程式樹時仍需在目標機對齊工具鏈與 secrets，或重新安裝。

### 2.6 其他

- 使用專案內 `GPT_SoVITS/text/LangSegmenter`，不要安裝會衝突的 PyPI `LangSegment`。
- `local_tts/.venv` 為輕量工具環境；`start_api.sh` 透過 `PYTHONPATH` 串接根目錄 `.venv`。單獨用 `local_tts/.venv` 的 Python 可能缺少 `torch`／`numpy`，屬預期。
- API 回 400／缺模組（如 `resampy`）時，安裝到實際執行 API 的那個 venv 後重啟服務。

---

## 3. GPU 參數

依 [`../GPT-SoVITS-Performance-Guide.md`](../GPT-SoVITS-Performance-Guide.md) 與 [`../GPT-SoVITS-TTS-Speed-Tuning.md`](../GPT-SoVITS-TTS-Speed-Tuning.md) 的顯存帶調整 `batch_size`／文本長度。不要直接複製其他機器的數字。

預設 TTS API：`CUDA_VISIBLE_DEVICES=0`，埠 `9880`。多實例並行時，每個行程各自指定可見裝置與埠（見 `local_tts/start_dual_api.sh`、`batch_dual_tts.sh`）。

---

## 4. 工作流索引

### 4.1 小說 → 語音（Workflow B）

```bash
cd <PROJECT_ROOT>
./local_tts/start_api.sh --role <ROLE>
./local_tts/batch_tts.sh \
  --file-path <DATA_DIR>/03_novels/novel.txt \
  --role <ROLE> \
  --output-dir local_tts/output/novel_<ROLE> \
  --no-set-model
./local_tts/finish_audio.sh all --input local_tts/output/novel_<ROLE>
# 對外分享：見 local_tts/README.md「成品音檔上傳（GoFile）」
pkill -f api_v2.py; pkill -f local_tts.start_api
```

### 4.2 影片 → 資料集 → 訓練（Workflow C → A）

依 AI Workflow：下載／抽音 → Audio-Quality-Guide 閘門 → UVR → WhisperX → 切片 → 訓練。`HF_TOKEN` 與門禁模型條款需事先就緒。一次只跑一個重 GPU 任務。

---

## 5. 環境檢查

```bash
cd <PROJECT_ROOT>
uv venv --allow-existing --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
./local_tts/setup_uv.sh
```

確認：`.venv` 可 `import torch`（以及實際會用的套件）；`ffmpeg`／`yt-dlp` 在 PATH；UVR 權重存在；`local_tts` 腳本能經 `PYTHONPATH` 使用根目錄 `.venv`。

---

## 6. 隔離建議

1. 程式、`local_tts/assets`、`pretrained_models`、兩個 `.venv` 留在專案樹。
2. 工具在目標機重裝，或以 `host_*.env` 指向本機路徑。
3. 小說與輸出寫入 `<DATA_DIR>` 與 `local_tts/output`。
4. Secrets 與 HF cache 不進 Git。
5. 每機一份 `local_tts/host_<hostname>.env`（已在 `.gitignore`）。

---

## 7. 交接檢查清單

- [ ] `host_*.env`／路徑表已填且未進 Git
- [ ] 需要 diarize／門禁模型時 `HF_TOKEN` 已就緒
- [ ] 角色三件套齊備（含 ref 檔名）
- [ ] 開 API 前 `nvidia-smi` 顯示顯存可用
- [ ] 小說：`start_api` → `batch_tts` → `finish_audio` → 停止 API
- [ ] 訓練前通過 Audio-Quality-Guide 閘門
- [ ] 成品外送：依 `local_tts/README.md` 使用 GoFile，並回傳 `downloadPage`／檔名／大小
