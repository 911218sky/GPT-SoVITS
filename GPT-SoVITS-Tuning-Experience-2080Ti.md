# GPT-SoVITS 調優實戰經驗 — sbplab-2080ti-x2（2026-12-01）

> 這份文件記錄 2026-12-01 在 sbplab-2080ti-x2（2× RTX 2080 Ti 11GB）上的一次完整調優過程：
> 用什麼方法診斷、瓶頸在哪、每組參數實測多少、最後為什麼選這組當預設。
> 後續接手的 AI 或人請先讀這份，再決定要不要改參數；改之前請照「分析流程」重跑一遍，不要憑感覺改。
> 配套文件：`GPT-SoVITS-Performance-Guide.md`（原理與參數說明）、`GPT-SoVITS-TTS-Speed-Tuning.md`（3060 Ti 的舊實測）。

## 0. 結論先講（目前預設）

| 參數 | 值 | 位置 |
|---|---|---|
| `GPT_SOVITS_T2S_MAX_BATCH` | 16 | `local_tts/host_sbplab-2080ti-x2.env`（可覆寫） |
| `GPT_SOVITS_VITS_MICROBATCH` | 48 | 同上 |
| `GPT_SOVITS_FAST_SPLIT` | 20 | 同上 |
| `DEFAULT_BATCH_SIZE` | 96 | `local_tts/batch_tts.py` |
| `DEFAULT_MAX_TEXT_LENGTH` | 5000 | 同上 |
| `batch_threshold` / `top_k` / `fragment_interval` | 0.75 / 15 / 0 | 同上（維持文件建議值） |

實測（穩態字/秒，見第 2 節量法）：

- **單卡極限 ≈ 283–288 字/秒**（預設組 283.3，顯存峰值 7.7G；拉滿組 32/64/128 達 288.1 但峰值 10.2G，不採用）
- **雙卡並行 ≈ 510–550 字/秒**（2026-12-01 用新預設實測 513.1；同日稍早測過 546，差距來自共用機 CPU 負載波動）
- 原始參數（8/24/72）單卡 266.7–269.8 → 預設組只快約 **+6%**。原因見第 3 節：這台的瓶頸不在 GPU 參數。

## 1. 環境（實測確認，不要相信舊文件）

- 機器：sbplab-2080ti-x2，CentOS Stream 9，2× RTX 2080 Ti 11GB，124Gi RAM，**多人共用**
- Python 3.10.21；torch/torchvision/torchaudio **2.8.0+cu128**，CUDA 12.8，driver 570.124.06
- funasr 1.4.28、onnxruntime 1.23.2、ffmpeg 7.0.2（`/data/sky/.local/bin/ffmpeg`）
- 專案：`/data/sky/agents/GPT-SoVITS`，資料：`/data/sky/agents/GPT-SoVITS-DATA/`

## 2. 分析流程（照這個順序做）

### 2.1 先確認 API 實際吃到的參數

啟動 API 後，從 process 的 environ 驗證，不要假設 env 有生效：

```bash
cat /proc/<api_pid>/environ | tr '\0' '\n' | grep -i "GPT_SOVITS\|CUDA_VISIBLE"
```

`host_sbplab-2080ti-x2.env` 的參數都是 `${VAR:-預設}` 形式，啟動時可用同名環境變數覆寫單次值。

### 2.2 用 TTS_TIMING 看分段耗時（找瓶頸，不要先掃參數）

```bash
GPT_SOVITS_TTS_TIMING=1 ./local_tts/start_api.sh --role 真人男 --port 9880
```

每個 chunk 會印出 `text_wait / text_cpu / t2s / vits / post`。先看哪一段最大，再決定掃哪個參數：

- `text_wait` 大 → CPU 文字處理（BERT 前端）跟不上，GPU 參數掃再多也沒用
- `t2s` 大 → 掃 `T2S_MAX_BATCH`、`batch_size`
- `vits` 大 → 掃 `VITS_MICROBATCH`

### 2.3 量法：穩態字/秒（排除暖機）

- 樣本：真實小說文字 20,000 字（本次用 `03_novels/369.txt` 前 2 萬字）
- 每組跑完整個樣本，**丟掉 chunk 0**（含模型/參考音訊暖機與 SV embedding 計算），
  用其餘 chunk 的 `總字數 ÷ 總 client_wall` 當穩態速度
- 同時用 `nvidia-smi` 每秒取樣記錄顯存峰值；長書安全線建議峰值 ≤ 9G（11G 卡留餘裕給長句突波）
- `bench_sweep.sh` 是文件建議的掃參數工具（Phase1 掃 batch×每段字數，Phase2 微調），
  但它用 6,000 字小樣本、量法含暖機，**winner 必須再用上面的穩態量法驗證**（見 4.3 的教訓）

### 2.4 掃的順序

1. env 側：`T2S_MAX_BATCH` × `VITS_MICROBATCH` × `batch_size`（改 env 要重啟 API）
2. 請求側：`bench_sweep.sh` 掃 `batch_size` × `max_text_length`、`batch_threshold`、`top_k`、`cut`、`fragment_interval`
3. `FAST_SPLIT`（改 env 要重啟 API）
4. 組合驗證：把各側最佳組合成一組，用穩態量法跑 20k 樣本確認，再寫成預設
5. 雙卡驗證：兩張卡各起一個 API（9880/9881），樣本對半並行跑，量總吞吐

## 3. 這台的瓶頸診斷（2026-12-01 實測）

原始參數、每 chunk 約 4,800 字、暖機後每 chunk 總耗時約 17–18 秒：

| 階段 | 耗時 | 佔比 |
|---|---|---|
| text_wait（等 CPU 文字處理） | 6.1–6.8 s | ~38% |
| t2s | 5.7–6.7 s | ~34% |
| vits | 3.9–4.3 s | ~24% |
| post | ~0.25 s | ~1% |

- `text_cpu` 本身約 10 s/chunk；這台是共用機，CPU 被其他使用者分走，文字處理排隊就是最大單項
- step graph 有啟用、零 fallback（log 確認），`parallel_infer` / `split_bucket` 都開著
- 結論：GPU 側參數全部拉滿也只有 +7%，因為瓶頸在 CPU 前端；想要再快，要嘛減少 CPU 負載（避開尖峰時段、雙卡時注意 CPU 共用損耗），要嘛改前端實作，不是掃 GPU 參數

## 4. 實測數據

### 4.1 env 側掃描（單卡，20k 樣本，穩態字/秒）

| 組 | T2S | VITS | batch | 字/秒 | 顯存峰值 |
|---|---|---|---|---|---|
| A 原始 | 8 | 24 | 72 | 269.8 | 5,687 MiB |
| B | 16 | 32 | 72 | 274.7 | 5,501 MiB |
| C | 24 | 48 | 96 | 285.0 | 8,273 MiB |
| E | 16 | 48 | 96 | 286.5 | 7,943 MiB |
| D 拉滿 | 32 | 64 | 128 | 288.1 | 10,237 MiB |

D 只比 E 快 0.6%，顯存卻逼近 11G 上限，長書有 OOM 風險，不採用。

### 4.2 bench_sweep（請求側，6k 樣本，含暖機量法）

- Phase1：batch {32,40,48,56,64,72} × 每段字數 {1200,1600,2000,2400} 共 24 組
- Phase2 微調後 winner：`bs=72, len=2400, thr=0.75, top_k=15, cut=auto, frag=0.01`，
  confirm 平均 260.8 字/秒，vs 預設 247.0（+5.6%）
- `thr=0.9`（260.9）與 `frag=0.01` vs `0.0`（261.4 vs 259.4–260.5）都在誤差範圍內；
  `fragment_interval` 依文件建議維持 0（小說不要寫回靜音間隔）

### 4.3 組合驗證（穩態量法）— bench winner 在長文本下不成立

| 組 | env | FAST_SPLIT | len | batch | 字/秒 | 顯存峰值 |
|---|---|---|---|---|---|---|
| V1 基準 | 8/24 | 20 | 5000 | 72 | 266.7 | 5,433 MiB |
| V2 bench winner 請求側 | 8/24 | 20 | 2400 | 72 | 256.9 | 5,897 MiB |
| **V4 採用** | **16/48** | **20** | **5000** | **96** | **283.3** | **7,721 MiB** |
| V3 | 16/48 | 20 | 2400 | 96 | 270.3 | 6,305 MiB |
| V3b | 16/48 | 20 | 2400 | 72 | 261.8 | 5,857 MiB |
| V5 | 16/48 | 16 | 2400 | 96 | 273.0 | 6,759 MiB |
| V6 | 16/48 | 16 | 5000 | 96 | 276.4 | 8,865 MiB |

教訓：

- `len=2400` 在 bench 的 6k 小樣本上贏，但 20k 樣本穩態下輸給 `len=5000`（256.9 vs 266.7、270.3 vs 283.3）。
  每段字數越小，請求數越多，單次請求固定開銷（文字處理排隊、參考音訊處理）被放大。
  **小樣本 bench 的結論不能直接套到整本書，一定要用接近真實長度的樣本驗證。**
- `FAST_SPLIT=16` 在這台比 20 慢（276.4 vs 283.3），和 3060 Ti 文件的趨勢不同，維持 20。
- 雙卡並行（V4 預設）：GPU0 258.7 + GPU1 254.4 = **513.1 字/秒**（2026-12-01 用新預設、無覆寫實測；單卡 283×2=566，雙卡時每卡掉約 9%，是 CPU 前端共用的損耗，同日稍早曾測到 546，隨共用機負載波動）。

## 5. 不要動的參數（文件已驗證，動了會變慢或出問題）

- `parallel_infer`、`split_bucket`：開
- `EMPTY_CACHE=0`：每請求清快取會讓速度從 ~320 掉到 ~270
- `CUDAGraph=0`、`T2S_STEP_GRAPH=1`、`speed_factor=1.0`、`fragment_interval=0`（小說）
- `top_k=15`、`batch_threshold=0.75`：Phase2 掃過，沒有更好的

## 6. 操作注意事項（這次踩過的坑）

- 殺 API 用 `pkill -f "[a]pi_v2.py"`：直接寫 `pkill -f api_v2.py` 會匹配到自己 shell 的命令列，把自己殺掉
- 遠端背景任務要用 `nohup ... > log 2>&1 < /dev/null & disown`，否則 SSH 連線會被子程序的 stdout 吊住
- 這台的 `rm` 是垃圾桶包裝，真的要刪用 `/bin/rm`
- 改 env 預設前先備份（本次備份：`host_sbplab-2080ti-x2.env.bak-20261201-prebest`、`batch_tts.py.bak-20261201-prebest`），改完 `source` 一次 env 確認值、`py_compile` 確認語法
- 上傳 gofile 用 `local_tts/gofile_upload_cn_fallback.py`（2026-12-01 已改走 curl，11–15 MB/s；舊 urllib 版只有 ~39 KB/s）
- 共用機：不要清別人正在跑的程序的資源；GPU/CPU 數字會隨其他使用者波動，比較參數時盡量在同一時段連續測

## 7. 之後想再快的方向（未做，依效益排序）

1. **TTS 與 finish_audio 重疊**：文件估計牆鐘時間約 +12%（轉檔同時做去靜音/合併）
2. **CPU 前端**：text_wait 佔 38%，是目前最大單項；可研究 BERT 前端批次化或避開共用機尖峰
3. **雙卡分工**：整本書拆兩半兩卡並行（本次 369 章就是這樣跑的，約 25 分鐘轉完 85 萬字）
