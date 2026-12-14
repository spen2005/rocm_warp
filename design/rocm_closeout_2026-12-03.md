# ROCm Warp 移植階段結案報告

2026-12-03｜Radeon AI PRO R9700｜MuJoCo Warp `three_humanoids`

原版 MuJoCo Warp 可透過 `import warp as wp` 和既有的 `cuda:0` 裝置名稱執行 AMD GPU 模擬。`rocm_warp` 主分支以專案內 HIP runtime 和調校設定跑出 **512,608 world-steps/s**，較先前的 **410,141** 快 **25.0%**。線搜尋改用保留原子語義的 CAS 後，完整圖層實驗平均達 **550,023 world-steps/s**，24／33 個事件區間達標。

**驗收結論。** 原版下游的後端替換已可用。效能尚未達到 NVIDIA 公開成績的三分之一，最新原始碼的全套回歸與完整 API 行為等價也尚未驗收。

## 實測吞吐量

| 配置 | world-steps/s | NVIDIA 吞吐量占比 | 33 個事件區間達標數 |
|---|---:|---:|---:|
| 歷史調校版 | 410,141 | 18.58% | — |
| `rocm_warp`，標準 HIP 7.14，預設設定（前版 `e62b39ca6` 單次） | **313,401** | **14.20%** | **0 / 33** |
| Hessian 合入前的 `rocm_warp`，標準 HIP 7.14，調校 | **489,283** | **22.16%** | **11 / 33** |
| RNE 合入前的 `rocm_warp`，專案內 HIP runtime，調校 | **496,581** | **22.49%** | **21 / 33** |
| RNE 合入後的 `rocm_warp`，專案內 HIP runtime，調校（單次） | **498,324** | **22.57%** | **21 / 33** |
| Hessian 合入後的 `rocm_warp`，專案內 HIP runtime，調校（配對平均） | **507,309** | **22.98%** | **21 / 33** |
| Hessian 合入後的 `rocm_warp`，相同配置主分支重跑（單次） | **508,343** | **23.03%** | **21 / 33** |
| 相機與選配 `com_vel` 合入後，主分支重跑（單次） | **512,608** | **23.22%** | **23 / 33** |
| 稀疏 Hessian、前綴重用、broadphase 合併實驗 | **512,581** | **23.22%** | **21 / 33** |
| 上述合併實驗再加入 `com_vel` 共享記憶體最佳化 | **516,559** | **23.40%** | **22 / 33** |
| 再加入 `camlight` 工作群組排程（配對平均） | **516,676** | **23.40%** | **22 / 33** |
| 再加入 `kinematics2` 融合（配對平均） | **516,688** | **23.40%** | **24 / 33** |
| 相同實驗組合改用主分支的 Hessian 和 RNE（配對平均） | **519,093** | **23.51%** | **24 / 33** |
| 再融合稀疏力歸零與累加（配對平均） | **521,658** | **23.63%** | **24 / 33** |
| 再融合初始 Hessian 寫入與稀疏組裝，同時使用主分支的相機與速度核心（配對平均） | **528,833** | **23.96%** | **24 / 33** |
| 再換用線搜尋的 FP32 CAS 原子更新（配對平均） | **550,023** | **24.91%** | **24 / 33** |
| NVIDIA 公開對照，RTX PRO 6000 Blackwell | 2,207,603 | 100% | — |
| NVIDIA 吞吐量的三分之一 | **735,868** | 33.33% | 33 / 33 加整步 wall |

- 稀疏約束力的四筆批次讀取有兩組四輪配對。標準 HIP 從 485,815 升到 489,283 world-steps/s（**+0.71%**），專案版 HIP 從 491,655 升到 496,581（**+1.00%**）。原版 MuJoCo Warp 保持乾淨，48 個場景 GPU 模組只有稀疏力 kernel 的機器碼不同。 [標準與獨立 HIP 配對](../../.rocm-validation/nightly/stage-third/sparse-force-load4/production/README.md)
- 調校比較固定使用乾淨的下游 `01eb45d02b457683de08e4d03db24c80dfc106b7`、8,192 個 worlds、1,000 步、`nconmax=100` 及 `njmax=192`。透過外部啟動器啟用圖內常駐暫存，並設定 `WARP_EXPERIMENTAL_HIP_HSA_CONDITIONAL=device`、`WARP_EXPERIMENTAL_HIP_COALESCE_LOCAL_FP32=1`、`AMD_OPT_FLUSH=0`。熱跑以候選／對照／對照／候選順序量測，每種配置各兩輪，排除 JIT 時間。每輪皆通過原 benchmark 的最終位置 NaN 檢查。
- 前版的預設設定單次重跑直接呼叫原版 CLI，使用相同場景和量測參數。計時 26.139 秒，首次 JIT 的 72.281 秒另計。8,192 個 worlds 的最終位置均通過 NaN 檢查。 [原始紀錄](../../.rocm-validation/nightly/stage-third/closeout/default-e62b39ca6.log) · [預設設定階段數據](../../.rocm-validation/nightly/stage-third/closeout/default-e62b39ca6-stages.csv)
- NVIDIA 對照固定為同一下游 commit 的 2026-11-25 公開紀錄。百分比比較的是兩張實體 GPU 在此場景的吞吐量。公開紀錄的整步為 3.711 ms，故三分之一速度的整步上限為 **11.132 ms**。 [Nightly 頁面](https://google-deepmind.github.io/mujoco_warp/nightly/#three_humanoids) · [固定 JSONL 快照](../../.rocm-validation/nightly/three_humanoids.jsonl)

主分支重跑距目標還差 **223,260 world-steps/s**。最快完整場景實驗還差 **185,844 world-steps/s**，需再提高 **33.8%**。獨立 runtime 是可選的 ABI 相符 HIP 7.14 Linux 補丁。 [主分支逐階段數據](../../.rocm-validation/nightly/stage-third/comvel-prefetch/integrated-camera-gather-score.csv) · [合併實驗逐階段數據](../../.rocm-validation/nightly/stage-third/panel-finite-certs/score-ls-S.csv) · [HIP 補丁與建置方式](../tools/rocm_event_cut/README.md)

## 仍超過預算的階段

最新合併實驗的整步為 **14.893943 ms**，距 **11.132438 ms** 預算差 **3.761505 ms**。其中 `solve` 為 **11.557729 ms**，距 **7.747833 ms** 預算差 **3.809896 ms**，占整步約 **78%**。另八個超出預算的事件為 `step`、`forward`、`kinematics`、`kinematics1`、`make_constraint`、`fwd_velocity`、`passive` 和 `rne`。 [最新合併實驗的 33 個事件](../../.rocm-validation/nightly/stage-third/panel-finite-certs/score-ls-S.csv)

下表保留 Hessian 與 RNE 合入前的兩套 HIP 配對結果。每個數字是 8,192 個 worlds 執行一步的毫秒數。各行可以包含其他行，超額時間不能直接相加。

| 測量區間 | 標準 HIP | 獨立 HIP | 三倍 NVIDIA 預算 | 獨立 HIP 超額 |
|---|---:|---:|---:|---:|
| **整步 wall** | **16.743** | **16.497** | **11.132** | **5.364** |
| `forward` | 16.146 | 15.914 | 10.599 | 5.315 |
| `step` | 16.625 | 16.378 | 11.075 | 5.302 |
| **`solve`** | **13.010** | **12.995** | **7.748** | **5.247** |
| `fwd_velocity` | 0.646 | 0.617 | 0.418 | 0.199 |
| `rne` | 0.288 | 0.289 | 0.158 | 0.131 |
| `make_constraint` | 0.815 | 0.816 | 0.756 | 0.060 |
| `com_vel` | 0.222 | 0.222 | 0.163 | 0.058 |
| `kinematics1` | 0.194 | 0.192 | 0.175 | 0.018 |
| `passive` | 0.084 | 0.084 | 0.073 | 0.012 |
| `nxn_broadphase` | 0.263 | 0.263 | 0.256 | 0.007 |
| `camlight` | 0.051 | 0.052 | 0.047 | 0.004 |
| `kinematics` | 0.259 | 0.239 | 0.236 | 0.004 |

HIP 補丁讓相鄰且依賴相同的預設事件共用同一個硬體時間戳及記憶體屏障。每個事件仍保有獨立 handle 與重記語義。兩套 runtime 的部分達標數差異來自在這個模型沒有 GPU 工作的區間。兩套 runtime 的前向加速度與 Euler 都已達標。

### 求解器

`solve` 占專案內 runtime 整步耗時的 **78.8%**。它超出自身預算 **5.247 ms**，相當於整步缺口的 **97.8%**。若其餘時間維持原樣，只把求解器降到 7.748 ms，整步約為 **11.250 ms**，還需省 **0.117 ms**。

| R9700 求解器內部 | 每步取樣平均 |
|---|---:|
| 初次及迭代的區塊 Cholesky | **4.450 ms** |
| 稀疏約束力 | **1.712 ms** |
| 稀疏 Hessian 組裝 `JTDACJ` | **1.693 ms** |
| 迭代線搜尋 | **1.224 ms** |

這些數字取自標準 HIP 前一版 `e62b39ca6` 的十個穩態取樣，四組區間沒有與其他已標記 kernel 重疊。GPU 時戳本身會增加成本。公開 NVIDIA 紀錄沒有同一層級的 kernel 拆解，因此目前可定位 AMD 的成本分布，無法逐項歸因跨 GPU 的差距。 [求解器取樣](../../.rocm-validation/nightly/stage-third/solver-attribution/accepted-predictor.csv)

## 相容性與正確性

| 驗收項目 | 實測或稽核結果 |
|---|---|
| 公開 API | 對比上游 Warp `98d6b5ed5`，**643 / 643** 頂層名稱相符，含類別成員及公開子模組共有 **3,940 / 3,940** 個符號及呼叫形式相符。下游引用其中 197 個。另十個下游路徑使用內部屬性或選用 OptiX 名稱；公開清單未列入這些項目。 [逐項 API 矩陣](rocm_api_matrix.csv) |
| 下游完整回歸 | 在凍結版本 `c5323e778`、R9700、標準 HIP 和一般後端替換設定，乾淨下游的 **4,128 例有 4,093 通過、35 跳過、0 失敗**。現行版本已有重點回歸、整場驗證與軌跡比對。 [預設設定完整測試清冊](../../.rocm-validation/alias-only/downstream-20261202/suite714-default-c5323e778-c7vgW4/case-ledger.csv) |
| Warp 自身回歸 | 前版 `e62b39ca6` 在 CPU／gfx1036 的 codegen 和 atomic 套件 **393 通過、1 跳過**，並在 R9700 驗證跨串流競爭、回傳的原子前值、陣列改綁與共享記憶體邊界。現行版的 R9700 Cholesky 重點測試兩項均通過，另逐位元比對 10,368 個注入特殊浮點數的求解結果。歷史凍結版 `ecce219af` 的 CPU／R9700 全套 11,083 個測試 ID 中，10,864 通過、194 含跳過、25 含失敗或錯誤；後續修正有個別驗證，現行版全套結果尚待重跑。 [重點測試](../../.rocm-validation/nightly/stage-third/sparse-force-classify/production-predictor/actual/README.md) · [全套紀錄](rocm_validation.md) |
| 軌跡 | R9700 的 `three_humanoids` 16 步 qpos/qvel 對原版 Warp CPU 以 `atol=rtol=5e-5` 逐元素比較全部通過。對 C MuJoCo，第三步右腳踝有一個 qvel 成分超過該容差，對照也有相同差異。先前 pendula／humanoid 的 16 步對 C MuJoCo 和 Warp CPU 均通過原容差。8,192-world、1,000 步吞吐量測試的 NaN 檢查只覆蓋最後位置。 [三人形比較紀錄](../../.rocm-validation/nightly/stage-third/mass27-pivot-reuse/traj-B-final.log) |
| `wp.capture_while`、事件和記憶體 | 保留原 API，R9700 調校場景使用 GPU 條件圖執行。gfx1036 的條件 capture 套件在標準與獨立 HIP 各 **49 通過、2 跳過**。獨立 runtime 另驗證事件重記、重綁、跨串流等待和主機可見性。調校場景 AMD 回報 2,287,992,832 bytes，NVIDIA 回報 1,969,225,728 bytes，兩者的資料配置均為 1,185,906,696 bytes。 [同步與記憶體驗證](rocm_validation.md) |
| 硬體限定行為 | 內嵌 PTX、OptiX、CUDA block cluster 與部分 profiling API 仍有各自的平台限制。HIP AOT／APIC 可執行物受 GPU target ID 限制。完整 API 行為等價的判定仍需依逐項執行證據。 [運算、數值、速度與限制清單](rocm_operations.md) |

## 驗證後保留的實作與候選

- 主線已合入 AMD 裝置、編譯與執行後端、GPU 條件迴圈、tile 與稀疏求解最佳化，以及有實際地址檢查與回退路徑的 FP32 原子更新。下游測試工作樹保留 `01eb45d02` 原始碼。
- 已加入 27×27 Cholesky 的反向代入改良。完成一列後保存該 lane 的結果，後續各列依原順序使用。在 gfx1201 的融合運算路徑固定原本的 FMA 運算元順序，通過有限值與 NaN、無限值、帶符號零的逐位元檢查。完整場景的前向加速度達標，Euler 在當時的專案內 HIP 仍差 0.011334 ms。 [Cholesky 測試與配對](../../.rocm-validation/nightly/stage-third/mass27-pivot-reuse/README.md)
- 已合入 Euler 的帶符號零操作數改良。符合條件的更新仍執行 compare-and-swap 並驗證原值。標準 HIP 的 Euler 降到 **0.473568 ms**，比預算多 **2.618 µs**，專案內 HIP 降到 **0.476352 ms**，比預算多 **5.401 µs**。R9700 的原子操作前值、帶符號零與競爭測試通過。 [Euler 測試與配對](../../.rocm-validation/nightly/stage-third/euler-zero-cas/README.md)
- 已合入 JTDACJ 四筆稀疏資料的讀取排程。R9700 正常 Warp 啟動的單 kernel 從 **1.702 降到 1.664 ms**，75,497,472 個 FP32 輸出逐位元一致。與現行 Euler 版本配對時，solve 在標準 HIP 省 0.038297 ms，在專案內 HIP 省 0.009322 ms。 [JTDACJ 數值與量測](../../.rocm-validation/nightly/stage-third/jtdacj-phased-load/README.md)
- 已合入 Euler 位置更新的純量執行緒分組。Euler 在標準 HIP 為 **0.466194 ms**，在專案內 HIP 為 **0.469466 ms**，均低於 **0.470951 ms** 的預算。相同 8-world 場景的 16 步捕獲軌跡與未分組 GPU 版通過既定容差，128 個 solver 迭代計數相同。 [位置更新測試](../../.rocm-validation/nightly/stage-third/euler-position-layout/README.md)
- 已合入稀疏力向量的批次讀取。R9700 的三組還原輸入各有 663,552 個輸出值逐位元一致，CPU 與 R9700 的 45 項 launch 測試通過。八世界的 16 步軌跡通過 `atol=rtol=5e-5`。在 8,192 世界的重複軌跡中，原版與最佳化版都出現少數同量級的速度超差，原 benchmark 的 1,000 步最終位置檢查則全部通過。 [稀疏力運算與數值紀錄](../../.rocm-validation/nightly/stage-third/sparse-force-load4/production/README.md)
- 強化防護的 `passive` 候選把該階段從 **84.615 降到 75.989 µs**，距預算仍差 **3.314 µs**。完整場景的兩組配對變化方向不同，平均吞吐量 **489,550 → 489,382**。候選保留在獨立工作樹。 [四輪量測與數值檢查](../../.rocm-validation/nightly/stage-third/passive/guarded-wave/reviewed/README.md)
- Cholesky 的共享記憶體縮減、更多暫存器保留，以及非暫存式讀取都未加快生產場景中主要的重新分解路徑。共享輸入地址的隔離重播約省 **0.217 ms**，真實 worlds 的 Hessian 會獨立演變。另一次 rocprofv3 重播確認每輪 8,192 個 wavefronts，其餘所收集的 VALU、等待與 L2 計數均為零，現有計數不足以做硬體瓶頸歸因。 [Cholesky 隔離實驗](../../.rocm-validation/nightly/stage-third/lds-lifetimes/README.md)
- 最新 `make_constraint` 相關單 kernel 在真實布局重播從 **467.86 降到 422.57 µs**，三個輸出緩衝區的取樣逐位元相同。編譯器候選產出的機器碼與該重播一致，完整場景四輪的約束組裝卻為 0.800599 → 0.800936 ms，兩組配對方向不同，因此未合入。速度傳播的 `com_vel` 單 kernel 實驗約省 **4–5 µs**，同法套用至 RNE 的加速度 kernel 反而變慢，兩項皆保留為獨立診斷。 [約束組裝完整配對](../../.rocm-validation/nightly/stage-third/sparse-contact-same-address/full-scene/README.md) · [速度傳播重播](../../.rocm-validation/nightly/velocity-physical-15hOFS/root-owner/)
- 獨立實驗把 Hessian 未變動面板的重用和 row-major broadphase 讀取排程合併，平均 **504,467 world-steps/s**、**22／33 個階段達標**。Broadphase 兩輪都低於 0.256471 ms，`solve` 平均 **12.756356 ms**。正式整合仍需在圖中驗證因子與 Hessian 的記憶體生命週期和寫入依賴，並建立可重現的整場數值對照。 [合併實驗與限制](../../.rocm-validation/nightly/stage-third/panel-prefix/README.md)
- 後續以 HIP graph 層直接辨識同一場景的三個 kernel 並替換獨立版本，搭配 broadphase 達到 **505,277 world-steps/s**。`solve` 為 **12.718739 ms**，broadphase 為 **0.252703 ms**，共 **22／33 個階段**達標。另一次完整重播在提交前釋放了 Python 持有的暫存與模組，原生圖保留資源，全部 8,192 個 worlds 通過最終位置檢查。實驗依賴這個場景的圖形與編譯產物驗證，通用後端整合仍在進行。 [原生圖層量測與驗證](../../.rocm-validation/nightly/stage-third/panel-prefix/native-prefix.md)
- 迭代 Cholesky 記錄已寫出面板的零值與有限性，讓後續運算能省略部分面板讀取、乘法與三角求解。獨立四輪對照從 **496,041 提高到 502,487 world-steps/s**，`solve` 省 **0.212 ms**。加到既有前綴重用及 broadphase 後，整場從 **504,205 到 504,528 world-steps/s**，兩組 `solve` 量測的範圍重疊。這項仍限於經驗證的場景與配置。 [零面板量測與驗證](../../.rocm-validation/nightly/stage-third/panel-finite-certs/README.md)
- 初始稀疏 Hessian 組裝對相鄰且欄索引相同的約束群組重用輸入讀取，保留每個輸出元素原本的原子加法順序。R9700 核心重播由 **1.664363 降到 1.395842 ms**，約 7,550 萬個矩陣值逐位元相同。整場四輪從 **497,265 提高到 504,614 world-steps/s**，`solve` 省 **0.239 ms**。 [Hessian 組裝配對](../../.rocm-validation/nightly/stage-third/jtdacj-adjacent-pairs/README.md)
- 初始 Hessian 組裝、GPU 前綴重用和 broadphase 合併後，另一組四輪由 **504,409 提高到 512,581 world-steps/s**。整步 **15.981913 ms**，`solve` **12.479241 ms**，離預算分別差 **4.849475 ms** 與 **4.731408 ms**。兩輪 broadphase 達標，`kinematics2` 平均超出 **0.468 µs**，因此兩輪一致達標的區間有 **21／33**。目前仍為場景相依的實驗，距整體吞吐量目標需再提升 **43.6%**。 [合併量測與限制](../../.rocm-validation/nightly/stage-third/panel-finite-certs/hessian-prefix.md) · [逐階段數據](../../.rocm-validation/nightly/stage-third/panel-finite-certs/score-J.csv)
- 另一組 Hessian 候選保留每條 lane 的完整原子寫入順序。搭配前綴和 broadphase 的四輪配對中，平均 **513,646 world-steps/s**，`solve` 為 **12.446227 ms**。極端 NaN 資料出現 payload 差異。後續加入運算元範圍檢查，固定編譯產物的 14 組邊界重播通過，R9700 組裝核心由 **1.667948 降到 1.462707 ms**。一般 Warp launch 的後續驗證列於下方。 [完整與邊界紀錄](../../.rocm-validation/nightly/stage-third/jtdacj-adjacent-pairs/README.md)
- 依連通分量保留額外的 Cholesky 面板，使用離線面板遮罩時，R9700 首輪固定輸入重播由 **1.181304 降到 1.109203 ms**。分量暫存器分解與多 wave 版本也通過逐位元比對，但前段較慢。即時遮罩推導的成本、完整場景的效益仍待驗證。 [因子重播](../../.rocm-validation/nightly/stage-third/component-factor/README.md)
- RNE 讓工作群組先將 DOF 導數向量讀入共享記憶體。`rne` 兩次分別省 **53.175 µs** 與 **50.994 µs**，距階段預算仍約 **0.079 ms**。整場吞吐量的變化方向不同。重播的加速度與下游力輸出逐位元一致，但獨立審查發現預取未使用欄位會擴大記憶體讀取範圍。正式整合須先保留原有讀取範圍或證明整列皆由該操作獨占。 [RNE 紀錄](../../.rocm-validation/nightly/stage-third/rne-dof-rows)
- RNE 改為逐次確認原版確實會讀取整列後，四輪原始碼配對從 **496,018 提高到 497,691 world-steps/s**，`rne` 由 **0.288330 降至 0.244604 ms**。64 個 worlds 的 16 步軌跡通過既定容差，1,024 個迭代計數一致。此版連同 release／debug 編譯交錯測試已合入。主線的 Launch 測試在 CPU 為 23 通過、6 個硬體測試跳過，在 R9700 為 47 通過。合入後的完整場景重跑為 **498,324 world-steps/s**、`rne` **0.244539 ms**。 [RNE 量測與生命週期測試](../../.rocm-validation/nightly/stage-third/rne-dof-rows) · [合入後整場紀錄](../../.rocm-validation/nightly/stage-third/rne-dof-rows/integrated-r9700-full.log)
- `com_vel` 只暫存原本會讀取的 `cdof` 座標，加入前綴、稀疏 Hessian 及 broadphase 組合後，四輪對照由 **511,938 提高到 516,559 world-steps/s**。`com_vel` 從 **0.221078 降到 0.132117 ms**，兩輪都低於 **0.163272 ms**。整步 **15.858804 ms**、22／33 階段達標。另一項獨立的鏡頭排程實驗使 `camlight` 從 **0.050748 降至 0.042283 ms**，低於 **0.047422 ms**。這兩項的通用編譯器整合仍在驗證。 [合併逐階段數據](../../.rocm-validation/nightly/stage-third/comvel-prefetch/score-combined-v.csv) · [Camlight 逐階段數據](../../.rocm-validation/nightly/stage-third/camlight-traversal/score-B1.csv)
- 已合入具數值與記憶體防護的稀疏 Hessian 組裝。正常 Warp launch 的 R9700 核心重播從 **1.666166 降到 1.334824 ms**，真實輸入的 75,497,472 個輸出與 14 組邊界案例的 16,515,072 個輸出均逐位元相同。完整場景四輪平均從 **498,080 提高到 507,309 world-steps/s**（**+1.85%**），`solve` 從 **12.983728 降到 12.685851 ms**。主分支重跑為 **508,343 world-steps/s**，R9700 的 codegen 與 launch 264 項測試全部通過。 [配對與邊界案例](../../.rocm-validation/nightly/stage-third/jtdacj-adjacent-pairs/README.md) · [主分支重跑](../../.rocm-validation/nightly/stage-third/jtdacj-adjacent-pairs/integrated-r9700-full.log)
- 把 `camlight` 與已調校的 `com_vel` 放進同一張完整圖，兩輪平均從 **515,988 提高到 516,676 world-steps/s**（**+0.13%**）。兩個階段都達標。33 個事件中有 22 個在兩輪都達標，`fwd_actuation` 有一輪超出 **42 ns**。四輪均通過原 benchmark 的 8,192-world 最終位置檢查。這組使用固定編譯產物及專用圖層驗證。 [合併實驗紀錄](../../.rocm-validation/nightly/stage-third/panel-finite-certs/velocity-camera.md)
- 融合慣性座標與幾何物件座標轉換後，`kinematics2` 從 **51.293 降到 38.536 µs**，兩輪皆低於 **50.675 µs** 的門檻。逐位元重播涵蓋 R9700 的 6,135,808 個完整批次輸出及 3,745 個混合邊界輸出。整體平均 **516,656 → 516,688 world-steps/s**，兩組配對方向相反，吞吐量持平。24 個事件一致達標，`camlight` 雖仍達標，平均耗時從 **42.536 升到 46.737 µs**。 [四輪完整場景](../../.rocm-validation/nightly/stage-third/panel-finite-certs/velocity-camera.md) · [融合與圖節點驗證](../../.rocm-validation/nightly/stage-third/kin2-fused/README.md)
- 將主分支的 Hessian 與 RNE 接上相同圖層實驗。四輪從 **516,437 提高到 519,093 world-steps/s**（**+0.51%**），`solve` 省 **53.381 µs**，`rne` 省 **25.828 µs**。主分支的兩個私有入口都在實際 HIP 圖內。四輪均通過 8,192-world 最終位置檢查，候選的兩輪皆有 24／33 個事件達標。 [四輪完整場景與驗證](../../.rocm-validation/nightly/stage-third/panel-finite-certs/velocity-camera.md)
- 通用編譯器版 `com_vel` 搭配主分支的 RNE 和稀疏 Hessian，四輪平均從 **505,983 提高到 510,009 world-steps/s**（**+0.80%**），`com_vel` 從 **0.221331 降到 0.123329 ms**，兩輪皆達標。獨立審查後，編譯器會拒絕會漏掉迭代器推進的投影，修正前後此場景的 GPU 編譯產物逐位元一致。修正版的 64 個 worlds、16 步位置與速度通過 `atol=rtol=5e-5`，1,024 個 solver 迭代計數相同。主分支的 R9700 codegen 和 launch 265 項測試全數通過。這條路徑在 gfx1201 上以 `WARP_EXPERIMENTAL_HIP_STAGE_EXACT_GATHERS=1` 啟用。 [完整場景、軌跡與機器碼紀錄](../../.rocm-validation/nightly/stage-third/comvel-prefetch/)
- 將求解步驟中的力歸零與稀疏累加融合，並保留原有累加順序。五組固定輸入皆有 663,552 個輸出與原版逐位元一致。整場四輪平均從 **518,687 提高到 521,658 world-steps/s**（**+0.57%**），`solve` 從 **12.441551 降到 12.356020 ms**。目前使用圖層對實際依賴、資料配置及固定編譯產物的驗證。 [固定輸入和整場測試](../../.rocm-validation/nightly/stage-third/solver-tail-force/README.md)
- 已合入相機核心的工作群組排程。原版下游透過正常 Warp launch 選到新入口，四輪配對的 `camlight` 從 **50.598 降到 42.087 µs**，兩輪都低於 **47.422 µs**。R9700 的相機位置及矩陣在正常值、NaN、無限值和次正規數輸入下逐位元一致。合入後主分支同時確認相機、RNE、`com_vel` 及 Hessian 四個入口都在實際擷取中啟用，單次整場測得 **512,608 world-steps/s**。最新版 codegen 與 launch 在 gfx1201 有 **267 通過**，在 gfx1036 有 **265 通過、2 跳過**。 [相機四輪及邊界測試](../../.rocm-validation/nightly/stage-third/camlight-traversal/natural/) · [主分支重跑](../../.rocm-validation/nightly/stage-third/comvel-prefetch/integrated-camera-gather-full.log)
- 融合初始 Hessian 的寫入與稀疏組裝。固定輸入的 75,497,472 個 FP32 輸出逐位元一致，兩個運算合計從 **1.867792 降到 1.646710 ms**。保留相同其餘最佳化的四輪完整場景，平均從 **521,695 提高到 528,833 world-steps/s**（**+1.37%**），`solve` 省 **0.210 ms**。四輪均通過原版最終位置檢查。這項融合仍由圖層實驗驗證實際節點與資料配置。 [整場配對及數值證據](../../.rocm-validation/nightly/stage-third/panel-finite-certs/seed.md)
- 線搜尋的 `qacc`、`Ma` 和 `Jaref` 三個逐 lane 更新改用帶檢查的整數 CAS。特殊浮點值或 CAS 失敗時仍走原本的 FP32 原子加法。8,192-world 全活躍固定輸入重播從 **318.94 降到 110.68 µs**，另對低活躍度、NaN、無限值、帶符號零及次正規數逐位元比對。四輪整場從 **528,752 提高到 550,023 world-steps/s**（**+4.02%**），`solve` 省 **0.598 ms**。候選使用已驗證的 HIP 圖節點與配置。 [完整配對、原子和數值測試](../../.rocm-validation/nightly/stage-third/linesearch-shared-rows/README.md)

[移植檢查清單](rocm_migration.md) · [兩套 HIP 的配對紀錄與命令](../../.rocm-validation/nightly/stage-third/sparse-force-load4/production/)
