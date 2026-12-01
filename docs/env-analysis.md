# AI飛行員擂台賽 官方環境與比賽介面解析

本文目的：搞清楚官方 SAC 預訓練權重（`jsbsim_sac_314400000_steps.zip`）在訓練時到底在優化什麼、
訓練環境跟比賽介面差在哪，作為選「純 RL self-play／規則式／混合」路線的依據。

所有引用格式為 `檔案:行號`，檔案路徑相對於
`<repo>/`。ICD 基本摘要已有
`docs/research-2026-09-18.md` 第 C 節，本文不重抄，只在需要對照時引用。

## 0. 一句話結論（給決策用）

- **reward 在優化什麼**：主要是「盡快縮短與敵機距離」＋「別飛太低」＋「機頭對準敵機正負 1
  度以內」三項的加權和，跟官方真正的勝負判定（2 度鼻軸線＋500–3000 呎距離＋累積 3
  秒擊殺、G 值懲罰、AA 尾後優勢）幾乎是兩套邏輯。
- **訓練環境有沒有敵機**：有第二架飛機（FDM2），但 `auto_run()`
  的機動清單只剩 `"Straight"` 一個選項，永遠直線平飛＋定高修正，從不轉彎迴避
  （`AirCombat_Train_Test/envs/jsbsimEnv/jsbsimFdm.py:360`；官方文件也明講「敵機行為：目前敵機
  （FDM2）預設為簡單的平飛模式」`official/pdftxt_pypdf/4-train.txt:33`）。這顆權重完全沒看過
  會反擊或閃避的對手。
- **obs 與比賽 ICD 是否對齊**：結構對得上——比賽送 26 個 double（OWN20+ENEMY6），
  `player1_Loadmodel.py` 有一份把 26 維轉成訓練用 20 維 state 的程式，索引對應與訓練端
  `_get_state()` 一致。但比賽有給、訓練完全沒用的欄位是 **own G 值**（obs[14]）；
  另外訓練時 rudder 這個操縱面在 action space 被鎖死在 ~0，比賽 ICD 卻允許 -1~+1，等於
  一個操縱自由度被浪費掉。

## 1. Observation

### 1.1 訓練環境送進策略網路的 20 維 state

state 是由兩機原始狀態現算出來的**衍生特徵**，不是原始量的直通。組裝於
`AirCombat_Train_Test/envs/jsbsimEnv/jsbsimEnv.py:330-351`（`_get_state()`），全部經過正規化。

| idx | 欄位 | 公式／單位 | 來源行號 |
|---|---|---|---|
| 0 | 相對距離 | `distance / 5000.0`（distance 為公尺） | jsbsimEnv.py:332 |
| 1 | 高度差 | `(alt2 - alt1) / 5000.0`（公尺） | jsbsimEnv.py:333 |
| 2 | 我方看敵機仰角 | `own_elevation_deg / 90.0` | jsbsimEnv.py:334 |
| 3 | 我方看敵機方位角 | `own_azimuth_deg / 180.0` | jsbsimEnv.py:335 |
| 4 | 敵機看我方 3D 夾角 | `enemy_3d_angle_deg / 180.0` | jsbsimEnv.py:336 |
| 5 | sin(roll) | `sin(phi)` | jsbsimEnv.py:337 |
| 6 | cos(roll) | `cos(phi)` | jsbsimEnv.py:338 |
| 7 | sin(pitch) | `sin(theta)` | jsbsimEnv.py:339 |
| 8 | cos(pitch) | `cos(theta)` | jsbsimEnv.py:340 |
| 9 | 攻角 alpha | `pose[8] / 30.0`（度） | jsbsimEnv.py:341 |
| 10 | 側滑角 beta | `pose[9] / 30.0`（度） | jsbsimEnv.py:342 |
| 11 | 我機高度 | `alt1 / 5000.0`（公尺） | jsbsimEnv.py:343 |
| 12 | 真實空速 Vt | `velocity[4] * 0.3048 / 340.0` | jsbsimEnv.py:344 |
| 13 | 接近率 Vc | `Vc / 340.0`（m/s） | jsbsimEnv.py:345 |
| 14 | 機軸 u 速度 | `velocity[6] * 0.3048 / 340.0` | jsbsimEnv.py:346 |
| 15 | 機軸 v 速度 | `velocity[7] * 0.3048 / 340.0` | jsbsimEnv.py:347 |
| 16 | 機軸 w 速度 | `velocity[8] * 0.3048 / 340.0` | jsbsimEnv.py:348 |
| 17 | 滾轉角速度 p | `velocity[9]`（rad/s，未正規化） | jsbsimEnv.py:349 |
| 18 | 俯仰角速度 q | `velocity[10]`（rad/s，未正規化） | jsbsimEnv.py:350 |
| 19 | 偏航角速度 r | `velocity[11]`（rad/s，未正規化） | jsbsimEnv.py:351 |

`velocity[N]` 對應的 JSBSim property 定義在
`AirCombat_Train_Test/envs/jsbsimEnv/jsbsimFdm.py:184-200`；`pose[N]` 定義在
`jsbsimFdm.py:171-183`（`pose[8]`=`aero/alpha-deg`、`pose[9]`=`aero/beta-deg`）。

`observation_space` 宣告為 `Box(20)`，但 low/high 全部統一填 ±500
（jsbsimEnv.py:83-138），不是照每一維的實際物理範圍設的（例如 sin/cos 理論上該是
[-1,1]）。SAC/MlpPolicy 實務上只用這個 Box 的 shape/dtype，不強制檢查界限，所以不是
bug，但代表這個 Box 本身沒有資訊量，真正的正規化是靠 state 組裝時手動除以 5000/180/90/30/340
做的。另外 `__init__` 裡宣告過 `self.state = np.zeros(14)`（jsbsimEnv.py:62，註解「雙機狀態」），
這個屬性宣告後從未被讀寫，是死程式碼，跟實際回傳的 20 維 state 無關。

### 1.2 比賽 UDP 的 26 個 double（OWN20+ENEMY6）

ICD 定義在 `official/pdftxt_pypdf/announcement-0918.txt:101-136`（表1），對應到
`AirCombat_Train_Test/player1_Loadmodel.py:59-86` 的 `OBS_ICD_KEYS`。

| idx | 欄位 | 單位 | 來源 |
|---|---|---|---|
| 0–2 | own 緯度/經度/高度 | deg/deg/ft | announcement:102-104；player1_Loadmodel.py:60-62 |
| 3–5 | own roll/pitch/yaw | deg | announcement:105-107；player1_Loadmodel.py:63-65 |
| 6–8 | own v-north/east/down | ft/s | announcement:108-110；player1_Loadmodel.py:66-68 |
| 9–11 | own p/q/r 角速度 | rad/s | announcement:111-113；player1_Loadmodel.py:69-71 |
| 12–13 | own vc（校正空速）/vt（真實空速） | ft/s | announcement:114-115；player1_Loadmodel.py:72-73 |
| 14 | own G 值（`accelerations/n-pilot-z-norm`） | G | announcement:116-120；player1_Loadmodel.py:74 |
| 15–17 | own u/v/w 機軸速度 | ft/s | announcement:121-128；player1_Loadmodel.py:75-77 |
| 18–19 | own 攻角/側滑角 | deg | announcement:129-130；player1_Loadmodel.py:78-79 |
| 20–22 | enemy 緯度/經度/高度 | deg/deg/ft | announcement:131-133；player1_Loadmodel.py:80-82 |
| 23–25 | enemy v-north/east/down | ft/s | announcement:134-136；player1_Loadmodel.py:83-85 |

封包格式：little-endian、26 個 double、208 bytes（announcement:74-76；
`2-player-conn.txt:73-77`），程式端用 `struct.unpack("<26d", data_bytes)` 解（player1_Loadmodel.py:290）。

### 1.3 訓練 state 與比賽 obs 對得上嗎

`player1_Loadmodel.py:118-263` 的 `get_state()` 就是把 26 維 obs 轉成訓練用 20 維 state
的移植版本，索引對應與 `jsbsimEnv.py:_get_state()` 邏輯一致（含 NED 相對向量、body
frame 旋轉矩陣、Vc 接近率計算），逐項核對：

- 位置/姿態/角速度/空速的映射（obs[0-13,15-19] → state 各分量）完全對應，單位換算
  （ft→m 乘 0.3048、度→弧度）在 `get_state()` 內都有做（player1_Loadmodel.py:130,135,138-141）。
- **比賽有給、訓練/推論完全沒用**：obs[14] own G 值。`get_state()` 通篇沒有讀取 `obs[14]`
  （player1_Loadmodel.py:118-263 內找不到任何 `obs[14]` 的引用），比賽評分公式卻明確用 G
  值（見第 3、7 節）。
- 另有兩個算出來但主動丟棄的中間量：`own_vel_ned_mps`（player1_Loadmodel.py:161-170，賦值後
  `_ = own_vel_ned_mps`）對應訓練端的 `vel1`（`jsbsimEnv.py:296-298`）——這個變數在訓練端
  **同樣是死程式碼**，算出來後全檔案沒有任何地方再讀取它，不是「只用在 reward」，兩邊的丟棄
  互相對應，不是移植錯誤。`own_3d_angle_deg`（player1_Loadmodel.py:223-227，賦值後
  `_ = own_3d_angle_deg`）對應訓練端的 `own_3d_angle`，這個才是真的只用在 reward、不進 state
  （`jsbsimEnv.py:308,323,406-408`），比賽端推論時用不到 reward，所以跟訓練一致地丟棄，是正確
  的移植。另外 `_compute_reward_and_done`（`jsbsimEnv.py:367`）的函式簽章還收了
  `enemy_3d_angle, v_down_fps, true_airspeed_fps, pitch_rad` 四個參數，但函式體
  （`jsbsimEnv.py:368-425`）完全沒有用到這四個名字，也是死參數。
- **訓練用了、比賽沒直接給但可以自己算的**：無——20 維 state 用到的量全部可以從 26
  維 obs 現算出來，`get_state()` 已經證明這件事可行。

## 2. Action

4 維連續動作，`Box(4)`，訓練端範圍：`low=[-1,-1,0,0]`、`high=[1,1,1e-17,1]`
（`jsbsimEnv.py:68-81`）。第三維（rudder）被鎖死在幾乎等於 0 的區間，這是重要發現，
細節見第 7 節。

| idx | 名稱 | 訓練 action_space 範圍 | 映射的 JSBSim 屬性 |
|---|---|---|---|
| 0 | Aileron 副翼 | [-1, 1] | `fcs/aileron-cmd-norm` |
| 1 | Elevator 升降舵 | [-1, 1] | `fcs/elevator-cmd-norm` |
| 2 | Rudder 方向舵 | [0, ~0]（實質鎖死） | `fcs/rudder-cmd-norm` |
| 3 | Throttle 油門 | [0, 1] | `fcs/throttle-cmd-norm` |

映射程式在 `jsbsimFdm.py:sendAction()`：`action_space` 清單（`jsbsimFdm.py:232-237`）依序就是
`fcs/aileron-cmd-norm`、`fcs/elevator-cmd-norm`、`fcs/rudder-cmd-norm`、
`fcs/throttle-cmd-norm`，逐一寫回 `self.fdm[...]`（`jsbsimFdm.py:238-239`）。

原始 RL action 不是直接送進 JSBSim，中間還有一層 `process_joystick_action`
做搖桿模擬（死區→指數曲線→限幅→變化率限制），訓練端在 `jsbsimEnv.py:144-182`，
比賽端在 `player1_Loadmodel.py:331-374`。兩份幾乎一致，但有一個關鍵差異寫在第 7 節第 5 條。

比賽 CMD 封包（`official/pdftxt_pypdf/announcement-0918.txt:143-147` 表2）欄位名稱就是
`fcs/aileron-cmd-norm`、`fcs/elevator-cmd-norm`、`fcs/rudder-cmd-norm`、
`fcs/throttle-cmd-norm`，範圍 -1~+1（rudder 亦然）/0~+1（throttle）。`player1_Loadmodel.py`
裡的區域變數叫 `roll_cmd`/`pitch_cmd`/`yaw_cmd`/`throttle_cmd`（player1_Loadmodel.py:319-322），
只是命名習慣，實際上就是 aileron/elevator/rudder/throttle 的直通值，**不是**角速度或角度
指令，官方文件也明講不得替換成 PitchRate/RollRate 這類介面
（announcement-0918.txt:325-329）。

## 3. Reward

核心函式 `_compute_reward_and_done()`，`jsbsimEnv.py:367-425`。逐項列出：

**(1) 墜機／致命懲罰**（jsbsimEnv.py:376,379-382）
```python
if own_alt <= 50: return -10.0, True          # 我方墜機：終止，reward=-10
if enemy_alt <= 50: return 0.0, True          # 敵機自己墜機：終止，reward=0（避免學會等對方摔）
```
一句話：讓 AI 怕死，但不獎勵「靠等待對手自爆」。這裡的 50 是**公尺**（`own_alt`／`enemy_alt`
是從 state[11]/state[1] 換算回來的公尺值，jsbsimEnv.py:456-457），與官方「高度低於 50
公尺即判定墜毀」（announcement:183）一致。

**(2) 地形迴避懲罰**（jsbsimEnv.py:389-390）
```python
h = self.fdm1.getProperty('position_rad')[2]   # 這裡的 h 是英尺（position/h-sl-ft）
reward += -5 * (1 - self.Sigmoid(h, 1/20, 1300))
```
一句話：高度低於約 1300 英尺（約 396 公尺）就開始平滑扣分，越低扣越多。注意這裡的 `h`
單位是英尺，跟上一條墜機判定用的公尺是兩個不同單位、兩個不同的高度來源
（`position_rad[2]` 定義見 `jsbsimFdm.py:134`），不是同一個數字，容易被誤讀成同一個閾值。

**(3) 接近率獎勵**（jsbsimEnv.py:396-400）
```python
delta_dist = self.prev_distance - distance
w = self.Sigmoid((distance / 0.3048), 1/500, 2900)   # 距離轉英尺，權重隨距離增加而變大
reward += np.clip(delta_dist * 0.5, -2.0, 2.0) * w
```
一句話：縮短跟敵機的距離就加分（最多 +2/-2），但權重 `w` 是**距離越遠越大、越近越小**的
sigmoid（實算：200m→0.011、500m→0.075、884m→0.50、1500m→0.98、3000m→1.00），也就是這項獎勵
主要在遠距離接近時生效，進入約 900 公尺內幾乎關閉，跟官方訓練文件「距離越遠，接近的獎勵越
明顯」（`4-train.txt:87-88`）一致。

**(4) 攻擊區間判定**（jsbsimEnv.py:406-408）
```python
on_target = own_3d_angle <= 1.0
if on_target: reward += (2 - own_3d_angle)
```
一句話：機頭對準敵機正負 1 度以內才加分，且**不限距離**——跟比賽真正的「2 度鼻軸線＋
500–3000 呎距離」判定不是同一件事（見第 7 節）。

**(5) 視線追蹤塑形獎勵**（jsbsimEnv.py:414-423）
```python
az_error = max(0.0, abs(own_azimuth) - 1.0)
el_error = max(0.0, abs(own_elevation) - 1.0)
reward -= az_error * 0.01
reward -= el_error * 0.01
```
一句話：機頭偏離敵機超過 1 度的死區就開始扣一點點分，引導機頭持續對準敵機。

**整體結論**：這顆權重被訓練成「盡量逼近敵機＋別飛太低＋機頭盡量指向敵機」的追逐型策略，
沒有距離窗、沒有 G 值懲罰、沒有尾後優勢（AA）概念、也沒有真正的「擊殺」終止獎勵——這解釋了
第 0 節提到的「跟官方勝負判定是兩套邏輯」。另外 `accumulated_attack_frames`／
`target_attack_frames`（jsbsimEnv.py:44-45,191）宣告了「累積射擊 300 次（5 秒）」的意圖，
但**全檔案搜尋只有宣告和歸零，從未被遞增或用進 reward**——這段「擊殺累積」邏輯是死程式碼，
即使官方訓練文件寫著「5. 攻擊判定 (shooting)」（4-train.txt page5-6），實際程式碼並沒有真的做
擊殺判定。

## 4. 終止／截斷、初始狀態、模擬頻率

- **終止（terminated）**：我方高度 ≤50 公尺（reward -10）或敵機高度 ≤50 公尺（reward 0），
  `jsbsimEnv.py:376,379-382`。**沒有**空中相撞（<15m）判定，沒有官方定義的「累積 3 秒擊殺」
  終止判定。
- **官方文件本身的單位矛盾**：`4-train.txt:73` 文字寫「我方高度低於 50 **英尺**，判定墜機」，
  但程式碼實際比較的 `own_alt` 是換算成**公尺**後的值（`jsbsimEnv.py:278` 的 `*0.3048`、
  `:456`、`:376` 的 `<=50`），數字剛好對上比賽規則的「50 公尺」（`announcement-0918.txt:183`），
  卻對不上自己訓練文件寫的「50 英尺」——這是官方文件自相矛盾，不是我們解讀錯。
- **截斷（truncated）**：`current_step >= max_steps`（18000 步），`jsbsimEnv.py:466-467`。
- **模擬頻率**：JSBSim 內部 60Hz（`jsbsimFdm.py:20` 預設 `fdm_freq=60`，`dt=1/60`
  `jsbsimFdm.py:63-64`）；env 每個 `step()` 呼叫對應 `interact_step=1` 個物理 tick
  （`jsbsimEnv.py:64-65,447-449`），所以 1 個 RL step = 1/60 秒。
- **一個 episode 多長**：18000 步 × 1/60 秒 = 300 秒 = 5 分鐘（`jsbsimEnv.py:43`），
  跟官方「每回合競賽時間為 5 分鐘」（announcement:159）完全對齊。
- **初始狀態是固定還是隨機**：兩機**位置、高度、速度、航向全部隨機**，`reset()`
  （`jsbsimEnv.py:184-270`）：
  - 敵機（FDM2）永遠生成在固定經緯度基準點 `(121.948555, 23.060552)`
    （`jsbsimEnv.py:230-231`），只有高度/速度/航向隨機。
  - 我機（FDM1）以隨機方位角（`brg3`）＋隨機距離（`r = randint(0,12000)*0.3048`，
    即 0~約3658 公尺）繞著這個基準點生成（`jsbsimEnv.py:205-210`）。
  - 高度：兩機皆 1000~22000 英尺隨機（`jsbsimEnv.py:213,217`）。
  - 速度：兩機皆 340~400 節隨機（`jsbsimEnv.py:214,218`）。
  - 航向：兩機皆 0~359 度隨機（`jsbsimEnv.py:207,216`，其中 `brg`=`jsbsimEnv.py:212`
    算出來從未被使用，是死變數）。
- 官方訓練文件對這段的描述（「敵方會在我方周圍半徑約 3600 公尺內的隨機位置生成」
  4-train.txt:107-110）其實方向反了——程式碼是我方繞著敵方生成，但數值（半徑約 3600m、
  高度 1000-22000ft、速度 340-400 節）與程式碼一致。

## 5. 訓練設定

超參數與流程來自 `AirCombat_Train_Test/train.py`：

| 項目 | 值 | 來源 |
|---|---|---|
| 演算法 | SAC（stable-baselines3） | train.py:49 |
| 平行環境數 | 8（`SubprocVecEnv`） | train.py:33,35 |
| 網路架構 | `[256,256]`，Tanh 激活，`use_sde=True`，`log_std_init=-2` | train.py:40-41 |
| learning_rate | 0.0002 | train.py:52 |
| buffer_size | 5,000,000 | train.py:53 |
| batch_size | 256 | train.py:54 |
| tau / gamma | 0.005 / 0.99 | train.py:55-56 |
| learning_starts | 1,000,000 步（純隨機探索期） | train.py:57 |
| 目標總步數 | 500,000,000（程式註解「5億」） | train.py:64 |
| checkpoint 頻率 | 每 100,000 步存一次 | train.py:24-30 |

**官方提供的唯一權重是 `jsbsim_sac_314400000_steps.zip`**
（`AirCombat_Train_Test/model/jsbsim_sac_314400000_steps.zip`，`test.py:13`、
`player1_Loadmodel.py:51` 皆載入這個檔），也就是**只跑了目標 5 億步的 62.9%**，資料夾裡
沒有更晚的 checkpoint，無法判斷這是刻意的最佳點、硬體時間限制、還是還沒收斂就中止。

**這顆 checkpoint 實際的訓練設定跟 train.py 表格不完全一樣。** 直接解開
`jsbsim_sac_314400000_steps.zip` 內 SB3 存檔用的 `data`（JSON metadata）得到：
`n_envs=24`（train.py:33 寫的是 8）、`use_sde=False`（train.py:41 寫的是 `True`）；
action_space 的 `low=[-1,-1,0,0]`、`high=[1,1,1e-17,1]` 則與 `jsbsimEnv.py:68-81` 一致。
也就是說 **train.py 這份原始碼不能保證就是產出這顆權重的實際設定**，n_envs、use_sde
至少已知被改過，不排除還有其他沒留下紀錄的差異。

**訓練環境裡到底有沒有第二架飛機——有，但它不會打架。**
`JsbsimEnv.__init__` 建立了 `fdm1`（我方）與 `fdm2`（敵方）兩個獨立 `Fdm` 實例
（`jsbsimEnv.py:25-36,49-53`），`step()` 裡每一步都會呼叫 `self.fdm2.auto_run()`
（`jsbsimEnv.py:444`）驅動敵機。但 `auto_run()` 的機動選擇邏輯是：
```python
action = random.choice(["Straight"])   # jsbsimFdm.py:360，清單裡只有一個選項
```
"Turn Left"/"Turn Right" 兩個分支程式碼還在（`jsbsimFdm.py:363-368`），但因為
`random.choice` 的清單只剩 `"Straight"`，永遠不會被抽到，敵機只會用 PID
（`get_control_commands`/`get_throttle_command`，`jsbsimFdm.py:276-331`）維持設定高度、
不轉彎、不迴避、不反擊。這點官方訓練文件也承認：「敵機行為：目前敵機（FDM2）預設為簡單的
平飛模式」（`official/pdftxt_pypdf/4-train.txt:33`）。**結論：這顆權重從未在訓練中見過任何
會機動的對手，等於沒有真正打過 1v1 空戰。**

另外 `reset()` 裡的 `self.fdm2.reset()`（jsbsimEnv.py:202）是作用在**舊的** fdm2 實例上，
緊接著 jsbsimEnv.py:252 又用新的初始參數建立一個全新的 `Fdm` 物件覆蓋掉它，所以這行
`reset()` 呼叫是無效的（無害，新實例本來就會重新初始化）；敵機 `auto_run()`
實際維持的高度/速度目標，就是自己建構時傳入的隨機 `alt2`/`ic_v2`
（`jsbsimFdm.py:26-27` 的 `target_altitude_ft`/`target_speed_kts`）。

## 6. 比賽迴圈（player1_Loadmodel.py）

流程總覽（`main()`，`player1_Loadmodel.py:380-472`）：

1. 載入模型 `SAC.load(MODEL_PATH)`（player1_Loadmodel.py:387），建立收/發兩個 UDP socket
   （player1_Loadmodel.py:391-395，本機測試監聽 `127.0.0.1:8199`、送到 `127.0.0.1:8099`）。
2. 主迴圈（player1_Loadmodel.py:405-461）每收到一包就做一次完整推論：
   - `receive_observation()`：`sock.recvfrom()` 收 208 bytes，`struct.unpack("<26d",...)`
     拆成 26 維 obs，長度不符就整包丟棄並印警告（player1_Loadmodel.py:269-298）。
   - `get_state(obs)`：26→20 維轉換，邏輯與訓練 `_get_state()` 對齊（player1_Loadmodel.py:118-263，
     細節見第 1.3 節）。
   - `model.predict(state, deterministic=True)`：確定性推論拿 4 維原始 action
     （player1_Loadmodel.py:417）。
   - `process_joystick_action(action, obs)`：套用死區/指數曲線/限幅/變化率限制
     （player1_Loadmodel.py:331-374，與訓練版本的差異見第 7 節第 5 條）。
   - `send_control_command()`：包成 `struct.pack("<fffff10s", roll,pitch,yaw,throttle,
     player_state, b"PLAYER_CMD")`，30 bytes，送出（player1_Loadmodel.py:304-327）。
3. **player_state 握手**（player1_Loadmodel.py:436-452）：
   - 初始 `player_state = 0.0`（尚未收到有效初始化資料）。
   - 收到第一筆緯經度落在合法範圍（`-90~90`、`-180~180`）的 OBS，就設成 `1.0`
     （已完成初始化）。
   - 維持在 `1.0` 且累積收滿超過 60 筆封包後，切到 `2.0`（已進入持續連線模式）。
   - 這個邏輯跟官方 ICD 描述的 0/1/2 語意完全一致
     （`official/pdftxt_pypdf/2-player-conn.txt:52-54,92-95`；
     `announcement-0918.txt:148-150`）。
4. 對敵機資訊的處理：只在 `get_state()` 裡把 26 維 obs 的 enemy 6 個欄位（obs[20:26]）拿去
   算相對距離、方位角、仰角、敵機看我方 3D 夾角、接近率（player1_Loadmodel.py:133-186），
   **沒有**對敵機做任何濾波、預測（如卡爾曼濾波預估敵機下一步位置）或機動辨識，是最原始的
   幾何轉換，跟訓練端完全對稱。

## 7. 訓練 vs 比賽差異清單與待補項目（決策用，結論先講）

按影響程度排序：

**(A) 對手行為——最根本的差距。** 訓練對手永遠直線平飛（第 5 節），比賽對手是真人隊伍寫的
控制程式，一定會轉彎/規避/攻擊。**任何路線都必須先解決「這顆權重沒打過真正的狗鬥」這件事**：
純 RL 路線要重做一個會機動的 self-play 對手（可以先拿 `jsbsimFdm.py:auto_run()`
的 PID 架構改成會轉彎版本當作第一代對手，再逐步 curriculum）；規則式/混合路線則可以直接繞過
這顆權重，用官方給的分數公式手刻行為樹。

**(B) reward 與官方勝負/計分定義不是同一套。** 訓練 reward 用「3D 夾角 ≤1 度、不限距離」
判定攻擊（第 3 節第 4 項），官方是「鼻軸線 2 度＋距離 500-3000 呎，累積滿 3 秒才算擊殺」
（`announcement-0918.txt:165,179-180`），計分還另外看 G 值懲罰（超過 9G 的秒數）與
AA（尾後優勢角）（`announcement-0918.txt:212-243`，公式：
`S_advantage = W_time·T_att − W_G·T_G + W_pos·ΣP_t`）。**若走純 RL 路線，reward
必須整組重寫**才會對齊真正的勝負條件，否則練得越久跟比賽目標偏得越遠。

**(C) G 值完全沒進訓練迴路。** 比賽 obs[14] 直接給 own G 值，`get_state()`
從未讀取（第 1.3 節），訓練 reward 也沒有 G 力懲罰項；但比賽計分公式明確扣「超過 9G
秒數」的分（`announcement-0918.txt:217-218`）。**待補**：G 值要嘛塞進新的 state 給
RL 學會自我限制，要嘛在動作輸出後面加一層規則式 G-limiter（讀 obs[14] 直接限幅
elevator 指令）。

**(D) rudder 這個操縱面被訓練鎖死。** `jsbsimEnv.py:68-81` 的 action_space
把 rudder 範圍設成 `[0, 1e-17]`，等於整個訓練期間 SAC 的策略網路對這一維輸出永遠被
squash 到約 0，完全沒學過用方向舵；但比賽 ICD 允許 `-1~+1`
（`announcement-0918.txt:146`）。**待補**：若要用方向舵（例如協調轉彎、側滑機動），
必須重開 action_space 範圍重新訓練；若維持現狀，等於主動放棄一個操縱自由度。

**(E) 跨音速升降舵限幅：訓練端是一個沒生效的 bug，比賽端才是真的限制。**
```python
# 訓練 jsbsimEnv.py:154
elevator_limit = 1.0 if current_mach > 0.8 else 1.0   # 兩個分支都是 1.0，等於沒限制
# 比賽 player1_Loadmodel.py:342
elevator_limit = 0.4 if current_mach > 0.8 else 1.0   # 超音速時真的砍到 0.4
```
訓練時 SAC 學到的「高速時可以用全升降舵權限」在比賽時會被砍剩 0.4——如果權重在俯衝
拉起時速度衝過 Mach 0.8，比賽當下的實際操縱權限會比訓練時它以為擁有的小很多，
是造成「俯衝後拉起動作忽然變得不到位/擺盪」的可疑成因之一，**建議優先復現驗證**
（找一段 Tacview 記錄比對俯衝瞬間的 Mach 數與這個 clip 是否觸發）。另外兩邊算 Mach
的方式也不同：訓練用 JSBSim 內部 `velocities/mach`（考慮實際音速隨高度變化，
`jsbsimFdm.py:153`），比賽端用 `obs[13]*0.3048/340` 這種固定海平面音速的近似
（`player1_Loadmodel.py:341`），高空時會低估真實 Mach。

**(F) 空中相撞完全沒建模。** 官方毀機判定之一是「兩機距離小於 15 公尺即判定相撞」
（`announcement-0918.txt:184`），訓練環境沒有任何距離下限的終止/懲罰條件。接近率獎勵
（第 3 節第 3 項）在近距離時權重已經接近 0，不是主要驅動力；但「攻擊區間判定」
（第 3 節第 4 項）的 on_target 加分**不限距離**，機頭對準時無論多近都持續加分，等於仍然
沒有任何機制阻止衝到極近距離甚至對撞。**待補**：加一個 <15m 的終止判定與/或懲罰，否則權重
可能學到「衝過去對撞」也不虧的傾向。

**(G) 比賽腳本的全域變數沒有跨回合重置。**
`prev_distance_m`（player1_Loadmodel.py:53,91）與 `last_actual_action`
（player1_Loadmodel.py:52）是模組級全域變數，整支程式生命週期只在檔案載入時初始化一次；
訓練端等價變數在每次 `reset()`（也就是每個 episode）都會清空——`self.prev_distance = None`
（`jsbsimEnv.py:46,192`），`self.last_actual_action` 中間雖然先被設成 `np.zeros(4)`
（`jsbsimEnv.py:189`），但緊接著在同一個 `reset()` 裡被覆寫成
`np.array([0,0,0,0.8])`（`jsbsimEnv.py:200`），這才是每個 episode 開始時真正生效的值，
跟比賽端初始化用的 `np.array([0,0,0,0.8])`（`player1_Loadmodel.py:52`）數值一致。官方文件明確要求「參賽方如果內部計算有積分項、
累計等功能，必須…並且需自行處理初始化等功能」（`announcement-0918.txt:330-332`），
但目前的比賽腳本**沒有偵測新回合開始（例如 player_state 歸零重新 INIT）並清空這兩個變數**。
**待補**：新回合開始時要重置 `prev_distance_m` 與 `last_actual_action`，否則第二回合起第一次
Vc 計算與變化率限制會用到上一回合結束時的殘留值。

**(H) 初始狀態分布訓練比比賽寬很多。** 訓練：高度 1000-22000 呎隨機、速度 340-400
節隨機、距離 0~約3658 公尺連續隨機（第 4 節）。比賽：高度 10000-20000 呎、速度固定 340
節、距離只有 3000/6000/9000 呎三選一（`announcement-0918.txt:160-162`）。訓練分布涵蓋比賽
用不到的低空/低速/極近距情境，但比賽會用到的三個固定距離、固定速度反而只是訓練連續分布裡
的幾個點，**沒有特別加強採樣**。**待補**：如果要微調，可以考慮把 reset()
的隨機範圍往比賽的實際分布收斂，或至少確認這三個距離在訓練分布裡有被充分覆蓋。

**(I) 擊殺判定是死程式碼。** 第 3 節已提到 `accumulated_attack_frames`／
`target_attack_frames` 宣告了卻從未被使用（`jsbsimEnv.py:44-45,191,469`）。**待補**：
若要保留 SAC 路線，必須自己補上「進入官方 2 度／500-3000 呎範圍且累積滿 3 秒」的終止
判定與對應的終端獎勵，而不是現在這個 1 度、不限距離、瞬時判定的替代品。

**(J) 唯一提供的 checkpoint 只練到目標步數的 62.9%。** 第 5 節已述，`314,400,000 /
500,000,000` 步，資料夾內沒有更晚的 checkpoint。**待補**：若考慮沿用現有權重繼續練
（而非重新設計 reward），第一步應該先確認這是不是還在明顯改善中的半成品——如果是，
光是續練到目標步數，不需要動 reward，就可能大幅改善震盪問題；這是成本最低的第一個
實驗，建議排在任何架構改動之前先做。

**(K) 比賽端用 float32 拆包，算距離/接近率時會多一層量化雜訊。**
`player1_Loadmodel.py:291` 把收到的 26 個 double 直接轉成
`np.array(obs_tuple, dtype=np.float32)`，但緯度在 23 度、經度在 122 度附近時，
float32 的最小可表示間距（ulp）換算成地表距離分別約 0.21 公尺、0.78 公尺。
`get_state()` 用經緯度差乘地球半徑算距離（player1_Loadmodel.py:144-146），
再用 `Vc = Δdistance × 60` 算接近率（player1_Loadmodel.py:178），單步量化跳動最大可放大到
約 47 m/s（相當於 state[13] 抖動 ±0.14）。訓練端 `_get_state()`
（jsbsimEnv.py:276-282）全程用 JSBSim 原生 float64，沒有這個問題。**待補**：
比賽端至少距離/角度相關的計算應該保留 float64，只在最後餵進模型前才轉 float32。

## 8. 未知／官方未記載清單

- **推論延遲/逾時上限**：全文搜尋官方文件找不到具體毫秒/幀數上限，只說明「參賽者需要自行
  處理封包遺失、延遲、重複封包等異常情形，不得要求 HOST 暫停競賽」
  （`announcement-0918.txt:356-357`）。與 `docs/research-2026-09-18.md` 第 C 節結論一致。
- **Host 實際送包頻率**：文件只寫「模擬時脈：60Hz」指 6DOF 運算頻率
  （`announcement-0918.txt:69`），沒有明確保證這就是對外送 UDP OBS 封包的頻率，也沒提是否有
  漏包重傳或心跳機制。
- **表4「距離因子」數值未被抽出**：`announcement-0918.txt:243` 提到「表 4.
  距離因子」，但緊接著的文字內容是下一節標題，數值本身很可能是 PDF 內的圖片/表格，
  文字抽取版沒有拿到，需要人工開原始 PDF 核對這張表的實際數值再去對位置優勢分公式。
- **AA（Aspect Angle）與 TA（Track Angle）在官方端如何精確計算**：文件只給了定義
  文字與正規化公式（`announcement-0918.txt:227-240`），沒有給出主辦方即時運算時用的
  座標系/精度細節，無法單靠文件重現到小數點層級一致。
- **同時擊殺、完全平手等極端狀況的實際觸發機率與判定流程細節**：規則文字有寫
  （`announcement-0918.txt:181,187`），但沒有更技術性的判定時序說明。
