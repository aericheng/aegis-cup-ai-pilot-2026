import numpy as np
from arena.geometry import latlon_alt_to_ned_m

class Predictor:
    def reset(self) -> None:
        # 嚴格遵守 State Rule：所有內部狀態僅在此建立與清空
        self.last_t = None
        self.last_vel_ned = None
        self.accel_ned = np.zeros(3)
        self.current_pos_ned = np.zeros(3)
        self.current_vel_ned = np.zeros(3)

        # EMA (Exponential Moving Average) 參數，用於平滑 60Hz 帶來的微分雜訊
        self.alpha = 0.2

    def update(self, obs: np.ndarray, t_s: float) -> None:
        # 1. 取得本機當下位置作為 NED 座標系原點
        origin_lat = obs[0]
        origin_lon = obs[1]

        # 2. 讀取敵機狀態並轉換單位 (ft -> m, fps -> mps)
        enemy_lat = obs[20]
        enemy_lon = obs[21]
        enemy_alt_m = obs[22] * 0.3048  # 絕對高度轉公尺

        # 計算敵機在「當前本機 NED 座標系」下的精確 3D 位置
        # latlon_alt_to_ned_m 處理了地球曲率，輸出 (N, E, D)
        pos_tuple = latlon_alt_to_ned_m(
            enemy_lat, enemy_lon, enemy_alt_m, origin_lat, origin_lon
        )
        self.current_pos_ned = np.array(pos_tuple)

        # 取得敵機速度並轉為 m/s
        self.current_vel_ned = np.array([obs[23], obs[24], obs[25]]) * 0.3048

        # 3. 計算並平滑加速度
        if self.last_t is not None and self.last_vel_ned is not None:
            dt = t_s - self.last_t
            if dt > 0:
                instant_accel = (self.current_vel_ned - self.last_vel_ned) / dt
                self.accel_ned = self.alpha * instant_accel + (1.0 - self.alpha) * self.accel_ned

        # 4. 更新歷史狀態供下一幀差分使用
        self.last_t = t_s
        self.last_vel_ned = self.current_vel_ned.copy()

    def predict(self, horizon_s: float) -> dict:
        if self.last_t is None:
            # 尚未收斂或開局，防呆回傳原點狀態
            return {
                "enemy_pos_ned_m": np.zeros(3),
                "enemy_vel_ned_mps": np.zeros(3)
            }

        # 使用等加速度運動公式進行外推
        predicted_pos = (self.current_pos_ned +
                         self.current_vel_ned * horizon_s +
                         0.5 * self.accel_ned * (horizon_s ** 2))

        predicted_vel = self.current_vel_ned + self.accel_ned * horizon_s

        return {
            "enemy_pos_ned_m": predicted_pos,
            "enemy_vel_ned_mps": predicted_vel
        }
