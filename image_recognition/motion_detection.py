import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from datetime import datetime

class CameraViewer(Node):
    def __init__(self):
        super().__init__('camera_viewer_node')
        
        self.bridge = CvBridge()
        # 動体検知用の変数初期化
        self.prev_gray = None  # 1つ前のフレーム（グレースケール）を保存する変数
        
        # QoSプロファイル設定
        qos_profile = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.QoSReliabilityPolicy.BEST_EFFORT
        )
        
        self.subscription = self.create_subscription(
            Image,
            '/er_kachaka/front_camera/image_raw',
            self.image_callback,
            qos_profile
        )
        self.get_logger().info("動体検知・タイムスタンプ付きビューアーが起動しました。")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

            sec = msg.header.stamp.sec
            nanosec = msg.header.stamp.nanosec
            dt = datetime.fromtimestamp(sec)
            milliseconds = int(nanosec / 1000000)
            timestamp_str = f"{dt.strftime('%Y-%m-%d %H:%M:%S')}.{milliseconds:03d}"
            cv2.putText(cv_image, timestamp_str, (15, 35),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            
            # --- ここから動体検知処理の追加 ---
            # 2. 前処理：現在のフレームをグレースケール化し、ノイズ除去（ぼかし）を行う
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)
            
            # 最初のフレームの場合は、比較対象がないため保存して終了
            if self.prev_gray is None:
                self.prev_gray = gray
                return

            # 3. 差分計算：1つ前のフレームと現在のフレームの絶対差分を計算
            frame_delta = cv2.absdiff(self.prev_gray, gray)
            
            # 4. 二値化：差分が一定値（ここでは25）以上の場所を白（255）、それ以外を黒（0）にする
            thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
            
            # 白い部分（変化があった部分）の隙間を埋める（膨張処理）
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            # 5. 輪郭の抽出：白くなった部分の「塊」を見つける
            contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            motion_detected = False
            for contour in contours:
                # 小さなノイズ（細かな明るさの変化など）を無視するため、面積が小さいものはスキップ
                if cv2.contourArea(contour) < 500:  # 500ピクセル未満は無視
                    continue
                
                # 動きがあった部分に緑色の枠（長方形）を計算して描画
                (x, y, w, h) = cv2.boundingRect(contour)
                cv2.rectangle(cv_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                motion_detected = True
            
            # 6. 動体検知アラートを画面に表示
            if motion_detected:
                cv2.putText(cv_image, "MOTION DETECTED", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

            # 次のフレームのために、現在のフレームを「1つ前のフレーム」として保存
            self.prev_gray = gray

            cv2.imshow('Front Camera', cv_image)
            cv2.waitKey(1)
            
        except Exception as e:
            self.get_logger().error(f'Error: {e}')


if __name__ == '__main__':
    rclpy.init()
    node = CameraViewer()
    rclpy.spin(node)
