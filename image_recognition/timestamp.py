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

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

            # 1. 画像が撮影された時刻（ROS2タイムスタンプ）を秒とナノ秒で取得
            sec = msg.header.stamp.sec
            nanosec = msg.header.stamp.nanosec
            
            # 2. Pythonのdatetimeオブジェクトに変換し、ミリ秒を計算
            dt = datetime.fromtimestamp(sec)
            milliseconds = int(nanosec / 1000000)
            
            # 3. 読みやすい文字列にフォーマット (例: 2026-06-01 12:00:00.123)
            timestamp_str = f"{dt.strftime('%Y-%m-%d %H:%M:%S')}.{milliseconds:03d}"
            
            # 4. OpenCVを使って画像にテキストを描画
            # 引数: (画像, テキスト, 位置(x,y), フォント, スケール, 色(B,G,R), 太さ, 線の種類)
            cv2.putText(
                cv_image, 
                timestamp_str, 
                (15, 35),                   # 左上の描画開始位置 (X, Y)
                cv2.FONT_HERSHEY_SIMPLEX,   # フォントの種類
                0.7,                        # 文字の大きさ（スケール）
                (0, 255, 0),                # 文字の色（BGR形式：ここでは緑）
                2,                          # 文字の太さ
                cv2.LINE_AA                 # アンチエイリアス（文字を滑らかにする）
            )

            cv2.imshow('Front Camera', cv_image)
            cv2.waitKey(1)
            
        except Exception as e:
            self.get_logger().error(f'Error: {e}')


if __name__ == '__main__':
    rclpy.init()
    node = CameraViewer()
    rclpy.spin(node)
