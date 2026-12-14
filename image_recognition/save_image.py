import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from datetime import datetime
import os

class CameraViewer(Node):
    def __init__(self):
        super().__init__('camera_viewer_node')
        
        self.bridge = CvBridge()
        self.prev_gray = None

        # 画像の保存先フォルダ名（ノードを実行した場所に作成されます）
        self.save_dir = "captured_images"
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            self.get_logger().info(f"保存用フォルダ '{self.save_dir}' を作成しました。")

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

            sec = msg.header.stamp.sec
            nanosec = msg.header.stamp.nanosec
            dt = datetime.fromtimestamp(sec)
            milliseconds = int(nanosec / 1000000)
            timestamp_str = f"{dt.strftime('%Y-%m-%d %H:%M:%S')}.{milliseconds:03d}"

            raw_image = cv_image.copy()

            cv2.putText(cv_image, timestamp_str, (15, 35),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
         
            cv2.imshow('Front Camera', cv_image)
            # cv2.waitKey(1) の戻り値から、押されたキーの情報を取得
            key = cv2.waitKey(1) & 0xFF


            # 's' キーが押されたら画像を保存
            if key == ord('s'):
                # ファイル名が重複しないよう、ROSのタイムスタンプ（秒_ナノ秒）をファイル名にする
                filename = f"kachaka_{sec}_{nanosec}.png"
                filepath = os.path.join(self.save_dir, filename)
                
                # 画像ファイルを保存 (ここでは生の画像を保存。cv_image にすれば文字入りになります)
                cv2.imwrite(filepath, raw_image)
                self.get_logger().info(f"画像を保存しました: {filepath}")
            
        except Exception as e:
            self.get_logger().error(f'Error: {e}')


if __name__ == '__main__':
    rclpy.init()
    node = CameraViewer()
    rclpy.spin(node)
