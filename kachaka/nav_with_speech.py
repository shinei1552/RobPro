import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


class KachakaAdvancedNavNode(Node):

    def __init__(self):
        super().__init__("kachaka_advanced_nav_node")

        self._action_client = ActionClient(
            self, NavigateToPose, "/navigate_to_pose"
        )
        
        self.speak_publisher = self.create_publisher(
				    String,"/speak",
					  10
				)

        self.cmd_vel_pub = self.create_publisher(
            Twist, "/kachaka/manual_control/cmd_vel", 10
        )

        self.create_subscription(
            LaserScan,
            "/er_kachaka/lidar/scan",
            self.scan_callback,
            rclpy.qos.qos_profile_sensor_data,
        )

        self.goal_handle = None
        self.is_stopping = False  # 終了処理中の重複実行を防止するフラグ

        self.get_logger().info(
            "The navigation node of erasers_kachaka has started."
        )

        # 5秒後に一度だけ移動を開始するタイマー
        self.start_timer = self.create_timer(
            5.0, self.start_navigation_to_goal
        )

    def start_navigation_to_goal(self):
        # タイマーの繰り返し実行を防止
        self.start_timer.cancel()

        # 例として (x=1.0, y=0.5) を目的地に指定
        self.get_logger().info("Starting navigation...")
        self.navigate_to(1.0, 0.5)

    def navigate_to(self, x, y):
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = "map"
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(x)
        goal_msg.pose.pose.position.y = float(y)
        goal_msg.pose.pose.orientation.w = 1.0

        self._action_client.wait_for_server()
        self._send_goal_future = self._action_client.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        self.goal_handle = future.result()
        if not self.goal_handle.accepted:
            self.get_logger().error("The goal was disallowed.")
            return

        self.get_logger().info("On the move")
        self._get_result_future = self.goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Arrived")
        else:
            self.get_logger().warn(
                f"Navigation was interrupted or failed. Status code: {status}"
            )

    def scan_callback(self, msg: LaserScan):
        if self.is_stopping:
            return

        if msg.angle_increment == 0.0 or len(msg.ranges) == 0:
            return

        # 前方 (0.0 rad) のインデックスを計算
        forward_index = int(
            round((-1.57 - msg.angle_min) / msg.angle_increment)
        )

        if forward_index < 0 or forward_index >= len(msg.ranges):
            return

        distance_forward = msg.ranges[forward_index]

        # --- 修正箇所：range_min 以上の有効な数値のみを判定対象にする ---
        if (
            not np.isinf(distance_forward)
            and not np.isnan(distance_forward)
            and distance_forward >= msg.range_min  # 0.00m などの無効値を弾く
            and distance_forward <= msg.range_max
        ):

            if distance_forward <= 0.5:
                self.get_logger().error(
                    f"Obstacle detected. Distance: {distance_forward:.2f}m"
                )

                self.is_stopping = True
                self.stop_robot()

                if self.goal_handle is not None:
                    self.goal_handle.cancel_goal_async()

                self.create_timer(1.0, self.shutdown_node)

    def stop_robot(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.cmd_vel_pub.publish(twist)

    def shutdown_node(self):
        self.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = KachakaAdvancedNavNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.stop_robot()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
