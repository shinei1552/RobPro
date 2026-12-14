# カチャカ接続方法

## 設定ファイル展開（export KACHAKA_IP=192.168.8.1〇）

```bash
gedit ~/.bashrc 
```

## 保存、エディタ終了後の設定反映

```bash
source ~/.bashrc 
```

## 接続確認

```bash
ping $KACHAKA_IP　
```

## マップ起動

```bash
ros2 launch erasers_kachaka_bringup bringup.launch.py use_rviz:=True
```

## カチャカ最終接続

```bash
ros2 launch erasers_kachaka_bringup bringup.launch.py use_rviz:=False
```
