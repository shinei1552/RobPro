# カチャカ接続方法

`erasers_kachaka_bringup` を使って、ROS 2 からカチャカに接続する手順です。

## 1. 設定ファイルを開く

`~/.bashrc` を開き、カチャカの IP アドレスを設定します。

```bash
gedit ~/.bashrc
```

ファイルの末尾に次の行を追加します（`〇` は使用するカチャカの番号に置き換えてください）。

```bash
export KACHAKA_IP=192.168.8.1〇
```

## 2. 設定を反映する

保存してエディタを閉じたあと、設定を反映します。

```bash
source ~/.bashrc
```

## 3. 接続確認

カチャカと通信できるか確認します。

```bash
ping $KACHAKA_IP
```

## 4. マップ起動（RViz あり）

RViz でマップを表示しながら起動します。

```bash
ros2 launch erasers_kachaka_bringup bringup.launch.py use_rviz:=True
```

## 5. 最終接続（RViz なし）

本番では RViz を使わずに起動します。

```bash
ros2 launch erasers_kachaka_bringup bringup.launch.py use_rviz:=False
```
