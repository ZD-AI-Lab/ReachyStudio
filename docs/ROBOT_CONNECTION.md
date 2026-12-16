# Reachy Mini Wireless 的连接与配置

本项目推荐有线用于正式演示、连续语音与性能测量。无线可用于初次配网或临时体验，但场地拥塞、客户端隔离、代理或 VPN 可能造成延迟、抖动、丢包和发现失败。不要把某个场地的 Wi-Fi 延迟作为所有无线环境的指标。

需要：机器人正常供电、兼容的 USB-C 转以太网适配器、网线，以及主机的以太网口（或另一块网卡）。普通 USB-C 数据线不是 Wireless 版的网络控制连接。首次开机与无线配置按[官方指南](https://huggingface.co/docs/reachy_mini)完成；[官方故障排查](https://huggingface.co/docs/reachy_mini/troubleshooting)也推荐 USB-C 转以太网方案。

以下仅是安装说明，整理文档和截图时没有执行任何网络更改。

## 方案 A：同一路由器，优先考虑

1. 机器人接 USB-C 网卡，网线接到路由器或接入同一局域网的交换机；主机也接有线。
2. 保持 DHCP 自动获取地址。仅有交换机、没有 DHCP 服务时，不会自动得到可用地址，应使用下面的静态直连方案。
3. 在路由器 DHCP 列表找到机器人网卡的有线地址，或使用官方控制工具发现设备。`reachy-mini.local` 能否解析取决于 mDNS 环境；失败时使用 IP。
4. 在 ReachyStudio 控制台填写该 IP 和 daemon 端口 8000。若路由器支持，可按机器人有线网卡的 MAC 地址做 DHCP 地址保留。
5. 确认有线管理可达后，再按下文验证媒体实际路由。

## 方案 B：主机与机器人直连

### 地址规划

选一个当前主机所有网卡及 VPN 均未使用的网段。下文仅示范 `192.168.50.0/24`：主机 `.10`、机器人 `.20`，两端网关和 DNS 均留空。有线连接用于主机与机器人互通，不自动给机器人提供互联网。

### Linux 主机

Ubuntu 图形界面：设置 → 网络 → 专用于机器人的有线网卡 → IPv4 → 手动，填 `192.168.50.10`、掩码 `255.255.255.0`，不填写网关与 DNS。保留原来的主机上网连接。

使用 NetworkManager 时也可在终端配置。先识别接口，**不要照抄接口名或选中主机的上网口**：

```bash
nmcli device status
ip -br address
# 替换为专用于机器人的网卡名，再执行下面两条。
ROBOT_LINK_IF='替换为你的专用有线网卡名'
sudo nmcli connection add type ethernet ifname "$ROBOT_LINK_IF" \
  con-name reachy-wired-host ipv4.method manual ipv4.addresses 192.168.50.10/24 \
  ipv4.never-default yes ipv4.ignore-auto-dns yes ipv6.method disabled
sudo nmcli connection up reachy-wired-host
```

示例新建连接名，若已有该连接，应检查/修改现有配置而非重复创建。没有 NetworkManager 的系统请使用其原生网络管理方式，不要同时让多个管理器接管同一网卡。

### macOS 主机

系统设置 → 网络 → 对应的以太网网卡 → 详细信息 → TCP/IP，配置 IPv4 为手动：地址 `192.168.50.10`、子网掩码 `255.255.255.0`，路由器和 DNS 留空。这仅说明网络设置，不代表 Mac 全本地模型链路已经验收。

### 机器人侧

先通过当前可用的无线网络或其他已确认的管理方式访问机器人。使用机器人自己的登录账户；下文 `pollen` 是常见示例，实际凭据由设备所有者保管。

```bash
ssh pollen@机器人当前可达的地址
nmcli device status
ip -br address
```

接上 USB-C 网卡和网线，辨认新增的以太网接口；接口名不保证是 `eth1`。如果设备使用 NetworkManager，在机器人终端执行：

```bash
ROBOT_ETH_IF='替换为机器人的有线网卡名'
sudo nmcli connection add type ethernet ifname "$ROBOT_ETH_IF" \
  con-name reachy-wired-robot ipv4.method manual ipv4.addresses 192.168.50.20/24 \
  ipv4.never-default yes ipv4.ignore-auto-dns yes ipv6.method disabled \
  connection.autoconnect yes
sudo nmcli connection up reachy-wired-robot
```

这些地址和接口仅为自己的部署配置，不沿用开发者机器的设置。若操作后失联，先用原管理方式检查接口、线缆与地址；不要反复重启或重置 Wi-Fi 配置。

## 确认连接与路由

在主机执行：

```bash
ip route get 192.168.50.20   # Linux：应指向专用有线网卡，src 为 .10
curl --noproxy '*' --connect-timeout 3 \
  http://192.168.50.20:8000/api/daemon/status
```

macOS 可用 `route -n get 192.168.50.20` 检查接口。还可在浏览器访问 `http://192.168.50.20:8000/docs` 检查 daemon API。部分环境不响应 ping，因此 ping 失败本身不能证明 daemon 离线。

随后在 ReachyStudio 基础设置中填入机器人有线 IP。填的是机器人地址，不是主机 `.10`。保存后重启 ReachyStudio；同一机器人不要同时运行多个 ReachyStudio 或其他争用媒体的应用。先在配置模式填写服务，确认没有其他任务后再启动真实连接。

若主机使用代理或 VPN，确保本地网段不被错误代理；ReachyStudio 会为配置的机器人地址处理进程内代理豁免，其他工具仍应单独确认路由与 NO_PROXY。云端服务是否使用代理在各服务配置中设置。

## 避免音视频绕回无线

控制 REST 走有线，不代表 WebRTC 的摄像头、麦克风和喇叭也走有线。双方存在可达的无线接口时，ICE 可能选择无线候选地址。本项目已经处理部分信令地址问题，仍建议在确定有线可管理后排除无线媒体路径。

1. 在主机先确认 `ssh pollen@192.168.50.20` 和有线 daemon 均可访问。
2. 确认没有其他任务依赖机器人的无线网络。在机器人终端按需执行 `sudo nmcli radio wifi off`；**只关闭机器人的 Wi-Fi，不关闭主机正在上网的 Wi-Fi，也不对其他设备执行该命令**。
3. 关闭机器人 Wi-Fi 后，它可能无法上网下载或更新；模型和组件应提前准备好。有线直连本身不提供互联网共享。
4. 在空闲验收时连接 ReachyStudio，查看摄像头与音频是否正常，并对比主机有线/无线网卡的字节增量。Linux：`ip -s link show dev 你的有线网卡名`；macOS：`netstat -ib`。流量主要应增长在专用有线接口上。
5. 恢复机器人无线时，通过仍可用的有线 SSH 执行 `sudo nmcli radio wifi on`。无线配置与密码通常仍保留；具体持久行为以设备网络管理配置为准。

若还存在路由问题，先检查双方是否同网段、地址冲突、VPN、网线 carrier、daemon 端口和媒体插件，不要仅靠状态页“已连接”或某个小延迟数字判断链路完整。
