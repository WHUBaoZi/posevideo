# zhjserver 反向代理隧道使用指南

## 目标

`zhjserver` 使用 SSH 反向隧道，让服务器通过本机代理访问外网。

本机代理监听：

```bash
127.0.0.1:7890
```

服务器代理入口：

```bash
127.0.0.1:9999
```

核心思路是：本机 SSH 连接服务器时，同时建立一条反向端口转发，把服务器的 `127.0.0.1:9999` 接到本机的代理端口 `127.0.0.1:7890`。之后服务器上的 `curl`、`git`、`pip`、`pixi`、VS Code Remote 插件等，都可以把 HTTP/HTTPS 代理设置成 `http://127.0.0.1:9999`。

注意这和 `ProxyCommand` 不是一回事：

- `ProxyCommand` 是让本机 SSH 连接服务器时走代理。
- `RemoteForward` 是让服务器反过来借用本机代理访问外网。

这次需要的是 `RemoteForward`。

## 迁移到新服务器的配置流程

下面把 `zhjserver` 换成你的新 host 名，把 `服务器IP`、`用户名`、`IdentityFile` 换成对应值即可。

### 1. 确认本机代理端口

先确认本机代理是否监听在 `127.0.0.1:7890`：

```bash
ss -ltnp | grep 7890
```

如果你的代理端口不是 `7890`，后面所有 `127.0.0.1:7890` 都要换成真实端口。

### 2. 配置本机 SSH Host

编辑本机 `~/.ssh/config`：

```sshconfig
Host 新host名
  HostName 服务器IP
  User 用户名
  IdentityFile ~/.ssh/你的私钥
  IdentitiesOnly yes
  RemoteForward 9999 127.0.0.1:7890
  ServerAliveInterval 60
  ServerAliveCountMax 3
  ExitOnForwardFailure yes
  ControlMaster auto
  ControlPath ~/.ssh/cm-%r@%h:%p
  ControlPersist 10m
```

含义：

- `RemoteForward 9999 127.0.0.1:7890`：在服务器开 `127.0.0.1:9999`，转发到本机 `127.0.0.1:7890`。
- `ExitOnForwardFailure yes`：如果服务器端 `9999` 没开成功，SSH 直接失败，避免你误以为代理可用。
- `ControlMaster/ControlPath/ControlPersist`：复用 SSH 连接，减少多个终端同时抢 `9999` 端口的问题。

连接：

```bash
ssh 新host名
```

在服务器上检查隧道端口：

```bash
ss -ltn | grep 9999
```

应看到 `127.0.0.1:9999`。

### 3. 在服务器添加 vpn/unvpn

登录服务器后，把下面内容追加到 `~/.bashrc`：

```bash
# >>> reverse proxy helpers >>>
vpn() {
  export http_proxy=http://127.0.0.1:9999
  export https_proxy=http://127.0.0.1:9999
  export HTTP_PROXY=http://127.0.0.1:9999
  export HTTPS_PROXY=http://127.0.0.1:9999
  echo "Proxy has been set to 127.0.0.1:9999"
}

unvpn() {
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
  echo "Proxy has been disabled"
}
# <<< reverse proxy helpers <<<
```

让当前 shell 立即加载：

```bash
source ~/.bashrc
```

使用：

```bash
vpn
curl -I https://github.com
curl -I https://huggingface.co
```

关闭当前终端代理：

```bash
unvpn
```

### 4. 配置服务器 Git

```bash
git config --global http.proxy http://127.0.0.1:9999
git config --global https.proxy http://127.0.0.1:9999
```

验证：

```bash
git ls-remote https://github.com/nerfstudio-project/nerfstudio.git HEAD
```

取消 Git 代理时用：

```bash
git config --global --unset http.proxy
git config --global --unset https.proxy
```

### 5. 配置 VS Code Remote

VS Code Remote 的扩展进程不一定继承你终端里 `vpn` 导出的环境变量，所以需要单独配置远端 VS Code 设置。

服务器上编辑：

```bash
~/.vscode-server/data/Machine/settings.json
```

写入或合并：

```json
{
  "http.proxy": "http://127.0.0.1:9999",
  "http.proxySupport": "override"
}
```

然后在本机 VS Code 执行：

1. `Remote-SSH: Kill VS Code Server on Host...`
2. 选择对应 host
3. 重新连接

### 6. Clash/mihomo TUN 直连规则

如果本机开启 TUN 后，SSH 反向隧道导致本机网络卡住或断网，需要让代理软件把服务器 IP 直连，避免 SSH 流量被代理后形成循环。

示例：

```yaml
mixin:
  prepend-rules:
    - IP-CIDR,服务器IP/32,DIRECT
```

## 本机 SSH 配置

本机 `~/.ssh/config` 中的 `zhjserver` 已配置为：

```sshconfig
Host zhjserver
  HostName 172.16.121.224
  User baobaozi
  IdentityFile ~/.ssh/metacam_172_16_121_224
  IdentitiesOnly yes
  RemoteForward 9999 127.0.0.1:7890
  ServerAliveInterval 60
  ServerAliveCountMax 3
  ExitOnForwardFailure yes
  ControlMaster auto
  ControlPath ~/.ssh/cm-%r@%h:%p
  ControlPersist 10m
```

连接服务器：

```bash
ssh zhjserver
```

只要这条 SSH/VS Code Remote 连接还在，服务器上的 `127.0.0.1:9999` 就会转发到本机的 `127.0.0.1:7890`。

## 服务器终端使用

登录服务器后执行：

```bash
vpn
```

它会设置：

```bash
http_proxy=http://127.0.0.1:9999
https_proxy=http://127.0.0.1:9999
HTTP_PROXY=http://127.0.0.1:9999
HTTPS_PROXY=http://127.0.0.1:9999
```

测试：

```bash
curl -I https://github.com
curl -I https://huggingface.co
```

如果看到 `HTTP/1.1 200 Connection established` 或正常 HTTP header，说明代理隧道生效。

关闭当前终端代理：

```bash
unvpn
```

## Git 和 VS Code Remote

服务器 Git 已配置：

```bash
git config --global http.proxy http://127.0.0.1:9999
git config --global https.proxy http://127.0.0.1:9999
```

验证：

```bash
git ls-remote https://github.com/nerfstudio-project/nerfstudio.git HEAD
```

VS Code Remote 设置文件已配置：

```bash
~/.vscode-server/data/Machine/settings.json
```

内容包含：

```json
{
  "http.proxy": "http://127.0.0.1:9999",
  "http.proxySupport": "override"
}
```

如果 VS Code 插件仍然无法联网，执行：

1. 命令面板运行 `Remote-SSH: Kill VS Code Server on Host...`
2. 选择 `zhjserver`
3. 重新用 Remote-SSH 连接 `zhjserver`

## 注意事项

- 不要同时并发启动很多条全新的 `ssh zhjserver`，它们可能会同时抢服务器的 `9999` 端口。
- 已启用 SSH `ControlMaster` 复用，日常串行打开终端通常不会抢端口。
- 如果本机 Clash/mihomo 开了 TUN 后出现本机断网或 SSH 不稳定，在 Clash/mihomo 规则里把服务器 IP 直连：

```yaml
mixin:
  prepend-rules:
    - IP-CIDR,172.16.121.224/32,DIRECT
```

- 本机代理软件需要允许来自 SSH 进程访问 `127.0.0.1:7890`。如果你换了代理端口，需要同步修改 `~/.ssh/config` 里的 `RemoteForward`。
