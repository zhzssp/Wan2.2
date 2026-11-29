# Wan2.2 与深超副本

改代码只在本仓库 `Wan2.2` 里进行。不要再改同级目录 `wan-src`，那是旧摘录。

深超副本是 `sibowen@lineshine:~/zhenghao/Wan2.2`。`lineshine` 在本机 SSH 配置里，主机是 `10.44.9.4`。连不上时先接通天融信 TopSAP（网卡 `SV-Connection`）。深超不能访问外网，不要在深超上 `git push` 或 `git pull`。

持久副本是 GitHub `git@github.com:zhzssp/Wan2.2.git` 的 `lineshine` 分支。推送只从这台能上网的电脑做。

## 改完一次代码

1. 在本地 `Wan2.2` 里修改并检查。
2. 用 `scp` 把改过的文件传到深超的同一相对路径，使两边文件一致。例如本地 `wan/modules/t5.py` 对应 `sibowen@lineshine:~/zhenghao/Wan2.2/wan/modules/t5.py`。
3. 不要同步 `outputs/`、模型权重、虚拟环境、`__pycache__` 和 `*.pyc`。
4. 在本地提交，并执行 `git push origin lineshine`。

深超上的 `git status` 会把只差 CRLF 的文件也显示成已修改。以本地 `git diff` 为准，不要把整库换行符差异提交上去。
