# Sora & Veo for ComfyUI · NewAPI

用三个独立节点提交视频、查询进度、下载成片。示例从一段文字生成竖屏镜头，也可以切换到 Veo 的参考图模式。

Submit a video, check its status and retrieve the next completed file without resubmitting the prompt.

[打开示例工作流](examples/newapi-video.json) · [安装与导入](#安装与导入)

![Sora 2 竖屏纸船工作流，提交和查询节点均关闭自动重试](docs/images/newapi-video.png)

*ComfyUI 实机截图。示例只展示节点配置和连线，密钥留空，未请求云端生成。*

## 案例 · 纸船漂过小溪

> A white paper boat floats down a narrow stream. The camera follows it gently from above, soft morning light, no text.

1. 在 **Submit Video Task** 填入服务密钥。示例选用 `sora-2` 和 `9:16`，`seconds=auto` 会取 12 秒。运行一次，从 `report` 读取提交结果。
2. 在 **Query Video Tasks** 填入相同密钥。将它的 `report` 接到 **Preview Any**，替换提交节点的连线，再运行查看进度。上游接受请求后仍可能生成失败。
3. 成功后把 **Download Next Video** 的 `report` 接到同一个预览输入。运行后检查 ComfyUI 输出目录，也可把 `video` 接给下游视频节点。

## 安装与导入

在 `ComfyUI/custom_nodes` 目录执行下面的命令，然后完全退出并重启 ComfyUI。

```bash
git clone https://github.com/xiaohuangzhengbang/ComfyUI-Sora-Veo-Video.git
```

打开 [newapi-video.json](examples/newapi-video.json)，点击 GitHub 的 **Download raw file**，把下载的 JSON 拖到画布上。查看示例无需密钥。实际运行需要 对应 NewAPI 服务的 API Key，可能产生费用。分享工作流或输出文件前请清除密钥及相关元数据。

**确认服务地址后再填密钥。** [video_nodes.py](video_nodes.py) 的 `API_BASE` 指定了服务端点。这里使用该服务的凭据。任务历史在插件目录的 `newapi_video_tasks.json`。

## 换成图生视频

| 模型 | 输入 | 时长 |
| --- | --- | --- |
| `sora-2` | 示例只用文字 | 12、16 或 20 秒 |
| `veo-8s-image-to-video` | 至少连接 1 张图片 | 固定 8 秒 |

Veo 选项映射到 `gemini-veo-3.1-generate-preview-ref-8s`。**图片会先上传到 `tmpfiles.org` 生成公开 URL**，再交给视频服务。不要使用私密图片或未授权素材。

## 重试与费用

示例将 `retry_on_transient_failure` 和 `auto_retry_failed` 都设为 `false`。启用自动重试后，查询节点遇到 408、429、`server_error` 或 `system under load` 等错误时可能创建新任务并再次计费。同一重试链已有成功结果时会停止自动重试。
