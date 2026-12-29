# 安全策略 (Security Policy)

本项目涉及第三方云服务凭据、用户账号与预测数据，请遵守以下安全要求。

## 支持的版本

| 版本 | 是否接收安全更新 |
|------|------------------|
| main（最新版） | ✅ |
| 历史版本 / 分支 | ❌ |

## 报告安全漏洞

如果发现安全漏洞，**请不要公开提交 Issue 或 PR**，请通过以下方式私下联系维护者：

- 仓库维护者邮箱：`<请填写团队安全联系人邮箱>`
- 或通过 GitHub Security Advisory 私密报告

报告内容请尽量包含：问题描述、影响范围、复现步骤、可能的修复建议。

## 敏感信息管理规范

以下内容**严禁提交到版本库**（已在 `.gitignore` 中排除）：

| 内容 | 位置 | 说明 |
|------|------|------|
| 环境变量配置 | `backend/.env` | 含账号密码、会话密钥、密钥路径 |
| GEE 服务账户密钥 | `SERVICE_ACCOUNT_KEY/*.json` | Google Cloud 服务账户私钥 |
| 模型权重 | `backend/weights/**/*.pth` | 大文件，单独分发或 Git LFS 管理 |
| 缓存与预测结果 | `backend/cache/`、`backend/storage/` | 用户数据 |
| 运行产物 | `server.pid`、`*.log` | 本地运行状态 |

如不慎将敏感文件提交入库：

1. 立即在对应云平台**吊销/轮换**泄露的密钥与密码
2. 使用 `git filter-repo` 清除历史记录并强制推送
3. 评估是否需要对相关服务进行审计

## 生产环境上线检查清单

- [ ] 修改 `APP_USERS` 中所有默认账号密码，删除演示账号
- [ ] 配置固定且足够随机的 `SESSION_SECRET`（≥ 32 字符）
- [ ] 配置 `CORS_ORIGINS` 为实际前端域名，不要保留 `*`
- [ ] 通过 HTTPS 反向代理对外提供服务，并启用 `Secure` Cookie
- [ ] 在反向代理层对 `/api/docs`、`/api/openapi.json` 访问加以限制或关闭
- [ ] GEE 服务账户仅授予最小权限（`roles/earthengine.writer` + `roles/serviceusage.serviceUsageConsumer`）
- [ ] 限制单用户并发任务数量与请求频率，避免 CPU 资源耗尽
- [ ] 定期备份 `backend/storage/` 并设置合理的磁盘配额
- [ ] 服务器与依赖保持安全更新

## 当前安全机制说明

- 会话令牌使用 HMAC-SHA256 签名，存于 `HttpOnly` + `SameSite=Lax` Cookie
- 支持会话过期（默认会话级，勾选“记住登录状态”为 7 天）
- 除 `/api/health`、`/api/auth/*`、接口文档外，所有 API 均要求登录
- 任务与历史预测记录按登录用户隔离，跨用户访问返回 404/403
- 密码以配置形式保存在 `.env`（未使用数据库哈希存储，适用于小规模内部部署）
