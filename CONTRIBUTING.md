# 贡献指南 (Contributing Guide)

感谢参与 GeoAI Rice Mapping 项目。提交代码前请阅读以下约定。

## 分支模型

- `main`：稳定主分支，随时可演示/部署
- `feature/<简短描述>`：新功能开发分支，如 `feature/ui-wizard`
- `fix/<简短描述>`：问题修复分支
- 禁止直接向 `main` 强制推送；统一通过 Pull Request 合并

## 开发环境

1. 按 [README.md](README.md) 完成本地环境搭建
2. 复制 `backend/.env.example` 为 `backend/.env` 并填入个人配置
3. 本地调试严禁提交 `.env`、密钥、权重、缓存及个人脚本

## 提交规范 (Commit Convention)

采用「版本号/类型 + 简述」格式（与历史提交保持一致）：

```
<type>: <做了什么>
```

常用 `type`：

| type | 含义 |
|------|------|
| `feat` | 新功能 |
| `fix` | 缺陷修复 |
| `perf` | 性能优化 |
| `refactor` | 重构（不改变行为） |
| `docs` | 文档 |
| `chore` | 工程配置 / 依赖 / 脚本 |

发布版本时可使用版本标签格式，例如：

```
V2.6 - 深空科技UI重构 + 4步引导式制图向导 + 示例区域改为加州Richvale
```

要求：一条提交只做一件事；描述写清「改了什么、为什么」。

## 代码风格

- Python：4 空格缩进、UTF-8；函数职责单一，避免在 `main.py` 中堆叠业务逻辑（新服务放 `backend/services/`）
- 前端：原生 JS/CSS，保持现有命名与模块边界；新增界面交互优先复用已有 ID / class 约定
- 中文注释与提示文案为首选（与现有代码保持一致）
- 格式化参考 `.editorconfig`，换行策略由 `.gitattributes` 统一

## 提交前检查清单

- [ ] 本地启动正常，`/api/health` 返回 200
- [ ] 登录、预测主流程（含阈值调整与保存）无回归
- [ ] 后端语法检查通过：`python -m compileall -q backend`
- [ ] 前端 JS 语法检查通过：`node --check frontend/js/app.js`
- [ ] `git status` 中无 `.env`、密钥、权重、缓存、临时脚本
- [ ] 如新增环境变量，已同步更新 `backend/.env.example`、`README.md`、`deployment/DEPLOYMENT.md`

## Pull Request 流程

1. 从最新 `main` 切出分支开发
2. 完成自测并填写 PR 模板
3. 至少一位维护者 Review 后合并
4. UI 变更请附前后截图

## Issue 提交

- 缺陷使用「Bug 报告」模板，写明复现步骤、环境与报错
- 功能建议使用「功能建议」模板，说明使用场景与预期效果
- 安全漏洞请勿公开提交 Issue，按 [SECURITY.md](SECURITY.md) 私下联系
