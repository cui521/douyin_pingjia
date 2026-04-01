# douyin_pingjia

用于抖店评价页的评论抓取、表格整理、AI 回复生成与续跑处理。

## 项目用途

这个项目主要解决几件事：

- 连接已登录的本地 Chrome，进入抖店评价管理页抓取评论
- 按商品 ID、时间范围、评价等级筛选评论
- 将评论整理成独立列的表格
- 调用兼容 OpenAI 的接口，为每条评论生成公开回复建议
- 支持先抓取、后跑 AI，避免中途中断后重复抓网页
- 支持从本地待处理表继续生成回复

## 主要脚本

- `export_jinritemai_bad_reviews.py`
  用于通用的抖店评价抓取与 AI 分析导出。

- `export_product_review_ai_split.py`
  用于按单个商品 ID 抓取近一个月的中评、差评，并分别导出为 Excel。

- `resume_staged_review_ai.py`
  用于从本地 `*_待AI.xlsx` 文件继续生成 AI 回复，不再重新抓网页。

- `normalize_review_table.py`
  用于把已有导出表整理成更清晰的结构化列。

- `filter_structured_reviews.py`
  用于按商品 ID、日期区间、评价等级再过滤结构化表格。

## 推荐流程

### 1. 先抓取评论

推荐先使用：

```powershell
python export_product_review_ai_split.py `
  --product-id <YOUR_PRODUCT_ID> `
  --review-types 差评 `
  --llm-base-url https://example.com `
  --llm-api-key YOUR_API_KEY
```

脚本会先生成：

- `差评_待AI.xlsx`
- 或 `中评_待AI.xlsx`

这样即使 AI 接口临时不可用，评论数据也已经落地保存。

### 2. 再从本地待处理表继续跑 AI

推荐使用：

```powershell
python resume_staged_review_ai.py `
  --stage-file .\exports\差评_待AI.xlsx `
  --llm-base-url https://example.com `
  --llm-api-key YOUR_API_KEY `
  --llm-model gpt-5.4 `
  --llm-wire-api chat_completions `
  --llm-reasoning-effort xhigh `
  --llm-no-trust-env
```

这个脚本会：

- 读取本地待 AI 表
- 跳过已经生成过回复的行
- 按保存间隔持续写回最终 Excel
- 在接口拥堵时自动等待后重试

## 当前表格列

导出的主要列包括：

- `评价等级`
- `用户名`
- `评价时间`
- `评价内容`
- `商品ID`
- `商品名称`
- `规格`
- `订单ID`
- `评论ID`
- `商家回复`
- `AI问题归因`
- `AI建议回复`
- `AI是否需人工跟进`
- `AI回复语气提示`

## 项目特点

- 默认排除空评价内容
- 支持只跑中评或只跑差评
- 支持从已打开的 Chrome 页面接管
- 支持本地续跑，减少重复抓取
- 已针对接口编码问题做过 UTF-8 修正
- 已加入部分店铺固定口径约束，避免 AI 乱说口味和售后话术

## 隐私与仓库规则

仓库默认不会提交以下内容：

- 浏览器调试 profile
- 抓取快照和页面捕获
- 导出的 Excel/CSV
- 日志文件
- 本地临时文件

`.gitignore` 已排除：

- `.chrome-profile-jinritemai/`
- `captures/`
- `exports/`
- `__pycache__/`
- `_raw_lines.txt`
- `*.log`

另外，仓库中不应提交 API Key、Cookie、登录态等敏感信息。

## 远程仓库

当前 GitHub 仓库：

`https://github.com/cui521/douyin_pingjia`

## Local Product Guidance

- Put private product-specific guidance in `product_guidance.local.json`.
- Use `product_guidance.example.json` as the template.
- `product_guidance.local.json` is gitignored and should never be committed.
