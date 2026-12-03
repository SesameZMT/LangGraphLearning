# 验证记录

核对日期：2026 年 12 月 3 日。

环境：Python 3.12.16、LangGraph 1.2.25、langchain-core 1.8.5、langchain-openai 1.8.5、langgraph-checkpoint-sqlite 3.1.3。完整版本见 requirements-lock.txt。

执行 `python offline_smoke.py`，共 14 项 unittest，全部通过。

验证内容：19 个编号示例的语法和导入；基础图与顺序图；两条条件分支；ToolNode 的乘法与加法及调用 ID 配对；同线程累计和不同线程隔离；SQLite 关闭连接并重建图后恢复；v2 流式消息和 updates；异步图；并行汇合只执行一次回答；多轮检索字段刷新与无命中；人工中断的通过、修改、拒绝及草稿不重生成；Store 跨线程偏好与用户 namespace 隔离；Send 汇总排序和空批次；重试上限；子图状态边界；SDK 替身与图片消息编码。

模型全部使用替身，未调用真实 OpenAI，未产生模型调用费用。01_api.py 只做语法和导入检查。SQLite 测试覆盖关闭连接并重新创建对象，不是另启操作系统进程的集成测试。图片测试验证编码和消息结构，不代表已经测试真实视觉理解效果。

这份验证记录不证明模型权限、API 额度、网络、真实工具选择、结构化输出成功率、回答质量或外部数据库性能。在线测试由使用者配置自己的 API Key 后，从 01_api.py 开始执行。
