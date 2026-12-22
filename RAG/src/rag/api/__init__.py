"""HTTP 接口层：应用装配、路由表、请求模型、会话与共享依赖。

`main.py`       `create_app()` 与启动入口
`routes/`       一个端点一个文件（chat / retrieve / health / pages）
`schemas/`      请求与响应模型，按端点分组
`session.py`    多轮会话表（内存）
`deps.py`       会话表单例与图执行锁
"""
