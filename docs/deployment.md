# 部署与升级指南

本文介绍 ChatGPT2API 的常见部署方式，以及后续升级项目时需要保留的数据和执行步骤。

## 启动时的模型目录就绪状态

`/health` 通过只证明账号与存储的基础健康，不保证上游模型目录已探测完成。
`GET /v1/models` 的未知或部分目录沿用 `model_catalog: {"state":"partial"}`，与该次目录快照一起返回；已观测模型保持可见，图片别名存在不代表文字目录已经完整。若 partial 私有目录为空，或公开目录没有任何具有观测证据的模型，返回 `503`、`detail.code="MODEL_CATALOG_PENDING"` 和 `Retry-After: 1`。公开图片别名仍需既有 `image_gen` 观测证据；已知的空目录仍返回正常 `200`，不伪报临时等待。

启动客户端仅对上述明确临时状态，或“目标模型缺失且目录为 partial”，在自身期限内有限重读目录。partial 不能永久缓存；已知完整目录缺少配置模型仍应报告配置错误。该规则只适用于目录 GET，不允许重试模型生成 POST、替换模型、账号或原会话。

## 商品图片对话接续（image-thread-v1）

该合同是原持久图片任务的可选接续能力，不新增队列、账号池或数据库。控制文字会话与图片会话分层；同一商品的新图片请求通过同一 `image_thread_id` 串行承接原图片会话，同一身份下不同商品仍可独立调度。它不是把每张图的聊天在UI里隐藏，也不是所有文字与图片已经合成一条上游对话。

发布顺序：先发布支持本合同的Provider并核对实际版本，再安装匹配Happy连接器。原 `GET /v1/models` 在原调度器可用时返回 `service_capabilities.image_thread="image-thread-v1"`；客户端在接受新的线程任务前读取该能力，不支持时应停止，不能静默回退新聊天。新能力只用于原 `/api/image-tasks/generations` 与 `/api/image-tasks/edits`，同步兼容图片接口拒绝线程字段。

- `client_task_id`：每次生成或修改独立且不可变；断线后查询这个原编号，不能换编号重发。
- `image_thread_id`：调用者自己选择的稳定工作编号，1至200个安全字符，在已认证的原owner范围内隔离。不需要登记应用名单、分配预算或传上游账号/对话号。
- `edit_source_task_id`：修改时指定原成功图片任务；`edit_source_index`是本轮参考图中该原图的位置（从0起）。服务器必须核对同owner、同线程/明确旧根及真实图片字节。改主图时即使其后已有卖点图，仍以指定主图为底图，但从线程最新已完成位置接续，不从主图旧parent岔出另一分支。

每次受理在原SQLite事务中取得唯一前序。原回执公开 `image_thread`（protocol、id、previous_task_id、edit_source_task_id），不公开私有账号和上游游标。忙或前序未结束时保留原输入排队，不提前占执行位置。派发及发送前再次核对前序与修改源；上游读取还需证明原请求的唯一完成分支及最新parent。未知、停止、缺记录、源版本变化或外部新消息均不允许换号、新开聊天或猜最新回答。等待原因保存在原waiting投影中。

图片文件已经生成但最后一轮尚未证明结束时，保留原结果定位，只读恢复；完成结果与后继准入必须分别核对。新线程任务的恢复仍走原resume-poll/下载路径，成功后的原请求再次提交只读原结果。同一图源回执若后来改变，已排队的修改不能悄悄跟随新版本。

已有图片任务不迁移、不改hash、不重画。确有完整身份、原请求及已保存图片的旧成功任务，可以在新修改任务中作为明确旧根，实际续接它原来的上游会话；旧根本身保持原记录。多个历史散落图片会话不会被追溯合并。没有这些证据时明确拒绝接续，不退回另开聊天。

工程测试包括真实原SQLite、原准入/绑定生成代码及受控上游，不能冒充真实ChatGPT、Mac安装、图片质量或完整自动/手动生产验收。55条被明确停止的恢复记录保持停止。生产切换和业务调用仍按Workbench既有授权及精确发布runbook执行，本节不是生产操作授权。

## 可靠共用与动态容量候选（2026-09-20）

本节对应原 `AI-POOL-STAGED-20260917` 的可靠共用增量；需求检查日期为2026-09-20，采用 Connection 原长期页及当前接管卡当日“调度及设置方案”。代码基于 Provider `35a4def7d02dd760f412bc27aa0653e4403f3812`，附件仅提供纯准入选择器与日志分析参考。下述为待协调独审、集成与正式发布的工程行为，不能当作现役生产验收。

### 商品记录与账号执行容量（2026-10-16）

商品记录不再参与总量准入限制。超过 24 个商品等待保存、归档或人工处理时，
新的独立商品仍可使用空闲账号执行资源；账号并发、模型额度、节拍或冷却不足时，
原请求继续在现有队列等待。同商品步骤去重、同会话顺序、UNKNOWN 保护和本机执行器限制不变。

`product_work.slot_held` 保留为旧协议的商品归属状态，直到正常关闭及归档完成；
它不再占用一个生成名额。升级不清空旧商品、原请求或结果，也不自动归档、重发。
调用方仍须保存原结果后执行原关闭/归档流程。

已提交的普通 Chat 文字请求可在一次真实原会话 GET 失败后退出本地生成占位，前提是
原发送执行器已退出、没有活动生成领取，并满足既有真实进展的 60 秒保护。
等会话锁、凭据刷新或节拍而尚未发出 GET，以及候选会话列表扫描失败，都不构成该证明。
反复读取失败或未变化的 running 标签不会刷新真实进展时钟。
退出占位只允许其它独立会话使用容量；原请求仍为 UNKNOWN、保留同会话阻塞和原结果恢复，
不能据此重发。后来读到真实新进展会重新计入占位，迟到完整答案仍沿原 ID 保存。

`GET /api/product-works/capabilities` 保留 `capacity_source=eligible_chat_turn_total`
以兼容现有调用方的能力检查。`admission_scope=product` 表示按商品暂停和恢复。
数值型 `product_count_limit` 只提供可用账号的 Chat 并发参考值。
`retained_products_consume_capacity=false` 表示调度不按保留的商品数限流。
已就绪的同款接续保持原优先级，新请求可使用空闲 AI 资源。
资源快照的 `products.admission_limited=false`，`slots_total` 和 `slots_free`
均为 null。`slots_held` 统计原准入标记和仍有执行租约的旧版商品，
`lifecycle_slots_held` 单独统计保留归属的记录。实际余量请查看 Chat、生图和 Codex 资源。

排查该 GET 的间歇慢读时，调用方可发送 `x-workbench-capability-probe`（带连字符的 UUID）。
现有日志中的 `product_work_capability_probe` 按 `probe_id` 关联 `received` 和 `completed`，
记录 `threadpool_wait_ms`、`identity_ms`、`service_lookup_ms`、`settings_lock_wait_ms`、
`account_lock_wait_ms`、`capacity_read_ms` 和总 `duration_ms`。非法或缺失标记记录为 null，
不回显原值；不记录鉴权、账号、请求正文或异常正文。`completed.status` 是处理函数的结果状态，
不是客户端收到响应的证明；调用方超时后，已开始的线程仍会记录自己的完成情况。
尚未进入或未完成的阶段没有耗时字段。此日志不改变超时、重试、锁或生成规则。

`admission_control=true` 表示支持 `POST /api/product-works/admission-control`，
输入为原 `product_ref`、布尔值 `paused` 和独立控制版本 `expected_version`。
暂停时若原执行领取仍有效，控制状态为 `pausing` 并继续保留名额；领取结束后才为
`paused` 并释放。恢复须沿原身份及版本执行，不能用暂停清除在途请求或重发结果未知的步骤。
ProductWork 顶层旧 `slot_held` 仍表示归属；活动准入应读取独立的
`admission_control.slot_held`，不能混用二者。

部署接续方前先部署并读回 Provider 的上述能力；旧 Provider 未声明能力时，调用方不能
声称商品暂停和恢复已生效。文档和测试通过不代表部署或原批次已经恢复。

### 取消一条确定未发送的商品文字步骤

内部能力 `cancel_unsent_text_step=true` 表示支持 `POST /api/product-works/cancel-step`。
调用方先按原业务任务确认这一步确实不再需要，再读取当前商品版本，提交以下三个字段：

```json
{"product_ref":"org/batch/product/rev1","request_id":"original-queued-request-id","expected_version":1}
```

接口仅供原可信 Workbench 来源使用，不对普通 API Key 开放，不接受提示词、替代关系、
账号或会话字段。Provider 在同一数据库事务内核对商品版本、调用方与成员归属、保留输入及
原请求 hash，并确认它仍在本地排队且从未发送、无活动领取或恢复工作。已发送、结果未知、
被暂停或已进入其它恢复流程的请求不能借此取消。领取先完成则取消拒绝；取消先完成则不能再领取。

成功只把指定回执改为 `cancelled/not_sent`，保留原输入、成员、序号及商品父任务。
原 `UNKNOWN` 请求仍须沿其恢复合同处理，不能整商品取消，也不能把取消当成结果已保存。
同一版本的同一取消可重读，即使该周期后来已经关闭；商品接续进入新版本后，旧版本的取消提交仍拒绝。
重复提交原 ID、重启和接续不会把该 ID 重新排队。

成功响应及原文字回执提供经过重新核验的 `cancelled_unsent`：`request_id`、`product_ref`、
`parent_version`、`request_hash`、`cancelled_at`、`code=PRODUCT_WORK_STEP_CANCELLED`、
`upstream_outcome=not_sent`。调用方须核对该证明和原业务记录后，才可退役自己保存的对应排队尝试；
不能只凭 `status=cancelled` 忽略未完成任务。证明不返回提示词或私密输入路径。

后续正常关闭与归档会重新核对取消证明；通过核验的未发送成员不要求成功结果，也不作为归档游标。
实际成功结果仍须保存，归档仍使用真正执行过的原会话位置。其它排队、未知或证据变化的成员继续阻止关闭。
上线须与调用方的原尝试退役逻辑配对，单独部署接口不代表业务已经解堵。

### 已完成商品沿原会话接续

能力响应 `resume=true` 表示支持以下接续；沿用原可信 Workbench 来源和原 `product_ref`，
不是失败任务重跑接口，也不更改原请求。`GET /api/product-works?product_ref=...`
公开当前 `version`（旧记录为 1）。只有 `state=completed`、原结果已保存、归档全部确认且
没有未解决的执行或恢复工作时，才能提交：

```json
POST /api/product-works/resume
{"product_ref":"org/batch/product/rev1","expected_version":1}
```

成功返回同一商品 `state=active, version=2, results_saved=false`。接口只改原商品生命周期，
不调用上游、不解除归档、不预占账号执行位；旧结果、请求、会话绑定和关闭记录全部保留。
调用方保存返回版本，再以新的 `client_request_id`、新的 `step_ref` 和原会话的完整绑定/游标
提交正常后续步骤。原账号有资源时才派发；已有绑定的文字发送流程会先核实原游标并解除归档，
恢复未确认则不发送。原账号满额或冷却时等待原账号，不因别的账号空闲迁移会话。

同一个 `expected_version=1` 重试只返回它已创建的第 2 轮，即使第 2 轮也完成了，也不会
自动再开一轮。确需第 3 轮须先 GET 当前版本，再明确提交 `expected_version=2`。
未来版本或更早的过期版本返回 HTTP 409 `PRODUCT_WORK_VERSION_CONFLICT`。
未完成、正在关闭、失败、取消的商品返回 `PRODUCT_WORK_RESUME_NOT_COMPLETED`；
原归档证明不全返回 `PRODUCT_WORK_ARCHIVE_PENDING`；原结果或未解决回执的错误继续明确返回。

新一轮结果保存后，关闭须带本轮版本：

```json
POST /api/product-works/close
{"product_ref":"org/batch/product/rev1","expected_version":2,"results_saved":true,"outcome":"completed"}
```

接续后的商品漏传版本返回 HTTP 409 `PRODUCT_WORK_VERSION_REQUIRED`，版本不符返回
`PRODUCT_WORK_VERSION_CONFLICT`。未接续的第 1 轮仍兼容旧的无版本 close。
归档使用本轮最新成功游标；旧 close、旧归档执行和迟到回调不能关闭本轮。
调用方应消费原结果并保存本轮关闭回执，不把重新变为 active 当成重新生成成功。

发布与回退边界：旧调用方若尚未持久化 `version`、仍发送无版本 close，不得替它调用
resume 进入第 2 轮。取消商品总量限制可独立发布并继续兼容第 1 轮调用；实际接续须等
调用方配对。数据库一旦存在 `version>1` 的商品，不得让不具备该版本检查的旧镜像以
可写方式运行同一数据库：旧 close 会接受过期调用并复用旧归档键，破坏新周期的归档身份。
故障时保留原库/原回执，暂停相关写入，前向修复或使用仍保留版本检查的兼容恢复候选；
不清零版本、不删历史、不恢复旧库覆盖之后的成功结果。既有 C 后不得回滚到 130 的限制仍适用。

### 同一资源账与动态派发

`PoolAdmission` 每秒重读原账号存储、原任务回执、原节拍文件和现有设置。普通 Key、公司登录、内部 Chat/图片调用及原生 Codex HTTP/SSE 都从原文本或图片任务进入同一准入事务。保存成功的新账号及恢复账号自动参与符合其授权、模型及额度的下一次选择，原等待无需换 Key、重启或重提。重复上游账号按原节拍身份去重，不增加容量。

| 资源 | 实际计算与含义 |
| --- | --- |
| Chat 活跃轮次 | 每账号按 `chat_account_concurrency`（默认仍1）计活动轮次；正在读取的响应流占位，保存的会话不计位。配置入口已支持先验证2路，不在代码升级时自动提额 |
| 图片生成 | 每号上限为 `min(image_account_concurrency, 该号可用图片额度)`；显式 `image_gen.remaining` 更低时采用更低值。UNKNOWN保留占位；原任务已持久化结果ID和生成结束证明后，下载/保存不继续占生成位。多次模型发送的原多图请求在整个已知序列结束前保留占位 |
| 原生 Codex | 每个具备新鲜有效模型/额度观察的账号最多1轮，同时受原 `codex_max_concurrency` 约束；原会话绑定和待定响应同样限制领取 |
| 节拍与冷却 | 账号请求间隔、模型轮次发送间隔、上游冷却分别取下一可发时间；有空位不等于现在可发送 |
| Provider 技术保护 | 共用调度的文字执行数随可用物理账号轮次计算，移除原全局4限制；图片执行器允许生成和保存重叠，但总在途工作不超过可用图片容量的2倍，防止慢下载无限累积线程。同时执行输入256MiB和原传输 body-reader 限制保留；磁盘排队不占执行线程 |

账号停用、异常、授权或模型额度不可用会停止相应新派发；提交前再次核对。已提交/UNKNOWN 原任务不改号、不释放为“可重发”，恢复只读原结果。模型特定限制只影响其模型；Codex额度不能代替 Chat图片额度。缺失占用用 `null`，已知没有占用用 `0`；未知额度使该路线不准入，但不会伪造一条额度为0的观察。

原 `/api/workbench/ai/pool/resources` 投影增加 `accounts[]`：每行 `provider_account_identity`、`enabled`，以及 `chat_turn` / `image` / `codex` 的 `capacity, occupied, free, dispatchable_now, next_at`。汇总保留 `slots_total/inflight/slots_free`，增加 `dispatchable_now`、`queue.mode=durable_original_receipts`、`queue.queued/by_source`、`execution.active_input_bytes/max_input_bytes/chat_workers_active/chat_workers_limit`。2026-09-27候选同时投影原账号安全引用、可派发状态、队列等待原因/最长等待、核查原结果/图片保存数和图片执行器占用。Workbench配套显示真正可启动数、异常账号和前驱阻塞；旧服务缺字段显示未知，不能据余量推定可派发。未另建账号或任务数据库。

基础公平以认证后的来源轮转，再按来源内owner轮转并在合格账号间轮转；同owner按接受顺序，同会话前序保留。游标保存在原SQLite runtime行，重启不归零。普通Key的来源取真实Key ID，公司来源按已验证公司+用户归组，多连接器保留各自原回执owner而不会增加这个用户的派发份额；私网管理员调用仅接受服务端允许的消费者名。Workbench 配套给两方向上新的共同 Worker 标记 `internal:listing`，给 Content 标记 `internal:content`；Happy 沿原公司身份，未修改其本机传输。普通客户端自报来源/优先级不改变调度，不新增预算或权限。

可信商品来源可选传入 `product_work.fairness`，且必须恰好包含三个非空字符串：
`organization_id`、`subject_id`、`root_workflow_id`。只有管理员认证的内部商品入口接受它；
调用方须从已验证的人员目录取得 subject，并冻结原业务根，不能使用服务账号名或客户端自报身份。
Provider 在商品首次受理时保存三字段；后续文字、图片和合法后继必须一致，关闭、重启和接续不会改写。
调度按公司与人员共享份额，再轮转此人的业务根，并保留根内商品及文字/图片轮转。
原 owner、来源隔离和账号限制不变；不改 `scheduling.workflow_id`，也不默认并发为 1。
旧任务没有该字段时保持原输入及 hash，不能事后补入；不可用时省略整个字段，不传 null。
部署顺序为先上线支持可选字段的 Provider，再启用后台发送；旧 Provider 不支持时不得丢字段重试。

### 2026-09-27接续：占位、公平与真实验收

对应用户对五项补齐计划的“补吧”。本候选基于已含认证异常恢复PR64的main b0e878e，保留原Provider PR63终结空响应后继方案的独立范围；未修改线上并发值、10/60秒发送节拍、116 HOLD或55条停止恢复标记。Workbench配套取消整款四位预算，只保留同商品互斥和旧回执恢复；各入口仍调用原Provider持久调度。

前驱结果区分缺失、正在执行、失败、UNKNOWN、图片保存待完成、未确认和人工停止恢复；公开等待信息包含同owner的 `previous_task_id` 与 `read_original_predecessor` 操作提示。这里只查原记录，不因明确失败或UNKNOWN自动新建会话、换账号、重发生成。新任务只在前驱确已保存且原绑定确认后继续。

真实验收仍是 `waiting-external`，依赖唯一发布协调部署准确Provider/Node/Web工件。离线多进程、重启、断线、账号停用恢复、满队列、公平、2/4路容量和UI证据只证明工程行为，不能替代以下步骤：

1. **准确上线与原负载：** 读取运行digest、资源设置revision和健康账号；选择原已授权、未HOLD且没有UNKNOWN重发风险的商品队列。记录原owner/request/account/conversation身份、初始排队和已保存结果；不为压测新增无业务用途图片。
2. **每账号两路：** 通过原带revision的设置入口把活动对话设为2，沿原队列至少观察每个健康账号一对真实重叠且最终保存成功的请求。保留当前image上限和发送间隔。按小时报告已成功图片、仍未知结果、失败率与等待p95；样本不足或上游限流增加时维持/退回原设置，不推定4路稳定。
3. **四路只作后续实测选择：** 两路稳定且有足够原业务样本后才用同一入口做有界四路试验，比较吞吐和等待、429与UNKNOWN；若无实质收益或错误升高，恢复试验前revision对应数值。配置变更不终止原任务，不释放UNKNOWN。
4. **恢复验证：** 先用隔离回归覆盖无发送领取过期、已发送进程消失、下载失败和前驱失败。线上仅在发布协调的安全窗口验证单服务重启及单账号停用/恢复；保留原请求读回，不断开全公司网络或清库。真实故障事件按实际是否发生单列，不能把测试注入写成真实上游事故。
5. **连续24小时：** 从上述准确部署和原负载就绪时起保留完整UTC起止窗口、各小时日志与资源读回，核对接收数=排队+执行/恢复+已完成/明确失败，抽查原身份和成果无丢失、无重复。没有业务输入时记录空闲原因，不计成24小时持续成功生图。服务重启/账号恢复后仍原ID接续才关闭相应项。

复用 `scripts/audit_pacing_log.py`：对有界完整日志导出运行 `python scripts/audit_pacing_log.py < provider-window.log > pool-window-report.json`。新增 `task_finished` 来自原回执终态，按请求去重并以最新恢复结果统计 `hourly_outcomes`，成功、失败、UNKNOWN分别列出；图片数量证据缺失单列，失败率分母只含已知终态。采样上限只截取样本列表，小时统计遍历全部导入事件。脚本保留 `real_24h_acceptance=unverified`，日志片段/假时钟/短测不能自动关闭验收。无需新定时器或第二套监控服务。

### 原任务持久化、领取与恢复

#### 上新图片输入的磁盘占用

整件资料和各轮文字输入可能包含内嵌图片。账号池对大于等于 256 KiB 的图片字符串启用无损压缩。原文件名、请求号、图片顺序和内容保持不变。每份输入仍可独立恢复，客户端无需改动。普通请求保持原格式。

启用写入前，先确认当前版本和可回滚版本均能读取原 JSON、单文件图片引用和 gzip。旧备份保留原状。写入压缩资料后，恢复服务或备份也要使用兼容版本。

恢复整件资料时，将同一时间点的一致 SQLite 副本和完整的 `text_tasks_inputs/` 目录一起恢复。新版 `image_tasks` 导出覆盖 `task_runtime` 中已准备但尚未产生请求的整件计划、各轮描述和结果，以及步骤所引用的原始图片来源。旧导出只遍历请求回执，未包含的文件必须从同一时间点的完整目录恢复。保留现有完整恢复点和原有备份范围。

轮次取得并保存确定回复后才复用图片。整件内优先引用商品原计划，旧流程通常引用同一商品已成功的首笔文字输入。换号接续时，若原步骤已确证未发且撤回，接收账号的回复保存后可引用该步骤保留的原图。重复图片按原位置记录，未匹配图片、提问、回执和结果仍保留。未答、暂停和原件未核实的步骤不会改写，也不会因文件处理失败重发。恢复时先放回整件计划和原始步骤文件，再从原请求读取图片。读取器仅解析同一商品的一层引用，核对来源摘要并按原请求验证还原结果。

启用写入前先部署并保留可读 `listing_step` 的版本作为回退版本。已收到回复的存量输入可用 `python -m scripts.compact_listing_inputs <原库路径> --kind answered-text --after 0 --count 8` 预览，图片编辑使用 `answered-image`。确认同一页后加 `--apply`，按 `through` 接续。一次只替换一份。中断时先读回原页，已引用的文件会核对后跳过。沿用 SQLite 回滚日志模式的末次只读事务核对状态，WAL 模式保留文件原样。避免与备份和原件审核同时操作。回退到不支持此格式的旧版本前须将引用完整还原并核验。

既有输入按需分批处理。下面的命令只估算收益，使用原账号池服务用户和原任务库。用 `--kind text` 检查内部上新文字输入。

```sh
python -m scripts.compact_listing_inputs /app/data/text_tasks.sqlite3 --kind plan --count 8
```

同一轮只处理一个范围。获得该范围的操作许可后，加 `--apply` 执行。每份输入都重新核对商品和原请求，逐字节比对解压结果，再原位替换。库表、回执、工作进度和备份不变。以返回的 `through` 作为同一类型下一页的 `--after`，直到 `end` 为真。文件大小差只说明内容压缩量，磁盘净变化另读文件系统可用空间。

执行中断时先从同一页只读核对。已完成文件会被识别并跳过，遇到目录占用、原件变化或校验失败时保留原记录。不要删除正在引用的输入或按文件大小直接合并不同商品。

原文字读取与归档使用同一个 60 秒操作预算，覆盖会话/账号锁等待、凭据刷新尝试、
账号节拍、HTTP 和归档确认；嵌套步骤只能缩短剩余预算。图片恢复将同一截止时间传入
原读、文件地址查询和下载，包含 worker 排队时间。预算耗尽会清理本次恢复领取与 reader 许可，
不宣布原生成失败、不重发，也不把本地超时写成凭据失效。
这不是强制中断本地保存的墙钟保证：OAuth 已返回的轮换凭据必须完成保存，本地持久化也不被中途取消。
原有独立密码维护线程仍属于账号维护，不继承原结果读取预算。

沿用 `data/text_tasks.sqlite3` 的原 `requests` 表，原图片 JSON 收据一次导入同库 `image_requests`，原 JSON 保留为迁移前历史。恢复所需实际文本/参考图 bytes、原请求身份和必要转发字段写入同目录 `text_tasks_inputs/`（目录0700，文件0600，受控文件名、无符号链接），先 fsync 输入，再提交原 owner/ID/输入一致性记录。公开回执不暴露私密输入、路径或账号凭据；重复同 ID 同输入只读原记录，不同输入409。

领取使用 SQLite `BEGIN IMMEDIATE`：同时核对所有原任务占用、账号状态、顺序，保存原账号绑定与30秒领取租约；执行中每10秒续租。账号 JSON 及完整模型响应流节拍使用进程间文件锁。所有进程必须共享同一本机数据根、同一版本及支持 POSIX 锁的文件系统；验证覆盖本机多进程，不宣称跨主机/NFS或其他账号存储后端已验证。

准入保留已有 `provider_account_identity`。尚无此图片/会话身份字段的合法账号（包括旧、新 Codex-only）使用原 `managed_pool_account_ref` 派生同一个稳定、不含凭据的身份，正常读取不回写账号；以后创建普通会话绑定时保存的也是同一身份。原 pool ref 随既有凭据轮换持久保留，多进程读取沿它接续令牌别名；原 Codex affinity、response 归属及 UNKNOWN 不改绑，不要求生产手工补字段或先做一次图片调用。

模型 POST 前持久记录“可能已发送”并再次检查原领取。租约过期而尚未开始发送的任务重新等待；可能已发送的任务转原 UNKNOWN，不能换号补发。公共持久 `/api/chat-requests`、内部持久 `/api/conversation-bindings/text` 及 `/api/image-tasks` 按原账号、会话及请求消息查询。持久图片已保存结果 ID 时仅重新下载，不调用生成。原生 Codex 已落盘的原始输出可按同请求 ID重新订阅，缺少权威原结果读取能力的 Codex UNKNOWN 保留待查，不发起替代请求。无稳定请求ID的旧客户端不能获得跨客户端重试去重保证，应采用更新后的调用合同。

既有 PPT/PSD 文件任务也经同一原文本任务存储准入，原文件任务查询接口投影同一收据；等待输入重启可恢复，旧文件 JSON 记录不重建。文件任务 UNKNOWN 没有新增自动导出/重生成路径，也不冒称支持图片任务的原结果下载恢复。搜索以其实际固定模型检查可用性。

旧版原图片收据若没有可恢复输入或原请求消息边界，保留旧记录/明确未知状态，不从 hash、prompt相似度或会话末尾猜测重建。兼容接口的多图调用顺序运行显式槽位，已发送槽位不能二次发送；公开持久图片任务仍为一任务一图。

直接兼容 `/v1/chat/completions`、`/v1/responses`、`/v1/messages` 的普通文字路径现在保留原 Chat 历史、实际发送根节点、原用户消息 ID、流中返回的会话 ID 和原协议响应 ID。中途 EOF 不再生成成功结束事件；重启后沿同一原回执的恢复租约做有界原账号 GET，唯一完成结果通过原协议格式化并落入新的私密完整响应文件，再原子更新该回执。已打开的订阅固定读取原前缀文件，不把新完整响应拼到旧前缀后；同 ID 重连取得完整结果，原响应/工具调用 ID 保留。恢复不调用生成处理器，不重复写一次调用日志。恢复次序复用原 retry 时间，避免短退避的旧扫描长期挤压其他到期读取。没有完整定位和格式元数据的旧兼容收据仍不进入这个文字恢复器。

`/v1/search` 及 Chat/Responses 的搜索工具路径也沿上述原回执恢复：准备和模型提交使用同一个已持久化用户消息 ID，流中取得的会话 ID 立即保存。没有收到会话 ID 时沿原账号做有界消息定位；只采用原请求唯一终结分支的答案和引用，不取会话最新回答、不以片段稳定或超时判成功。恢复保留原 Responses 搜索调用 ID、消息 ID 和响应 ID，复用同一私密完整输出发布方式。准入检查搜索实际发送的固定模型 `gpt-5-5`，实际模型只投影到原回执的调度字段，原输入封装和哈希保留客户端别名；升级后同ID同输入可继续读旧成功/UNKNOWN结果，不因内部模型映射收到409。启动时校验已保存输入后，只修正尚未领取的旧排队搜索的调度模型，并以原回执比较更新防止覆盖并发领取；该模型额度恢复后原等待请求可重新领取。实际输入变化仍冲突。此项有隔离测试，尚未做真实上游断线恢复验收。

未走公开持久图片适配的 Chat 路线 `/v1/images/generations`、`/v1/images/edits`、Chat 图片和 Responses 图片现在也使用原文本回执的恢复租约。执行前保存格式参数和每图原消息 ID，执行中保存原会话、结果 ID 及私密成果文件；SQLite 备份同时保留这些文件。恢复只读原账号的原分支，已有结果 ID 时直接解析原下载地址，任何原地址失败都不把部分图片报成功。原分支已终结而下载失败时可释放模型轮次，图片生命周期与原结果继续等待；仅有图片文件而无终结证据时继续保留轮次。下载成功成果不重画，后续恢复复用本地文件。

多图中途失败后，先由同一恢复租约确认并保存已发送图，再将原回执的未发送余项放回原准入调度；账号恢复后原请求自动续行，仍绑定原账号并参与来源轮转。过期恢复 worker 不能覆盖新领取结果。完整协议响应从保存的成果重新整理，保留已发出的响应 ID；旧订阅只读原前缀，同 ID 重连取得新的完整响应。恢复记录区分读取原会话、解析下载地址、下载、保存和格式化阶段；ChatGPT GET 的429保留原请求关联及账号冷却证据，对象存储下载429仅退避下载、不使ChatGPT账号冷却。以上为隔离测试证据，尚未做真实上游图片断线/重启验收。

尚未完成的 P3 范围：原生 Codex UNKNOWN 的完整上游结果读取。原生 Codex 在 `response.created` 时保存真实上游 response ID 和可得 HTTP 请求 ID，但没有凭此虚构可用的 GET 恢复端点。原生 Codex UNKNOWN、缺少定位/格式元数据的旧 raw 图片收据仍只重读已落盘响应或前缀，不补造尾部、不重发；不能称所有兼容路径的原结果恢复已完成。带公开图片标记的同步图片接口继续沿 `/api/image-tasks` 原收据查询和恢复下载。

结果 UNKNOWN 与模型轮次是否结束分开计算：原 GET 只有在原用户的唯一完整分支上证明最终助手消息 `finished_successfully/end_turn=true`、且没有活动或歧义分支时，才可保存轮次结束证据；空结果仍保持 UNKNOWN 及同会话顺序，其他独立等待可使用已经证实释放的轮次。旧公开 Chat 收据的明确 `stream_open/http/conversation/422` 原模型拒绝证据可直接排除模型占用，原输入身份不改写。另对已发送的原生 Chat 文字请求，只有完整 `stream_open/http/conversation/404`、结构化 `detail_text` 原因精确为 `Model not found` 及发送时间线证据，才可在没有活动执行或恢复领取时把原回执纠正为 `failed/MODEL_NOT_FOUND/rejected`，停止恢复调度；保留原请求、原错误及已有恢复历史，不重发、不清时钟、不切换模型。已有成功/内容及缺乏明确证据的404或超时不适用。原生持久 Chat 文字请求在本地执行者已退出或原执行领取已过期、且没有恢复读取者持有领取时，沿已有规则处理：受理至少15分钟，并在此后取得至少3次符合条件的原结果查询，最近一次仍为允许的无结果原因，自动保存 `failed/RESULT_UNRECOVERABLE` 与私有 `_execution_wait_ended_at`，同时撤销过期领取以阻止旧worker续租、回写或再次发送，释放本地调度位。后台查询与显式恢复采用相同计数；已有合格证据在下一次原子调度时同样生效。这是结束本地执行等待，不能证明上游终结：`upstream_outcome=unknown`、原账号/会话/消息、同会话前驱保护及原ID查询均保留，不重发原请求。普通超时、网络/授权/限流查询失败、活动或歧义分支、次数不足，不能单独触发此决定。迟到的准确原结果仍可保存；后续读取失败或重启不能重新占回已释放的位。已有明确空终态保持原纠正合同。此规则不扩展到原生Codex、兼容转发、文件或图片任务；图片生命周期占用仍另算。

缺少原上游对话定位时，恢复扫描只在原账号内按原用户消息 ID 查找。单个候选的404、超时、5xx或格式错误保留为未读证据，并让同一有界窗口中的其他候选继续检查；每个候选每轮最多读取一次。候选重试从30秒开始退避，服从更长 Retry-After；账号级401/403/429立即结束本轮，不改号绕过。原20秒扫描预算、100候选持久窗口和SQLite领取不变。窗口满且全部候选不可读取时仍明确受阻，不丢弃未读项以扩展范围，也不据此判定没有结果。

`_recovery_conversation_scan.failed_reads` 是原私密回执内的增量字段，保存未读候选及脱敏错误、次数、下次时间；成功检查的候选不会因另一个失败被反复重查。跨页保留未读项与已找到的暂定匹配。列表覆盖完成不等于详情已全部检查；仍有未读项时，即使已找到一个匹配也不能宣布唯一结果、修改原上游绑定或释放占用。全部覆盖和详情取证完成后，仍使用原精确父消息及唯一终态分支验证。旧扫描记录可继续读取；不自动重放旧输入，不解除显式 `_recovery_suppressed` 停止标记。

公共持久Chat回执的 `recovery.scan` 分开展示 `list_complete`、`listed_total`、当前窗口候选/已检查/未读数量、暂定匹配数，以及脱敏候选失败。`recovery.last_read_error` 保留阶段、HTTP状态、错误分类和Retry-After，不保存异常正文、地址、标题、凭据或原账号/对话ID。候选引用仅为稳定哈希，操作人可在授权的原环境内核对；恢复次数仍不等于完整扫描次数。`recovery.next_at` 是任务级下一次恢复时间，单个失败候选的 `next_at` 是其最早可重查时间。

无需触发恢复GET即可使用 `python scripts/audit_recovery_scan.py --database <授权SQLite路径> --owner <原归属> --request-id <原请求编号>` 检查一条原回执。脚本只用SQLite `mode=ro`/`query_only` 读取，不导入Provider、不访问上游、不创建缺失数据库、不修改回执或停止标记。使用一致的授权副本或既有可读SQLite/WAL文件，不用 `immutable=1` 忽略最新WAL。报告只含经过筛选的状态/计数及候选哈希；它不是结果恢复成功、未执行证明或重发许可。生产旧请求是否恢复、操作人停止的记录是否继续及新的业务验证均另按原授权取证。

本次真实只读范围（2026-09-21）：现役仍为 Provider42，候选基线 `a8697d8036edf9e8c34815147a772cfa785b40d1`。原 `inv-g8wggugvrj` 对9个指定 UNKNOWN 最多12次 GET、0 POST，9条原回执字节不变，仍不能归属原结果；账号文件同期有变化，不能将其宣称为未变或归因于本读取。后续 P6 新原请求使现场成为512文本/10 UNKNOWN；`inv-b8wh180jme` 仅查询这10个原ID的白名单诊断，0 Provider/GET/POST/写。其中2条有完整模型入口422证据，2条422缺阶段、2条timeout/stream_open、4条缺诊断。因此此代码对这组证据只能排除2条模型占用，其余8条继续未知，不能宣称已解除生产迁移容量阻塞。这10条是status=unknown样本；精确副本预检还须把旧failed/RESULT_UNRECOVERABLE且upstream_outcome=unknown的记录计入，不能将这10条当作全部未知执行。原精确制品预检 `inv-d8wfs006gr` 的236图/217成功/509文本保存证据与Chat可派发0的阻塞保留；本轮没有生产切换、原任务重发或新图生成。

协议在发送前明确拒绝（如空消息HTTP400）保存 `failed/PROTOCOL_REQUEST_REJECTED` 和原HTTP错误语义，不变成UNKNOWN或无限重排。只有明确的可恢复容量/领取暂不可用才等待。兼容执行者通过原 `LoggedCall` 在结果落盘或失败/流结束时记录一次调用，保留Key、原请求ID、实际账号及可得429证据；HTTP订阅断开不取消记录，同ID重连不重复写成功日志。

部署时须由协调者按 Workbench 当前 runbook 和不可变 digest，先完成候选制品预检与可恢复备份，停止旧 Provider 写入者后再导入/启动，不能让仍写 `image_tasks.json` 的旧版本和新版本混跑。现有备份的 `image_tasks` 选项包含一致的 SQLite 副本、各请求回执直接引用的私密输入和已提交输出前缀。整件程序另需完整的 `text_tasks_inputs/` 目录，与原账号、节拍、图片存储整体保护。回退保留切换后新增/修改的 SQLite 记录与输入，不得直接用旧 JSON 覆盖回退或删 UNKNOWN 后重画；旧版本不理解新等待记录，故必须先停止新写入者，逐项核对待处理记录和恢复路径。此次没有执行迁移、部署或生产参数调整。结束本地等待的新字段保存在原SQLite收据内；回退到不识别该字段的旧版会重新保守计入这些未确认轮次。回退预检必须核对这一容量变化，不能删除原收据或把上游结果改为未发送。

内部 bound-text 与公共顺序会话共用原 Chat 的发送前检查：以原账号读取原 Chat，核对会话身份、当前父消息和明确的归档状态；已归档时复用既有取消归档及游标读回，确认后才发送模型请求。读取/恢复不确定时沿原任务保存 `CHAT_ARCHIVE_RESTORE_UNCONFIRMED`、`upstream_outcome=not_sent`；接入准入调度的任务继续等待，不新建 Chat 或切换账号。该检查只作用于获准执行的新轮次，不重排旧 `UNKNOWN` 或 `failed/RESULT_UNRECOVERABLE`，也不把前一轮父消息结束当作本轮结果。此修复不授权部署时批量取消归档或重发历史请求。

### 内部缺失原消息的显式后继

此能力只属于现有 admin/Content `POST /api/conversation-bindings/text`；普通 Key、公共 Chat 和 Happy 合同不变。默认 UNKNOWN 仍只查原结果。只有业务明确决定承担潜在重复风险后，才可提交以下七个字段（示例是虚构身份）：

```json
{
  "supersedes_request_id": "old-request",
  "client_request_id": "one-persisted-successor",
  "provider_binding_id": "original-binding",
  "provider_account_identity": "original-account",
  "client_conversation_id": "original-client-session",
  "conversation_id": "original-chat",
  "parent_message_id": "original-submission-parent"
}
```

此分支禁止携带 `messages`、`model`、`image_model`、`thinking_effort` 或其他字段（下述受限目录派生参数除外）；包括传入默认值也会拒绝。服务在同 owner 下读取原 `_input_ref` 并核对原请求 hash、绑定和提交父消息，复用完整原输入，仅替换新请求 ID、附旧引用，并在受理前持久保存新请求的完整输入。不会向客户端返回提示词或私密文件引用。普通请求省略新字段时，原默认值及 request hash 语义不变。

前提是原请求为内部 Chat 文本、`failed/RESULT_UNRECOVERABLE`、`upstream_outcome=unknown`、本地执行等待已结束、原消息缺失，且无有效执行/恢复领取或停止标记。原 SQLite `BEGIN IMMEDIATE` 中复核，一个原请求最多一个后继；原记录、消息 ID 和发送次数不修改。不允许借此跳过同会话的其他未完成请求，也不支持递归替换后继 UNKNOWN。

| 情形 | 返回及调用方动作 |
| --- | --- |
| 同新 ID、相同七字段 | 返回原新回执，继续查此 ID，不再次生成 |
| 同新 ID 改字段 | HTTP 409 `CONVERSATION_REQUEST_CONFLICT` |
| 不同新 ID 争同一旧 ID，或存在其他未完成轮次 | HTTP 409 `CHAT_SUPERSEDE_CONFLICT` |
| 原输入缺失/损坏、身份不同或旧状态不符合 | HTTP 409 `CHAT_SUPERSEDE_INVALID`，未受理 |
| 原执行/恢复仍有有效领取 | HTTP 409 `CHAT_SUPERSEDE_PREDECESSOR_BUSY`，未受理；等待后沿同新 ID 核验 |
| 已受理后查到旧 user 或旧终态 | 新回执 `failed/not_sent`、`CHAT_SUPERSEDE_ORIGINAL_FOUND`；查 `supersedes_request_id` 的原结果，不换新 ID 再发 |
| 原 parent/分支漂移 | 新回执 `failed/not_sent`、`CHAT_SUPERSEDE_CURSOR_CHANGED`，停下处理原会话 |
| 原 Chat 读失败/限流，或原领取暂忙 | 新回执 `queued/not_sent`、`CHAT_SUPERSEDE_READ_UNAVAILABLE` 或 `CHAT_SUPERSEDE_PREDECESSOR_BUSY`；保存同一新 ID 等待 |

响应新增 `supersedes_request_id`，结果只按新请求自己的 user/assistant 分支核验。领取及发送前都会重核原记录；原 Chat GET 在账号冷却后执行，早于模型提交标记，GET 同样计入发送间隔并遵守真实 429 冷却。原账号、Chat、提交父消息、客户端会话固定；已归档 Chat 复用原取消归档及读回检查。

**这仍然是新执行，不是取回旧结果。** 最后一次 GET 后仍须遵守账号请求间隔，上游也没有原子“确认旧请求不存在并提交新请求”的接口；GET 与 POST 之间仍可能出现旧结果。工程只能阻止已观察到的迟到结果和本地重复派发，不能承诺上游 exactly-once。本候选测试不授权历史请求生产重发；业务执行必须另核对应旧对象及重复风险决策。

无数据库迁移、新服务或配置变化。发布需先 Provider、后使用此字段的内部消费者。接受后继之前可回退旧镜像；一旦已受理后继，**不得直接降级为不识别此合同的版本**：应保留识别此合同的运行版本处理在途/等待及原 ID 读回，或由发布负责人核定只暂停新提交的回退方案，保留原数据库和输入。不能删除后继或清空 UNKNOWN 来回退。

#### 已受理、尚未发送请求的后继关系补登记

当内部 listing 已依据原业务授权创建排队请求，但漏记与原缺失消息的后继关系时，可用 `POST /api/conversation-bindings/text-requests/{queued_id}/reconcile-queued-successor` 补登记。此入口仅限 admin 且可信来源为 `internal:listing`。调用方先核对原授权与来源；它不是新建请求或普遍重试入口。

请求包含 `client_request_id`（须与路径一致）、`original_request_id`、上述五个原绑定/游标字段，以及严格布尔 `dry_run`（缺省 `true`）。禁止传入提示词、模型或新输入。只读预检返回 `eligible=true, reconciled=false`；显式 `dry_run=false` 才在原事务写入既有后继关系。两者都返回 `type=queued_successor_reconciliation` 及原排队/前驱 ID，调用方须独立保存这一类型的登记回执，不能把它当成生成结果或伪造为其他恢复回执。

首次登记要求排队请求只有 accepted 时间线、完全无发送痕迹、领取、结果或恢复工作；前驱仍须满足原缺失消息合同。两份持久输入及各自 hash 必须核对通过，完整输入仅允许 `client_request_id` 不同。登记保留排队请求 ID、消息、输入、hash、顺序及原 UNKNOWN 回执；正常调度和两个发送前检查继续生效，不绕过账号容量或原节点查验。

已按 `ORIGINAL_RESULT_NO_FINAL` 停止的原请求，需显式带严格布尔 `continue_after_no_final: true`，并满足已有 no-final 读取证据、无结果和无活动领取条件。若 listing 的同一逻辑写入已经产生不同 writeAttemptId，调用方须先用原 job、item、writeName 和输入业务 hash 证明两条请求属于同一写入，才可同时带 `reconcile_attempt_step: true`。此兼容模式只接受 `direct-listing.accessory.recognition:<该请求自身的规范 UUID>` 步骤标识，且 UUID 必须等于对应的 `client_request_id`。其他输入必须逐字段相同；两条记录必须已属于同一 ProductWork、同一公平调度归属，并分别具有与各自冻结输入一致的原有 member。它不允许调用方传入替代步骤、补建成员或跨商品认领。

该模式只补存既有排队请求的后继关系与显式模式，不修改两份输入、hash、步骤或原 UNKNOWN。幂等读回、领取、实际发送前及商品关闭归档均继续按各自原步骤核对；迟到成功、成员变化、不同输入或第二条后继仍阻止执行。调用顺序为同参数 `dry_run=true` 后 `dry_run=false`；后者会唤醒正常调度，预检通过不代表之后必然发送。部署 Provider 后才能启用此调用；未完成正式登记的旧排队请求不会仅因升级自动改变关系。

登记响应丢失时，重复相同调用只返回已登记的事实，不再写入、唤醒或发送；即使排队请求之后执行完、当前游标已前移，也按冻结输入核对原游标。首次预检不适用或冲突返回 409；来源/角色不匹配返回 404；请求格式错误返回 422。登记后不得降级到不认识此标记的旧版本处理该请求；保留原数据，由发布负责人安排兼容回退。真实业务完成仍须按该排队请求取回、保存和归档结果。

#### 明确 MODEL_NOT_FOUND 拒绝后的原 Chat 重试

同一内部 `POST /api/conversation-bindings/text` 接受以下三个字段。它只适用于原回执已保存完整 `stream_open/http/conversation`、HTTP 404 与 `Model not found` 明确拒绝证据的原生 Chat 文字请求；不是 UNKNOWN 恢复，也不把已开始提交的旧请求改成未发送。

```json
{
  "supersedes_request_id": "original-rejected-request",
  "client_request_id": "one-persisted-retry-id",
  "client_conversation_id": "original-client-session"
}
```

调用方先在原业务任务中保存固定重试 ID，之后始终使用这三个值。禁止提供 messages、model、thinking_effort、账号、物理会话、product_work、derived_input 或 continue_after_no_final。Provider 从原私密输入继承完整文字、图片、模型与业务来源，核对原 hash；不使用调用方新版提示词重建原任务。原输入未指定、但派发回执已确定的账号和绑定沿用该回执；输入与回执矛盾时拒绝，不重新挑号。

首请求被拒、尚未创建物理 Chat 时，无须虚构 conversation_id 或 parent_message_id：沿原绑定、原账号创建会话。已有物理 Chat 的继续请求被拒时，沿原物理会话和提交父节点，发送前按原账号节拍检查旧请求未出现、父节点未变化。原结果迟到、身份变化、账号不可用、暂停或领取仍在进行时，不能凭本接口绕过原校验。

明确拒绝也可能发生在一条已合法登记的 no-final 后继上。仅对“原始 no-final 请求 → 唯一直接后继明确 MODEL_NOT_FOUND 拒绝”这一层关系，允许用上述三字段接口登记一次拒绝恢复；Provider 在原事务内核对两层回执、原输入 hash、绑定、游标和 no-final 证据。原始两条存储记录中的前序关系、输入及 `continue_after_no_final` 保留不改；新恢复由服务端继承内容并关联被拒请求，不再要求执行一次 no-final 续写。调用方不能传入或改写这些内部信息。缺失或不匹配的祖先、派生输入、更多层后继、迟到结果、活动领取均不能凭这一例外放行；此次拒绝恢复本身不能再追加下一次恢复。

一个符合条件的明确拒绝请求最多登记一个 Chat 或 Codex 后继，任何状态均计入；不会因这次恢复失败再获得一次。上述 no-final 链的最后一次恢复不能再建立 Chat/Codex 后继，也不能用 `resume_missing_successor` 在同一 ID 下新增上游尝试；查询原结果与迟到结果恢复仍可进行。重复同一新 ID、同一参数只返回该回执，不重排或再次生成；原请求仍符合拒绝条件时，换新 ID 争用或已有 Codex 后继均返回 `CHAT_SUPERSEDE_CONFLICT`。响应和后续 GET 通过 `supersedes_request_id` 关联原失败；不提供派生提示词 kind 或另一个重试额度标志。queued 仅表示已受理，调用方继续查询同一新 ID，不能当作已发出或已成功。新后继沿原商品重新取得容量，旧错误与原始输入保留。

额外请求字段由接口校验返回 HTTP 422；完整旧七身份字段虽然是 UNKNOWN 的有效格式，对此类明确拒绝仍返回 HTTP 409 `CHAT_SUPERSEDE_INVALID`。原账号授权不可用时返回 `CHAT_SUPERSEDE_AUTH_REQUIRED`，不保存新后继，不刷新凭据或换号。登记前原请求已成功或不再满足拒绝条件时拒绝新建；已登记后、发送前发现原成功或原 user 节点出现，新回执为 `failed/not_sent`、`CHAT_SUPERSEDE_ORIGINAL_FOUND`；原游标变化则为 `CHAT_SUPERSEDE_CURSOR_CHANGED`。此时查询并处理原结果，不换新 ID 再试。

此分支只扩展内部消费者合同；普通 API、旧七字段 UNKNOWN/no-final 后继和图片请求的规则不变。Provider 上线并完成接口核验后，消费者才能启用。回退必须保留能识别已登记后继的版本，不删除新旧回执或原输入。

#### 空 wire 的 Codex 明确拒绝：一次受控重试

仅内部管理员可调用 `POST /api/conversation-bindings/text-requests/{D}/codex-rejected-retry`，请求体严格只有：

```json
{"client_request_id":"new-codex-retry-id"}
```

该入口只接受已发送并已终结的原生 Codex fallback D：`failed/codex_request_rejected/rejected`，保存的 wire 必须确实为空，且保留的 HTTP 400 `invalid_request_error/codex_request_rejected` 证据完整。D、其 Chat 原始拒绝 P 都必须没有活动领取、恢复租约、暂停、结果或 completion 控制；任一普通超时、UNKNOWN、非空 wire、迟到结果或已有子项均拒绝。调用方不能传业务内容、模型、账号、会话、商品或错误信息。

Provider 先在事务内登记唯一 E，继承 D 的保留 payload、model、account pool ref、已解析 Codex account、client/session、商品归属和来源；仅 `x-client-request-id` 改为 E 的 ID。登记后才交给原 admission/runner。网络发送边界会再次从保存输入重建并验证 P/D：D 的新结果、领取、暂停、租约、账户映射或链路变化都会阻止发送，并将 E 终结为 `failed/not_sent`，不能新建 F 或自动重排。D 的拒绝 wire/错误始终保留。

只有 E 已保存非空 completed 结果、P/D/E 的保留输入 hash、来源、商品步骤、顺序和当前控制状态仍全部一致时，ProductWork 才能将 P/D 视为已由 E 解决并按原 close/archive 流程收束。E 失败、UNKNOWN、空结果或证据变化不解除旧链阻塞，也不提供下一次 Codex 重试。

##### 原消息缺失的后继被拒，且自身图片仍在排队

对“已停止恢复的原消息缺失请求 R → 唯一已登记、明确 `MODEL_NOT_FOUND` 的后继 P”，若同一商品、账号和会话已有一条确定未发送的图片排在后面，内部调用方可用下面四个字段登记一次 C。`supersedes_request_id` 必须指向 P，不能再给 R 建第二个直接后继。这个分支不接受 `continue_after_no_final`；缺失原消息与存在原消息但无最终答案是不同的证据。

```json
{
  "supersedes_request_id": "existing-rejected-successor-P",
  "client_request_id": "one-persisted-child-C",
  "client_conversation_id": "original-client-session",
  "continue_before_queued_image_id": "existing-unsent-image-id"
}
```

Provider 从 P 的保留输入派生 C，核对 R/P 的唯一关系、原 hash、绑定及固定父消息。该图片引用只允许 C 在自己的这条未发送图片之前执行，不改原 sequence，也不允许跳过其他未完成任务。创建、领取及发送前重复核对同一关系；图片已领取、发送、结果不明、身份或输入变化时不放行。原 R/P 及失败证据全部保留，R 的 `UNKNOWN` 不改成成功或未发送。

发送复用原来的两次会话读取，核对 R/P/C 三个用户消息都未出现、固定终态父节点及其上下文未变化。查到迟到节点或结果时停止 C，沿原结果处理；不因此次接续申请丢弃旧答案。C 一经登记就消费这次机会，即使 R/P 后来改变状态，C 也不能再建立 Chat/Codex 后继或通过 missing-successor 接口换上游消息 ID。丢失响应和重启后只查同一 C；没有上游原子去重保证，不能宣称不存在潜在重复风险。

这仍然可能发起一次新生成，不是找回旧结果。调用方必须先在原业务任务持久登记 C，并配对传递图片引用、校验和保存结果，才能启用；仅部署 Provider 不代表原业务已接通。普通 Key、公网 Chat、Happy、其他 UNKNOWN 和生成并发配置不变。发布后以原任务的文字保存、原图片结果及归档分别验收；已受理 C 后的回退版本必须认识此关系，不能直接降级后放任原图片越过 C。

该商品的完成仍要求 C 有非空终态文字、原 A4 有成功图片结果，以及调用方确认结果已保存。只有这条完整且身份、输入和归属均一致的关系，才能在保留 R/P 失败记录的同时结束商品工作；普通后继成功不会解除其他 `UNKNOWN`。归档使用实际最后执行的 A4 会话位置，不能按登记先后错误地选中 C；归档前再次核对原关系，确认归档后才释放商品占用。迟到结果、活跃领取、暂停、外部会话成员或归档失败都不能被“新文字成功”掩盖。

#### 已发送但无最终回答的显式原会话后继

仅有商品归属（`_product_work_key`）的原请求也使用既有无结果读取预算；达到预算且本地执行等待已结束时，可以停止自动查询。商品父任务、成员、原输入和 `UNKNOWN` 均保留，不自动关闭、归档或新发生成。旧式 `_work_key` 生命周期、completion、活动领取、暂停以及仍在生成或身份不符等证据继续阻止这一出口。调用方必须区分“可再查原结果”和“可新发请求”：前者的 `recovery_retryable` 不能单独授权新生成；已有无替代关系的排队请求仍须核对，不因停止标记而跳过。

同一内部接口的七个身份字段可额外带 `continue_after_no_final: true`。此模式仅用于旧公司原生文字请求已经以 `ORIGINAL_RESULT_NO_FINAL` 停止自动恢复、至少三次有效读取仍为 `REQUEST_RESULT_NOT_FOUND`，且没有旧式 `_work_key` 生命周期、completion、暂停或活跃领取的情况；商品归属仍保留。客户端不能替换提示词、模型或身份。已保存的 text `_retry_cursor` 不代表活动领取：仅当它是精确绑定同一原 `conversation_id`、`request_message_id` 的完整空分支观测，才可保留并走这一显式后继；错锚、缺字段或 image-source 游标仍拒绝。只有下面的 `attributes_required_only_v4` 封闭升级可与此标志合用；旧 `category_directory_parent_v1` 仍不可合用。默认省略时继续使用原消息缺失分支，不自动开启重试。

已经合格停止的 no-final 事实与最近一次结果读取错误分开处理。显式原结果重查因连接、限流或其它读取错误失败，不会清除原停止事实；历史 `RECOVERY_READ_FAILED` 未保存安全详情的回执也保留此接续资格。后来读到的成功结果、原消息缺失、活动或变化的分支、身份不匹配等明确新证据仍拒绝，受理、admission 和实际发送前的原请求/分支校验不变。

后继受理前还会只读检查原绑定账号是否可用；账号授权失效时返回 `CHAT_SUPERSEDE_AUTH_REQUIRED`，不保存新后继、不刷新凭据或换号。恢复必须针对原账号，不能通过清除历史失败码或另造请求绕过。原请求 GET 的 `recovery_automatic_stopped`、`recovery_stop_reason` 和五项公开会话身份字段是停止/身份依据，不等于新版本已部署或保证此次会受理。调用方应先等支持该契约的 Provider 上线并确认原账号授权恢复，再沿已批准的同 ID 恢复分支执行；保留旧 absence-resubmit 等消费标记，不因普通 409 自行重放。

读取失败仅保存受限的 `recovery_last_read_error`（phase、category、HTTP 状态、Retry-After），不保存异常正文、凭据或提示词；已知本地账号授权阻塞归为 `RECOVERY_AUTH_REQUIRED`。旧回执缺少详情时不得猜测为网络故障。

Provider 保存唯一幂等后继，复用原输入、原账号和原 Chat。worker 首次读取必须证明当前尾节点是原 user 本身且没有后代，或原 user 后只有已完成的 assistant code / tool 唯一链，没有最终回答；原 user 必须已完成、身份和父节点匹配。发送前再次读取，要求尾节点和整条链的内容、角色、完成状态一致。迟到 final、分叉、新 user、运行中的步骤、归档或内容变化均拒发。实际发送父节点是已观察的原 user 或 tool 尾节点，原提交父节点和旧 UNKNOWN 收据不改写；新回执只认新请求的回答。两次读取之间的内容比较只存在内存，不保存私密上下文副本。此模式仍有 GET/POST 间上游迟到的风险，不等同上游取消或 exactly-once。

原回执已收回迟到结果时返回 `CHAT_SUPERSEDE_ORIGINAL_FOUND`；若答案只在发送前的上游图中出现，后继以 `CHAT_SUPERSEDE_CURSOR_CHANGED` / `not_sent` 拒发。调用方可在原授权内对原 ID 显式恢复读取一次，采用可核验的原答案；不能把任意游标变化当成已有答案，也不能换新 ID 再生成。补发仍失败或结果不明时保留同一后继，不递归补发。消费端须等支持原 user 叶节点的 Provider 实际部署后才启用此路径，旧版本的拒发回执不自动重排。

已登记的原生模型重试 `R → P(MODEL_NOT_FOUND) → N` 只有在 N 已发送、至少三次原结果读取后仍为 `ORIGINAL_RESULT_NO_FINAL/REQUEST_RESULT_NOT_FOUND` 时，才可一次性登记 `N → C`。C 的请求体仍只能是 N 的保留输入加新 ID、`supersedes_request_id=N` 与 `continue_after_no_final:true`；R/P/N 的 hash、绑定、正序 sequence 和唯一父子关系在同一 SQLite 事务内重验。P 或 N 有领取、暂停、内容/结果、公开/转发状态，R/P 迟到结果，或已有 N child，均拒绝；C 不能再产生 D。N 的用户节点已经存在，发送不把它当作缺失节点：两次上游读取均验证 R 到 N 实际父节点的唯一 user/code/tool 前缀、P 节点仍缺失，再验证 N 自己的 user/code/tool 尾未变；实际发送父节点取 N 当前尾，冻结输入父节点保持不改。受理和 queued 均不是已经发送或找回旧答案。

商品收尾可以识别已登记的直接 no-final 后继，以及上述严格 `R → P → N → C` 链，但必须重新核对整条链的唯一关系、保留输入及哈希、原账号/会话/来源/商品归属、执行顺序和当前控制状态。后继须已有非空、明确完成的文字；普通输入须等于原保留输入加既有接续字段，`attributes_required_only_v4` 须通过原派生规则重算。对于原生重试链，仅已保存的成功 C 可解除 R/P/N 对本商品收尾的阻塞，四项仍须完整登记在同一商品步骤中。调用方仍须确认结果已保存，再使用原 close/archive 流程；归档执行及确认时再次验证。原 UNKNOWN 回执不改成成功、不删除；停止轮询本身、未登记的新请求、失败/未知后继、其它未完成成员或证据变化均不能据此结束商品工作。

`combined_copy_compact_v1` 后继也按原派生规则重新核验保留输入后参与商品收尾。
若它来自仍未结束的 incomplete 原请求，后继成功本身不能证明原轮次已结束：
还须原请求的精确读取证明同一身份、同一分支已终结且没有 final，并且没有活动领取或新进展。
保存结果、关闭意图、归档确认与重启后的接续沿原商品记录执行；身份/hash 漂移或第二个后继均拒绝。

#### 旧属性任务的限定 v4 / High 升级

同一内部入口只接受七身份字段、`continue_after_no_final:true` 和
`derived_input:{"kind":"attributes_required_only_v4"}`。不能带新 messages、model、thinking_effort、目标类别或商品资料。
原输入须为 `gpt-5-6-instant/standard`、字面一致的已知旧类目或 required-only-v1 模板；类目模板必须只有一个可完整解码的目录叶，即使重复 ID 也不去重选取。属性模板的固定类别、required targets、schema 必须一致。未知前缀、额外指令、重复 JSON 字段、损坏的 image_ref/图片配对、schema 或来源属性索引均拒绝，不猜测修补。

Provider 从保留输入确定性生成 required-only-v4，固定 `gpt-5-6-thinking/high`；全部 SOURCE 值、来源属性原序、image_ref 与图片部分保持不变。schema 仅筛 `required && !provided_by_category && !already_satisfied`，每个入选行的字典及其他元数据完整保留；完整旧 schema/输入仍保留在原私密 input，旧 hash/回执/UNKNOWN 不改。v4 明确引用本请求真实 image_ref，要求正向商品证据，不默认猜测人群。同一账号不支持目标模型时拒发，不能换号或另开会话。原 no-final 资格、唯一后继、重启幂等、发送前原记录及两次上游分支校验全部复用。

回执返回 `continue_after_no_final:true`、`supersedes_request_id` 和 `derived_input` proof：`kind`、`original_input_hash`、`source_contract`（`legacy_category` / `required_only_v1`）、`original_model`、`original_thinking_effort`、`model`、`thinking_effort`、`target:{description_category_id,type_id}`、`schema_count`、`required_target_count`、`image_count`、`text_utf8_bytes`。不返回提示词、图片或 private input 路径。`model`/effort 升级只允许此 kind，派生 body/hash/proof 在受理和真正发送前重算核对。

输入不受支持、非法组合或超 64KiB 文本分别返回 `CHAT_DERIVED_INPUT_UNSUPPORTED/INVALID/TOO_LARGE`；原件资格、活跃领取、原结果出现、第二后继及 ID 漂移仍用现有 `CHAT_SUPERSEDE_*` / `CONVERSATION_REQUEST_CONFLICT`。上游读取暂时失败的已受理后继保留同 ID `queued/not_sent`，不能凭此再建一个。Provider 先发布，消费者再启用；一旦接受此种后继，回退版本必须仍识别其持久输入和关系。

如果首次提交在持久化前被冲突拒绝，消费者已经保留原 v4 升级授权及固定后继 ID，但后续读为 `not_found`，可沿专用 `POST /api/conversation-bindings/text-requests/{原后继ID}/resume-unsent-successor` 接续。body 仍是原七身份字段、`continue_after_no_final:true` 和上述 v4 kind，不能重构提示词。消费者的 `not_found` 本身不作为未发送证明：Provider 的持久 admission 必须先在事务内验证原输入和后继关系、保存唯一回执，才可能开始发送。专用接口会重复这些校验和首次输入审核；返回 HTTP 200 的普通原回执，queued 仅代表受理。已有同 ID/hash 回执只读回，任何状态均不重排、不改写 UNKNOWN；不同输入仍 409。不把普通 409 泛化为可重发，也不为 v4 已存在但失败的回执套用旧类目的重排规则。

同会话的历史 `REQUEST_MESSAGE_NOT_FOUND/UNKNOWN` 若已有唯一、严格完成的已登记后继，且两者顺序均早于当前原请求，原绑定/父节点/输入 hash 一致且无活动领取、暂停或工作恢复动作，则不重复占据后续接续的顺序位置。旧 UNKNOWN 原文保持；非终态、多后继、身份/顺序不符仍冲突，实际发送前仍查当前原请求的完整上游分支。

#### 413 类目目录的受限派生输入

上述七字段可额外带 `derived_input: {"kind":"category_directory_parent_v1"}`。仍禁止客户端提供替换 messages。除普通后继的全部前提外，原回执必须保留 `stream_open/http/conversation`、HTTP 413 和已开始提交的证据；413 本身不证明未发送，原 UNKNOWN 不变。

Provider 只识别保留的 Workbench 类目专用提示词：单 user 消息、空 schema、明确类目推荐指令，目录为 `compact_directory` 五元组或 `directory_candidates` 对象数组，所有叶必须有完整非空路径。未知格式、属性任务、缺层级拒绝为 `CHAT_DERIVED_INPUT_UNSUPPORTED`；参数或413证据不符为 `CHAT_DERIVED_INPUT_INVALID`。转换保留全部 SOURCE 字段、图片及 image_ref，以原顺序和重复叶计算每个真实根节点的类别数量，不做语义筛选。完整序列化文本（含消息封装和 image_ref，图片数据沿独立上传路径）UTF-8 超过 65536 字节时拒绝为 `CHAT_DERIVED_INPUT_TOO_LARGE`。

派生结果仅允许类目导航：`{"determined":true,"selection":{"kind":"branch","path":["真实根名称"],"scope":"subtree"},"attributes":[]}`，或 `{"determined":false,"attributes":[]}`。消费者必须验证该分支确实在原完整目录中；分支不是最终类目，不能直接用于发布。后续子目录沿该后继成功的实际游标继续。原请求若恢复成功，优先处理原结果，不再发送派生请求。

新回执的 `derived_input` 返回 `kind`、`original_input_hash`、`directory_sha256`、`category_count` 和 `text_utf8_bytes`。原 hash 由 Provider 从原 DB 记录绑定，无须客户端提供。目录指纹为 SHA256(UTF8(JSON.stringify(rows)))，其中 rows 按原序列保留全部重复叶，每行为 `[descriptionCategoryId,typeId,name,descriptionCategoryName ?? null,categoryPath]`；消费者可从冻结 recovery_request 重算并对照。派生请求保存自己的输入和 hash，并复用普通后继的唯一性、幂等及发送前原分支检查；旧输入及 hash 不改写。

#### 原后继已证实未发送时的一次性恢复

仅 admin/Content 可显式调用 `POST /api/conversation-bindings/text-requests/{request_id}/resume-unsent-successor`，body 是该后继原七身份字段及 `derived_input:{"kind":"category_directory_parent_v1"}`，URL ID 必须与 `client_request_id` 相同。禁止替换 messages、账号、会话、父节点或原请求引用；不新建后继 ID 或授权记录。运行实例必须具备持久 admission；缺失时 GET 不显示可恢复标志，显式接口拒绝且不消费一次性重排额度。

普通 `continue_after_no_final` 后继也可使用同一入口，但必须已经保存为 no-final 后继且没有派生输入。body 只能是原七身份字段和 `continue_after_no_final:true`，不能添加 `derived_input` 来伪装成类目恢复。原后继必须明确未发送，保留输入与双方 hash 仍通过原接续校验，原前继仍符合 no-final 条件；模型、提示词、账号和原物理游标均不改写。普通游标冲突、已发送后继、来源不明或缺少原输入不能套用此分支。

类目分支的本地校验要求原后继为 `failed/CHAT_SUPERSEDE_CURSOR_CHANGED/not_sent`、提交/占位/执行标记明确为 false、没有发送序列或发送时间线、无有效 claim/人工暂停、保留派生输入及双方 hash/绑定全部相符。仅此类目分支的 GET 在全部本地校验通过时返回 `bound_successor_resume_retryable:true`、`upstream_outcome:not_submitted`、`upstream_submission_started:false`；此标志不证明上游父节点当前可用。GET、普通 submit 和 recover 均不重排。

普通 no-final 分支保留原普通输入；其余未发送、领取、暂停、唯一后继和单次重排检查相同。该分支仅支持 admin 显式恢复，不新增 GET 的 `bound_successor_resume_retryable` 标志。真正发送前仍执行原 no-final 的两次上游分支检查，只临时使用核验得到的当前尾节点；若出现迟到答案、分叉、活动节点或两次观测不一致，则拒绝发送。HTTP 200 / queued 只表示受理，调用方仍须沿原已登记请求保存最终结果。

显式调用在原 SQLite 事务中最多重排一次，保留原 request/message ID、input/hash、唯一后继关系和失败快照。并发或重启后的同 ID 同参数调用只返回同一回执；恢复后再次失败不会获得第二次重排。资格不足返回 HTTP409 `CHAT_UNSENT_SUCCESSOR_NOT_RESUMABLE`，身份变化仍返回原冲突错误。

正常 runner 继续在初次读取和账号节拍后的发送边界检查原请求/父节点。除原 assistant 终态外，仅兼容已完成 user → 已完成 assistant code 调用 → 已完成 image tool 的唯一父链：调用 recipient 必须等于 tool author.name，tool 必须有合法 `image_asset_pointer` 且无子节点。任意普通 tool/null end_turn、活跃状态、缺失链条、兄弟分支、实际 current node 变化或旧请求出现均不能因此绕过检查。


#### 已发送后继节点缺失时，同一请求的一次性恢复

仅现有 admin/Content 调用方可显式调用
`POST /api/conversation-bindings/text-requests/{request_id}/resume-missing-successor`。
这适用于一个已经发送、仍无结果且上游找不到该请求节点的**既有后继**；它与上面的
`resume-unsent-successor` 不同，不能把原 `UNKNOWN` 改称为未发送，也不能再创建后继的后继。
普通同 ID `POST /api/conversation-bindings/text` 继续只返回原回执，不触发这个操作。

请求体只允许七个必填身份字段，不允许附带 messages、model、thinking_effort、product_work、
derived_input 或 continue_after_no_final。`client_request_id` 必须与 URL 中已有请求 ID 相同，
`supersedes_request_id` 是该请求已经保存的前继 ID，而非一个新对象。示例中的值必须来自原任务：

```json
{
  "client_request_id": "existing-successor-id",
  "supersedes_request_id": "existing-predecessor-id",
  "provider_binding_id": "original-binding",
  "provider_account_identity": "original-account",
  "client_conversation_id": "original-client-session",
  "conversation_id": "original-chat",
  "parent_message_id": "original-frozen-parent"
}
```

请求体父节点必须与原冻结输入的 `parent_message_id` 一致，调用方不能用当前最新节点替代。
既有 no-final 续接还保存了执行时选中的 `request_parent_message_id`，它可能不同于这个冻结根节点；
Provider 必须分别核对两者，不能将 `_submission_parent_message_id` 当作实际发送尾节点。
Provider 从自己的持久输入读取原提示词和模型，核对原 hash、
账户、绑定、会话和唯一前继关系。此路径要求缺失节点已按既有预算停止自动查询，且没有结果、
后继子请求、活动执行/读取领取、会话占用或工作恢复动作。资格不足或身份冲突返回 HTTP 409；
额外字段或缺少字段返回 HTTP 422，普通 API 使用者调用内部入口返回 HTTP 501。

受理仅在原回执内保存一次恢复尝试及其上游消息 ID，不新建 Provider 请求、不替换原持久输入。
原请求节点、原 404/UNKNOWN 和发送历史保留。恢复仍经既有 admission 的账号容量、节拍和冷却，
首次读取及最终发送边界都验证这个后继自己的旧 user 节点和预留的新 user 节点缺失。
普通后继要求父节点仍是无子分支的终态叶节点；原 no-final 续接则核对前继的原 user/code/tool
唯一未完成链，且尾节点仍与该后继原实际发送父节点一致。冻结输入中的 no-final 模式由 Provider
恢复，调用方不能在新请求体中切换模式。出现迟到最终结果、游标漂移、读取失败或占用冲突，不能绕过检查发送。

回执的 `missing_successor_resume` 包含 `attempt: 1`、`state`（`reserved`、`submitted`、`recovered`）
以及该尝试的 `request_message_id`。这是一次性恢复的进度，任务是否成功仍以回执 `status` 和已验证结果为准；
HTTP 200 或 `reserved` 不代表最终成功，前置校验拒绝后的失败也不能通过重复调用重新排队。
新尝试使用单独的有限结果查询计数和起点，旧计数保留在原回执历史中，账号读取节拍不重置。
查询预算结束后，普通 GET 不再触发上游读取；只有已有显式 `/recover` 契约允许的受控复查可以再读一次。
若最终发送前发现旧节点迟到，取消本次补发并保留原请求的 UNKNOWN，由同一 ID 继续读取原结果。
调用方保留同一 Provider 请求 ID，按原状态接口核对结果；丢失发送响应或进程重启后也不能创建新 ID
或请求第二次发送。这个显式操作仍是一次新的模型执行，存在上游迟到结果的残余重复风险；代码可用
不等于获准执行任意历史任务。真实调用前须核对原业务的具体恢复授权。

Provider 必须先部署此契约，消费者才可启用；收到旧版本 404 时不可回退为普通提交或新后继。
正常 Worker 的恢复分支可在原任务已有明确恢复授权，且原后继返回
`recovery_automatic_stopped: true`、`recovery_stop_reason: "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"`
时调用这个显式 POST；Provider 仍独立检查全部资格。该分支沿用原 child 的七字段和请求 ID，
重启后先读取同一回执；存在 `missing_successor_resume` 时跟踪该尝试，不能重新生成 child ID。
若本地已记为待受理，但进程在 POST 前退出，或 POST 响应丢失，读取仍是原停止状态且没有
`missing_successor_resume` 时，可按既有有界退避重发完全相同的七字段显式命令。即使首个 POST
仍在途，Provider 事务也只建立一次尝试；重复命令不等于第二次物理发送。本地待受理标记不能
当成已发送证据，缺失 Provider 标记也不能证明原 UNKNOWN 从未发送。
HTTP 409 保留具体原因并停止该恢复分支；GET 和普通同 ID POST 本身都不触发新发送。
接受过此尝试后，回退版本必须仍能识别其持久尝试和结果读取规则，不能删除标记或旧回执来回退。

### 429 分层

| 来源 | 证据与处理 |
| --- | --- |
| 公司入口 | 配套 Content API 返回 `company_transport` / `before_provider_acceptance`、传输请求ID和 Retry-After；该次完整受理尚未发生，按原 ID核对，不使账号 cooldown |
| Provider 本地容量 | body-reader 返回 `provider_capacity` / `before_acceptance`，原 Codex 本地保护标为 `provider_capacity` / `admission`；已完整受理的池满请求持久等待，不因池满丢失或更换上游账号 |
| ChatGPT 上游 | `upstream_chatgpt`，区分 `http_429` 与 HTTP200中的 `sse_rate_limit`，保存原任务关联、阶段、可得上游请求ID、Retry-After秒数和冷却时间。只作用于相应原账号节拍 |
| Codex 上游 | `upstream_codex`，区分 Responses HTTP/SSE，保存相同证据与原模型额度状态；沿原观察刷新周期与 Retry-After 退避，不借其他账号重发 UNKNOWN |

这些证据在原回执及安全日志中保留，不能从客户端见到“429”直接推导限额来源。HTTP200中的普通助手文字不被当作 SSE限流；上游未提供请求ID或Retry-After时保留缺失/回退冷却事实，不能伪造上游值。

### 4账号的分时观察与推荐运行范围

只读现场 `inv-b8wcdsg967`，时间2026-09-20 22:53:41Z：当时现役 `35a4def7`、digest `sha256:f380bb3160771f2d0a1c5c4c46ad40dc3c22fc2401f5a89a149f188b74f2ffb3`，早于另批PR42发布。4条原账号中2条为 Codex-only，2条为 Chat OAuth Pro；后两条22:50观察图片额度各999。配置为账号请求10秒、模型消息60秒、每号图片4、Codex服务器4、刷新5分钟，均未更改。

协调者追加只读 `inv-d8wepk0d21`（2026-09-21 00:12:27–33Z，现役Provider42）：两条原Codex-only账号没有 `provider_account_identity`，均有原稳定pool ref；其中第2条主额度allowed=true、used51%、pending/unknown为0。候选f1d585a曾因此跳过合法账号；本次沿原pool ref修正，隔离JSON账号、真实准入器和原生Codex执行器验证原账号可用、新账号自动接走原等待、跨worker轮换及重启原绑定。该只读证据不是新的模型发送样本，也不表示本候选已部署或生产动态容量已验证。

协调者原 `inv-d8waiv0pxh` 的21:50:50Z快照：Codex-only两条的Codex周窗分别用满100%、使用34%；两条Chat Pro的Codex观察也为周窗100%（其观察时间20:48）。这是旧观察，超过5分钟后不能当作当前可派发量；独立附加模型窗口0%不抵消Codex主周窗用满。该版本没有权威的每号持久占用字段，不能把缺失填0。

| 账号/模型/操作 | 输入规模与样本 | 推荐保留的运行范围 | 429来源证据 |
| --- | --- | --- | --- |
| 两条 Chat Pro / `gpt-image-2` / 生图 | 原历史收据235条（216成功、19错误），跨历史版本；当前导出仅1条发送节拍事件，缺模型/输入/当时并发，不能把两组拼成吞吐或成功率 | 每号0–1活跃模型轮次；未终结图片0–4且受真实额度约束。两号理论至多8图片生命周期位，不是8轮同时发送；HTTP间隔至少10秒，模型轮次至少60秒并服从更长cooldown | 当前容器有界1255行导出没有匹配限流事件；不证明历史或未来无429 |
| Chat文本/识别 / 实际目录模型 | 本次没有可按模型、输入规模、并发归属的成组样本 | 同号共享上述模型轮次与节拍，不能给文字和图片各算一套容量 | 当前导出不足以分别量化 |
| Codex / 明确选择的可用模型 / Responses | 本次只有授权/额度只读观察，没有新模型执行样本 | 每号0–1轮，服务总量受现有4及新鲜可用账号数共同限制；不建议提高原参数或推导固定安全发送间隔 | 三条历史额度受限不等于三次现场HTTP429；真实HTTP/SSE限流须查其原响应证据 |

唯一节拍样本的间距为10048.7秒、记录的最低间隔60秒，不能据它断言60秒已充分采样。以上是保留现有配置的保守运行边界，**按账号/模型/操作/输入规模测得的安全并发及发送间隔范围尚未建立**；没有证据支持扩大。正常业务发布后应从新增安全关联日志收集样本，再对一个参数做已授权的最小验证；不要故意撞429或批量压账号。4→5账号、16→20图片生命周期位仅为独立数据/假时钟回归，不是生产配置授权，也不套用正式OpenAI API RPM/TPM。

工程覆盖：持久满载等待、新账号/停用/恢复、可信来源公平、原会话与账号绑定、输入重启恢复、原子多进程竞争、过期领取防重发、UNKNOWN不重发、原结果下载恢复、三类认证入口共享占用及原生输出断线续读。真实多消费者共用、新账号线上自动唤醒、生产重启与推荐区间实测均待正式发布后的原授权验证；不以离线通过结案。

## 工作台程序密钥政策第二阶段

**2026-09-17：第二阶段已上线并获用户确认。** Provider PR18与Workbench PR948已发布；按用户明确决定，两把保留旧密钥允许Chat/Codex，另外三把旧密钥已撤销。原政策迁移已完成，后续发布不得重复迁移、恢复旧auth快照或启动policy-unaware版本；新增key按其实际政策执行。下文保留维护与恢复边界。

政策写入既有 auth_keys 记录，不新建账号池或密钥正本。政策为 `version:2`，`routes` 可选 `chat`、`codex` 或两端；不再有生图/识别/规划/编程子权限。版本1仅为未发布候选，不自动扩大转换；接口/工具技术就绪与密钥授权分开。内部 Workbench 管理接口保留管理员认证和服务端 owner 注入，普通程序密钥不能调用：

- `POST /api/workbench/ai/keys`：`name`、`routes`，原始密钥只返回一次。
- `PATCH /api/workbench/ai/keys/{id}/policy`：`routes`、`expected_revision`，仅当前 owner；旧无政策记录的初始版本为 0。冲突返回 409，非法端列表返回 422。
- `GET /api/workbench/ai/keys`：脱敏端级政策；不返回 hash、owner 或原始密钥。
- 既有撤销接口保持不变。每次认证读取当前存储；最后使用时间更新不能覆盖并发撤销或缩小用途。

JSON 使用同路径文件锁与原子替换；SQL 使用事务（SQLite 写锁、PostgreSQL advisory lock、MySQL 同连接 named lock）；Git 使用本地文件锁和非强推，远端竞争失败即报错。已有旧进程不会遵循新事务规则，因此不得滚动混跑新旧 auth_keys 写入者。

旧密钥核对文件只使用ID与允许端，不含原始密钥，不按名称猜测，也不再配置端内模型/操作例外。例如：

```json
[{"id":"<confirmed-existing-key-id>","routes":["chat"]}]
```

`python scripts/reconcile_program_keys.py --assignments <reviewed-file>` 默认只读核对；必须一次覆盖全部启用且无政策的普通密钥，集合变化即失败。`--apply` 才写入。不再使用历史文本用途例外；允许Chat即可使用该端已支持操作。缩小允许端仍允许读取原有且同 owner 的任务/文件/回执，不重新生成，撤销则禁止全部调用。旧直接cursor的归档也仅限admin/Content；普通客户端直接绑定会话提交尚不支持，返回技术501，不能凭别人的binding写入。旧 `GET /api/conversation-bindings/text` 的直接 cursor 没有持久调用方归属，仅保留现有 admin/Content 路径；原内部回执继续保留。第三阶段新增公共 `/api/chat-requests` 提交与 `/{request_id}` 查询、`/{request_id}/recover` 原结果读取，使用同一TextTaskService按key ID归属；客户端不提供账号或cursor，不能凭他人的cursor取得文本。只精确开放这些公网路由及无秘密 `/ai/integration.md`，不得公开管理路由或整个 `/ai/`。

公共 Chat 的 `GET /api/chat-requests/{id}` 和 `POST /api/chat-requests/{id}/recover` 可能返回 `status=failed`、`error_code=CHAT_RESPONSE_NOT_TEXT`：仅在原 user 的唯一已完成分支中确认图片工具产物、最终文字为空且无活动分支时成立。`result={"type":"non_text","artifact_type":"image","artifact_count":1}` 表示上游产物引用数量，不代表已经下载、图片质量通过或 Happy 图片任务成功。`recovery.reason=REQUEST_RESULT_NON_TEXT`、`upstream_outcome=completed`、`retryable=false`、`requires_new_conversation=false`；客户端停止自动恢复/重生成，保留原请求交由原消费者处理协议不符。同 ID 同输入仍只读原结果，不同输入冲突；换新 ID 也不是被授权的恢复方式。普通空文本、活动分支和无法归属继续沿现有 UNKNOWN 查询规则处理。

原图片引用与 conversation/request/tool/final 的对应关系保存在同一 `text_tasks.sqlite3`、同一 owner/request 回执的内部 `_non_text_result` 字段；普通与管理投影都不输出原资产地址。没有新增下载接口或复制任务正本。发布和回退继续保留整个原数据库，不能删掉这些原产物引用来重试。

正式切换遵循 Workbench 当前 `docs/runbooks/DEPLOYMENT_AND_ROLLBACK_P0_1.md`、唯一发布负责人及精确镜像 digest：先保存密钥存储与现役版本回退点，停止旧 Provider 写入者，使用已核对的完整映射迁移原记录，启动新 Provider 后发布兼容 BFF/页面，再独立读回。不得修改账号/任务正本或重建未变服务；生产预检还需验证镜像 Python 3.13 运行态。回退必须先停止新写入者，核对切换期间新增/修改/撤销的密钥，禁止盲目覆盖旧快照导致已撤销密钥复活。任何未知结果先读回，不重复迁移。

## 部署前准备

服务器需要安装：

- Docker
- Docker Compose v2
- Git

首次部署前建议确认：

```bash
docker version
docker compose version
git --version
```

项目核心持久化文件：

| 路径 | 作用 |
| --- | --- |
| `config.json` | 主配置、后台密钥、代理、图片、备份等配置 |
| `.env` | Docker compose 环境变量 |
| `data/` | 账号、日志、图片、任务记录等运行数据 |

升级和迁移时重点保留以上内容。

## 方式一：普通 Docker 部署

适合不需要 WARP / FlareSolverr 清障的场景。

```bash
git clone git@github.com:basketikun/chatgpt2api.git
cd chatgpt2api
```

设置 `config.json` 中的 `auth-key`，或在 `docker-compose.yml` 中配置：

```yaml
environment:
  - CHATGPT2API_AUTH_KEY=your_secret_key
```

启动：

```bash
docker compose up -d
```

访问：

```text
http://localhost:3000
```

API 基础地址：

```text
http://localhost:3000/v1
```

查看日志：

```bash
docker logs -f chatgpt2api
```

停止：

```bash
docker compose down
```

## 方式二：WARP / FlareSolverr 部署

适合上游请求经常遇到 Cloudflare 拦截的场景。该方式会启动：

- `warp-proxy`
- `privoxy`
- `flaresolverr`
- `init-config`
- `app`

复制环境变量模板：

```bash
cp .env.example .env
```

至少修改 `.env` 中的：

```text
CHATGPT2API_AUTH_KEY=your_secret_key_here
```

启动：

```bash
docker compose -f docker-compose.warp.yml up -d --build
```

访问：

```text
http://localhost:3000
```

FlareSolverr 相关配置可以在后台设置页的 `FlareSolverr` tab 中查看和测试。

查看容器状态：

```bash
docker compose -f docker-compose.warp.yml ps
```

查看日志：

```bash
docker logs -f chatgpt2api-warp
docker logs -f chatgpt2api-flaresolverr
```

停止：

```bash
docker compose -f docker-compose.warp.yml down
```

## 方式三：源码运行

适合本地开发或临时调试。

后端：

```bash
git clone git@github.com:basketikun/chatgpt2api.git
cd chatgpt2api
uv sync
uv run main.py
```

前端开发服务：

```bash
cd web
bun install
bun run dev
```

源码方式运行时，后端默认读取项目根目录的 `config.json` 和 `data/`。

## 存储后端

默认使用本地 JSON 文件：

```text
STORAGE_BACKEND=json
```

可选值：

| 值 | 说明 |
| --- | --- |
| `json` | 本地 JSON 文件，默认方式 |
| `sqlite` | 本地 SQLite，通常存放在 `data/accounts.db` |
| `postgres` | 外部 PostgreSQL |
| `git` | Git 私有仓库存储账号数据 |

PostgreSQL 示例：

```yaml
environment:
  - STORAGE_BACKEND=postgres
  - DATABASE_URL=postgresql://user:password@host:5432/dbname
```

SQLite 示例：

```yaml
environment:
  - STORAGE_BACKEND=sqlite
  - DATABASE_URL=sqlite:////app/data/accounts.db
```

## 升级前备份

升级前建议备份：

```bash
mkdir -p backups
tar -czf backups/chatgpt2api-$(date +%Y%m%d-%H%M%S).tgz config.json .env data
```

如果没有 `.env`，可以去掉：

```bash
tar -czf backups/chatgpt2api-$(date +%Y%m%d-%H%M%S).tgz config.json data
```

也可以在后台设置页配置 Cloudflare R2 备份，用于定时备份关键数据。

## 升级：普通 Docker 部署

进入项目目录：

```bash
cd chatgpt2api
```

备份：

```bash
mkdir -p backups
tar -czf backups/chatgpt2api-$(date +%Y%m%d-%H%M%S).tgz config.json .env data
```

拉取最新代码和镜像：

```bash
git pull
docker compose pull
docker compose up -d
```

查看状态：

```bash
docker compose ps
docker logs -f chatgpt2api
```

## 升级：WARP / FlareSolverr 部署

进入项目目录：

```bash
cd chatgpt2api
```

备份：

```bash
mkdir -p backups
tar -czf backups/chatgpt2api-$(date +%Y%m%d-%H%M%S).tgz config.json .env data
```

拉取最新代码并重新构建：

```bash
git pull
docker compose -f docker-compose.warp.yml up -d --build
```

查看状态：

```bash
docker compose -f docker-compose.warp.yml ps
docker logs -f chatgpt2api-warp
```

## 升级：源码运行

```bash
cd chatgpt2api
git pull
uv sync
```

如果需要重新构建前端静态产物：

```bash
cd web
bun install
bun run build
```

然后按你的进程管理方式重启后端服务。

## 回滚

如果升级后需要回滚代码：

```bash
git log --oneline -n 20
git checkout <旧版本commit>
```

普通 Docker 部署：

```bash
docker compose up -d
```

WARP / FlareSolverr 部署：

```bash
docker compose -f docker-compose.warp.yml up -d --build
```

如果需要恢复数据：

```bash
tar -xzf backups/你的备份文件.tgz
```

恢复数据前建议先停止容器，避免运行中写入覆盖：

```bash
docker compose down
```

或：

```bash
docker compose -f docker-compose.warp.yml down
```

## 常用维护命令

查看容器：

```bash
docker compose ps
```

查看主服务日志：

```bash
docker logs -f chatgpt2api
```

查看 WARP 部署主服务日志：

```bash
docker logs -f chatgpt2api-warp
```

重启普通部署：

```bash
docker compose restart
```

重启 WARP 部署：

```bash
docker compose -f docker-compose.warp.yml restart
```

清理未使用镜像：

```bash
docker image prune
```

不要直接删除 `data/`、`config.json`、`.env`，除非已经确认有可用备份。
