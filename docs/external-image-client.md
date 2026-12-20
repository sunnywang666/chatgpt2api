# Persistent image-task client

## 中文接入要点

第二阶段双端权限已于2026-09-17部署并由用户确认。图片/文字程序勾选「允许 Chat」，需要 Codex 时可另勾选「允许 Codex」；同端操作没有用途子权限。修改允许端不删除原回执；撤销后认证失效。发布时两把保留旧key均双端，三把旧key保持撤销，新创建密钥以其当前政策为准。

首选入口是工作台「ChatGPT / Codex → 密钥与 CLI → 复制给AI配置」。复制说明不包含真实密钥，交给负责目标应用的AI；密钥通过本地私密环境配置另行提供。公开同源合同位于 https://app.hugsweetglobal.com/ai/integration.md ，不需要网站后台登录。下文为已有Python客户端的备用操作说明。第三阶段公共Chat增量的真实部署/接入证据单列，不以第二阶段发布推断第三阶段已经验收。

- `SERVER_ROOT` 是服务根（`https://app.hugsweetglobal.com/ai`）；兼容 API Base URL 另加 `/v1`。持久任务不能拼成 `/v1/api/...`。
- 在工作台“AI 服务连接”中创建普通调用密钥，仅通过私有渠道交付，填入本地权限为 `600` 的环境文件。它没有账号池管理员能力；撤销后原密钥立即失效。
- 用下面的 `submit` 保存原任务号，再用 `status` 查询、`download` 保存图片。编辑时加 `--image 本地图片`，可传多张参考图。
- 进程退出、网络超时或结果未知后，继续使用原状态文件和任务号。客户端不会自动换号或重新生成。
- 可靠共用候选完整受理后先持久保存实际输入；池满返回原 `queued` 回执，新增/恢复账号后服务自动派发，服务重启也不要求重提。`waiting` 描述当前原因。部署前后的行为以实际版本为准，见[部署说明](deployment.md#可靠共用与动态容量候选2026-09-20)。
- 公司账号界面由有权限的成员管理公司统一账号，普通调用者通过自己的程序 Key 使用，显示上游观测值与更新时间；未知、真实零、读取失败和调用后待刷新分开。没有内部预算或张数分配。
- 同源工作台界面无需 CORS。跨域浏览器调用默认关闭；管理员需将明确来源写入 `CHATGPT2API_CORS_ORIGINS`（逗号分隔）或配置 `cors_origins`，不开放凭据通配来源。普通后台 HTTP 程序不受 CORS 影响。
- 本接入包不等于小乐的程序已接通。她的调用位置确定后，才能核对 SDK、DSH 或其它调用方式的最小适配。

`examples/image_client.py` is a dependency-free Python client for an external caller that needs a durable image-task receipt. It uses only the Python standard library. Its local state contains no bearer token, prompt text, or image bytes.

This is an engineering client for the persistent task API. The existing public service root is `https://app.hugsweetglobal.com/ai`. Local fixture tests do not establish a reachable endpoint, a usable provider account, or a successful external image generation.

## 暂停某个原请求的结果查询（候选能力）

对文字调用 `POST /api/chat-requests/{request_id}/recovery-control`，对图片调用
`POST /api/image-tasks/{client_task_id}/recovery-control`，请求体是
`{"state":"paused"}` 或 `{"state":"active"}`。既有内部文字调用者使用
`/api/conversation-bindings/text-requests/{request_id}/recovery-control`，仍按原认证身份归属。
公司入口沿现有公司会话转发同一操作，不需要员工提供 Key。

临时暂停后需要安全恢复的调用者，应保存控制响应中的 `recovery_control.version`。
例如暂停响应版本为 `1`，恢复时发送 `{"state":"active","expected_version":1}`。
服务在同一事务内核对版本并写入；期间若有人再次操作（包括再次暂停），返回
`409 RECOVERY_CONTROL_CONFLICT` 及当前控制状态，不写入，也不唤醒读取。
发生冲突应保留当前状态，不能换成不带条件的请求强行恢复。
旧的只带 `state` 的调用仍可用，但不能用于保证只撤销自己那次临时暂停。
尚无控制版本的旧回执按版本 `0` 处理；每个成功控制请求都会递增版本，普通结果保存不会递增。
`expected_version` 必须省略或传非负整数，不能传 `null`、字符串或布尔值。

独立客户端复用原状态文件：

```sh
python3 examples/image_client.py --env-file .image-client.env chat-recovery-pause --state ./my-chat-request.json
python3 examples/image_client.py --env-file .image-client.env chat-recovery-resume --state ./my-chat-request.json
python3 examples/image_client.py --env-file .image-client.env recovery-pause --state ./my-image-task.json
python3 examples/image_client.py --env-file .image-client.env recovery-resume --state ./my-image-task.json
```

- `recovery_control.state=paused` 停止后续自动读取；普通查询和原结果 recover 也不会暗中绕过。
  文字公开回执位于 `recovery.control`，图片及内部文字回执位于 `recovery_control`。
- `pausing` / `in_flight=true` 表示已有本地操作仍在途，不能宣称它已经取消。它可结束并保存原结果，
  后续读取不会再启动。当前已开始的有界读取可能包含多次上游 HTTP；暂停不是中途断网。
- 状态持久化、重复操作保持相同状态（控制版本仍递增）。恢复不发送模型请求、不清空原输入/结果/错误/UNKNOWN、不绕过
  `Retry-After` 和已有退避，也不解除工作流暂停或其他停止标记。
  请求恢复到 active 时，若仍有内部停止标记，返回 `state=stopped, operator_stopped=true`，客户端明确报未恢复。
  请求暂停时，`paused/pausing` 表示本次暂停意图，`operator_stopped=true` 同时说明还存在另一个停止范围。
- 未获严格释放证明的 UNKNOWN 继续占用账号，同会话顺序和商品归属始终保留。已由原结果观测或有界读取失败证明释放的本地账号额度，不因暂停查询重新占用；暂停本身不是释放证据，也不缩短原进展保护期限。在途读取发现真实进展时仍重新保护容量。关联自动纠正的未发送子请求不能在暂停后越过发送边界。
  该控制不是取消一般排队生成的接口，不会把未知结果改写成失败或成功。
- 不提供“清空这些 UNKNOWN”的删除接口。删除本地记录不能终止上游，也会失去原结果读回、
  账号会话归属和顺序证据；普通历史保留策略不得删掉暂停中的请求。这里只管理结果查询，
  不自动隐藏待处理项、不宣称上游已停止。

此能力须在匹配候选部署后才线上生效；本地与受控 HTTP 验证不是生产已应用。

## Server requirements

Set `SERVER_ROOT` to the service root used by the external caller. The root may include an ingress prefix, but it must not end in `/v1`. The example environment contains the existing `/ai` service root and no credential. Do not reuse an OpenAI SDK `OPENAI_BASE_URL` value ending in `/v1`: doing so would incorrectly produce `/v1/api/...` paths.

The example environment file contains no credential:

```sh
cp examples/image-client.env.example .image-client.env
chmod 600 .image-client.env
# Edit .image-client.env locally.
```

The server must expose these authenticated routes under `SERVER_ROOT`:

| Purpose | Method and path |
| --- | --- |
| Discover the current model catalog | `GET /v1/models` |
| Submit one persistent generation | `POST /api/image-tasks/generations` |
| Submit one persistent edit | `POST /api/image-tasks/edits` |
| Read original receipts by caller ID | `GET /api/image-tasks?ids={client_task_id}` |
| Continue polling an eligible original receipt | `POST /api/image-tasks/{client_task_id}/resume-poll` |
| Download one receipt-owned result | `GET /api/image-tasks/{client_task_id}/images/{index}` |

### Trusted continuation after a refused image and later manual turns

The existing admin/Content identity can read
`GET /api/image-tasks/{client_task_id}/continuation-cursor` with four required
query parameters: `provider_binding_id`, `provider_account_identity`,
`client_conversation_id`, and `conversation_id`. All must match that identity's
original durable image receipt. Other owners, ordinary program Keys, and company
ingress do not gain access to this internal cursor API.

This is a read-only context proof for an original terminal
`content_policy_violation` with a freshly verified third-party-similarity refusal
and no output assets. The current branch must contain that exact original user
message, have a complete unambiguous parent chain, and end in a completed
assistant final. Later manual turns may supply context, including images, but
are never adopted as the original task's output. Local in-flight work or active
upstream tasks prevent a proof. Unknown, archived, generic-policy and incomplete
branches remain unavailable; this call does not recover, generate, restore or
archive anything, or update the original receipt.

Success returns `source_task_id`, `source_request_message_id`, the four query
anchors, `original_terminal_message_id`, `parent_message_id` (the current completed
tail), `failure_reason: "third_party_similarity"`, and numeric `observed_at`
(Unix UTC seconds, e.g. `1791396000.125`). No conversation content is returned.
The ordinary image-task GET does not expose `request_message_id`; do not confuse
its `image_session_parent_id` with this proof's `source_request_message_id`.

A separately authorized new text request may use this cursor in the same chat.
The normal bound-text send still freshly requires `current_node == parent_message_id`;
a changed tail rejects the send. The proof is not permission to retry the refused
image. Missing ownership returns 404; identity mismatch, unavailable context or
in-flight work return 409 (`IMAGE_CONTINUATION_IDENTITY_MISMATCH`,
`IMAGE_CONTINUATION_UNAVAILABLE`, `IMAGE_CONTINUATION_BUSY`). Read failures return
503; upstream 429 preserves `Retry-After`. Existing `failure_continuation` keeps
its stricter original-turn-only semantics.
| Synchronous-compatible generation | `POST /v1/images/generations` |
| Synchronous-compatible edit | `POST /v1/images/edits` |

Every request uses `Authorization: Bearer $CHATGPT2API_BEARER_TOKEN` and the fixed public-service marker `X-Workbench-Image-Client: 1`. The list endpoint must return only receipts owned by that ordinary bearer identity and must account for each requested ID in either `items` or `missing_ids`. The download endpoint must enforce the same ownership from the original receipt and return image bytes. The client constructs this authenticated receipt route itself; it does not follow a raw `/images/...` URL or a storage/container URL from task data.

The client depends on two details that older server baselines may not provide:

- immutable input drift for an existing `client_task_id` must surface as HTTP 409;
- the authenticated receipt-owned `GET /api/image-tasks/{client_task_id}/images/{index}` route must exist.

The public external image service accepts only `gpt-image-2`, one output per task (`n=1`), and `b64_json` for synchronous-compatible calls. Codex image routing and Codex recovery are internal capabilities and are not exposed here. The external interface does not accept caller-supplied provider bindings, account identities, or conversation IDs. Provider accounts, raw image storage, files, admin routes, and account/key management remain outside the public `/ai` surface.

For this Chat image route, `size` and `quality` are instructions added to the upstream prompt, not structured controls that guarantee exact output pixels or a quality tier. The caller must inspect the saved image's actual dimensions; a `1024x1024` request can return a different square size. Leaving them unset / `auto` uses the existing upstream defaults. Exact pixel sizing is not a supported capability of this route.

The service can bind a conversation to any authorized Chat account, including Free, with fresh positive image generation capacity. If the request also specifies a text model, that account must support it. An account with remaining images can still be busy or rate-limited. When no image resource is available, the pool may still have quota.

The synchronous-compatible routes use the same persistent receipt machinery as `/api/image-tasks`. Supply a stable `client_task_id` on every synchronous request. A completed request returns HTTP 200 with `b64_json` data and the original task ID. Queued/running requests or requests awaiting authoritative recovery return HTTP 202 with that same ID. With durable admission enabled, accepted requests wait durably for account capacity; an older retained resource-admission failure may still return HTTP 429, and other known terminal failures return HTTP 502. Transport/body-reader 429 before acceptance is distinct from upstream 429: inspect `rate_limit.layer`, phase, request ID and Retry-After. Never create a new ID automatically after timeout or non-200. Poll original receipts; generated-but-undownloaded results resume downloads only.

## Commands

The client reads the env file only when `--env-file` is supplied. Global options precede the command.

Read the service model catalog before submitting. For image output select `gpt-image-2`; text-capable entries have `capabilities` including `text` and `image_input`. A row may also include `accounts` capability observations with opaque `account_ref` values plus state, reason, and capabilities. Those observations do not promise an immediately available slot or upstream quota; admission is decided when a request is submitted:

A successful account observation remains capability evidence if a later refresh fails or the account becomes limited. Its account row then reports `observed_at` and `observation_state` (`observed`, `read_failed`, `stale`, or `unknown`) with the existing reason such as `read_failed`, `stale`, or `limited`; it is not selected for a new send until refreshed successfully. When other known text models remain, the directory returns them with `model_catalog: {"state":"partial"}`. A request for a model absent from an incomplete paid catalog returns retryable `503 MODEL_DISCOVERY_UNAVAILABLE`, rather than claiming permanent unsupported. Catalog reads use a bounded shared worker set and timeout budget, so a slow account is retained as non-routable evidence and retried without serially blocking the directory. Successful accounts retain their own 300-second cache while failed accounts and anonymous discovery retry independently; credential or account-state changes invalidate executable reuse. Anonymous model discovery preserves numeric and HTTP-date Retry-After on 429, and authenticated reads retain the existing account pacing cooldown.

`gpt-image-2` is the Provider image-generation alias, not proof that upstream `/models` returned that exact name. Its account rows come from saved `limits_progress.image_gen` observations. Zero remaining quota, a later read failure, or staleness retains capability history but does not claim current dispatch capacity; absent or invalid observations are not inferred from subscription type or account presence. Image generation admission and send-time quota checks remain separate from this directory projection.

```sh
python3 examples/image_client.py --env-file .image-client.env models
```

Submit a generation. `--model gpt-image-2` is required. The durable client generates and saves a caller-owned task ID before the first POST when `--client-task-id` is omitted:

```sh
python3 examples/image_client.py --env-file .image-client.env submit \
  --state ./my-image-task.json \
  --prompt 'A concise description of the requested image' \
  --model gpt-image-2
```

Add one or more local `--image` arguments to submit an edit as multipart form data. The server accepts at most 16 input images, at most 50 MiB per image, and at most 100 MiB combined:

```sh
python3 examples/image_client.py --env-file .image-client.env submit \
  --state ./my-edit-task.json \
  --prompt 'Apply the requested edit' \
  --model gpt-image-2 \
  --image ./input-front.png \
  --image ./input-detail.jpg
```

Before either submit request is sent, the client atomically stores the `client_task_id`, a canonical input fingerprint, content hashes and sizes for local images, and lifecycle phase. It does not store the prompt itself. Re-running `submit` with the same state and identical inputs performs a status query; it does not POST again. Reusing that state or task ID with different input fails locally. To intentionally create another image, use a different state file and task ID.

A caller-supplied task ID must contain 1 to 200 ASCII characters chosen from letters, digits, `_`, `.`, `:`, and `-`. The client validates the same contract before writing state or making a request.

Query the original receipt without changing upstream polling:

```sh
python3 examples/image_client.py --env-file .image-client.env status \
  --state ./my-image-task.json
```

An explicit original ID can be used when no state file is present:

```sh
python3 examples/image_client.py --env-file .image-client.env status \
  --state ./absent-state.json \
  --task-id ORIGINAL_CLIENT_TASK_ID
```

`status` is a read-only receipt lookup. It does not ask the provider to keep polling. `resume` is a POST that tells the server to continue polling the already submitted receipt. It does not submit a new generation and is valid only when the server has retained an eligible original unknown-outcome conversation boundary:

```sh
python3 examples/image_client.py --env-file .image-client.env resume \
  --state ./my-image-task.json \
  --extra-timeout-secs 30
```

Download result index zero after the receipt reaches `success`:

```sh
python3 examples/image_client.py --env-file .image-client.env download \
  --state ./my-image-task.json \
  --index 0 \
  --output ./result.png
```

The client refuses to overwrite an existing output, rejects missing or non-file image inputs, caps each local input image at 50 MiB, caps a downloaded result at 100 MiB, and refuses redirects that change origin so that the bearer credential cannot be forwarded to another host. The server additionally enforces the 16-image and 100 MiB combined edit limits described above.

Download completed images promptly. The existing server image-retention policy still applies to stored files; the external task receipt remains to prevent the same ID from generating again after file expiry. An expired result may therefore return 404 without creating a replacement image.

## Failures and recovery

The client prints JSON to stdout on success and a JSON error to stderr on failure. Common server responses are:

- `400`: malformed input or a resume request that is not valid for the receipt;
- `401`: missing, invalid, or expired bearer credential;
- `403`: the ordinary identity is authenticated but not permitted to perform the operation;
- `409`: the caller reused a durable task ID with different immutable input;
- `429`: classify the source before acting: company transport protection (`company_transport`), Provider technical protection (`provider_capacity`), or real upstream ChatGPT/Codex rate limits (`upstream_chatgpt` / `upstream_codex`). Retain the original request ID, `rate_limit` origin/phase/request IDs and Retry-After/cooldown evidence. A busy company entrance must not cool down a ChatGPT account; an upstream limit does not authorize resubmitting an UNKNOWN request on another account;
- `5xx`: the server or its upstream path failed.

An HTTP response is recorded in the local state. A timeout, disconnect, invalid response, or interruption after the state was prepared has an unknown submission outcome. The client never converts that uncertainty into a new ID and never silently retries the submit POST. Restart with the same state and run `status`, or run the identical `submit` command, which performs the same status lookup. If the server reports that the original ID is missing, the client stops; deciding to create a different task requires an explicit new state file and ID.

Do not put the bearer token in command arguments, task state, logs, screenshots, or source control. Keep the filled env file private.

For the authorized joint observation window, the existing `scripts/audit_pacing_log.py` reads a bounded local log export from stdin. Current clock events retain an opaque original-request reference, model, operation, persisted input size, send sequence, layer/phase and rate-limit evidence in the report; old missing fields stay unknown. Upstream header IDs are hashed, and `coverage.omitted_samples` discloses any sample truncation. This script makes no network calls. A message-start event occurs before final send guards and is not proof of a completed upstream send. Correlate it with the original receipt/result and an observed pool snapshot: current clock logs alone do not record concurrent occupancy or trusted source, and cannot establish a safe concurrency or interval.

Conversation-result GET limits and generation POST limits are separate observations: a `conversation_read` 429 does not establish a generation-slot ceiling. Administrators can set `account_conversation_read_interval_secs` through the existing settings API (0–300 seconds; default 0 adds no extra floor). This persistent, per-account conversation GET interval is additional to the existing HTTP interval and cooldown. Waiting for it releases the send-edge lock, so it does not hold up an otherwise-ready generation POST or reduce configured work slots. Generation message pacing, send-time original-conversation preflight, and shared 429 cooldown remain in force; this setting never bypasses Retry-After. A valid upstream `Retry-After` sets the deadline for that 429, measured from receipt of the response. An explicit zero or elapsed HTTP date adds zero seconds. A missing or malformed delay uses the local fallback. An independently active longer deadline still applies. The effective setting is returned by GET `/api/settings`. Verify each endpoint's actual attempts and recovery separately, rather than treating a larger interval or configured slot count as a proven safe upstream limit.

Independent conversation GET responses may overlap after their local transport-call start intervals are reserved. Receiving a response no longer retains the account clock lock; same-conversation ownership and submission preflight checks still apply. Completion reloads the persisted clock before recording any 429, so a late successful read cannot erase another read's cooldown. The synchronous caller joins its timeout-limited read and reconciles the clock even if its send budget has elapsed; that final lock/persistence wait is not an additional upstream request. Timing logs measure local transport-call entry/return, not upstream receipt or model computation time. A configured interval (including 60 seconds) is not a measured upstream minimum.

Automatic work archive/restore observes that same read schedule before claiming work. Each conversation HTTP step checks and renews the existing work version/claim, and checks again after pacing before sending. A step has a 240-second pacing-and-transport budget inside the renewed 300-second claim. An expired or replaced worker cannot continue its PATCH; an unfinished readback retains the original archive intent for later confirmation. A late response still cannot overwrite a newer work version or claim. This does not provide an atomic transaction with the upstream service or change the original conversation identity.


Codex coding is a separate route (`/ai/codex/v1`) documented in [the Codex CLI package](codex-client.md). It does not replace these image-task endpoints or change their supported image model. Its deployment and real CLI acceptance are tracked separately.

## 公共Chat文字与图片理解（第三阶段增量）

同一个现有客户端增加 `chat-submit`、`chat-status`、`chat-recover`，不需要另装SDK。模型从 `models` 的实时目录选择具有text能力的ID；不能用图片模型或未经公布的auto别名。请求与错误完整合同以页面复制文本和公开 `/ai/integration.md` 为准。

```sh
python3 examples/image_client.py --env-file .image-client.env chat-submit \
  --state ./my-chat-request.json --model DISCOVERED_TEXT_MODEL \
  --prompt '仅描述这张商品图能确认的事实，看不清的留空。' --image ./input.png
python3 examples/image_client.py --env-file .image-client.env chat-status --state ./my-chat-request.json
# 只向上游读取原请求结果，不重发生成：
python3 examples/image_client.py --env-file .image-client.env chat-recover --state ./my-chat-request.json
```

纯文字省略 `--image`。本地图片转为data URL字节，不把路径传给服务器。提交前原子保存request_id及输入指纹，状态文件不存密钥、提示词或图片字节；相同输入再次执行只查询，漂移在本地拒绝。收到202、断线或超时后退出再运行status，绝不新开ID自动重试。404表示未在当前身份找到原回执，需要调查，不证明可以重发。

完整受理后的原请求及实际输入由服务器持久保存。满载时返回202并以原ID等待；新增符合条件的账号、账号恢复或原占用释放后自动派发，不要求客户端换Key、重启或重提。服务重启后尚未发送的请求沿持久输入继续，已发送/UNKNOWN仍绑定原账号查结果。等待不再受旧32个内存任务上限拒绝。请求体读取仍有2个并行读取及执行输入256MiB等技术保护，和账号额度、会话数量分开；429 `CHAT_BODY_READER_CAPACITY_EXCEEDED` 属于受理前读取繁忙。旧版 `failed` / `TEXT_TASK_CAPACITY_EXCEEDED` / `recovery.upstream_outcome=not_sent` 回执才允许退避后原ID原输入再次POST。示例客户端保持查询优先，不自动执行这个重试，也不能删除状态文件换ID绕过保护。`waiting.next_check_at`、`recovery.next_at`是退避证据，不是客户端重新提交指令。

原生持久 Chat 文字请求的本地执行等待有界：受理至少15分钟、此后至少3次符合条件的原结果查询仍无法取得结果，且没有活跃执行或恢复领取时，可返回 `failed` / `RESULT_UNRECOVERABLE`，释放给其他独立会话的执行位置。`recovery.upstream_outcome=unknown` 仍表示上游结果尚未确认，不能按“未发送”处理；`recovery.retryable` 仅用于原ID结果查询，不授权再提交模型。保留原请求编号与输入，迟到的准确结果可更新为成功；同会话下一轮仍需原结果确认。网络超时、授权失败、429或查询次数不足不会单独触发此处置。此规则不代表图片/兼容转发/Codex具有相同超时策略。

原生 Chat 对话已发送、SSE 建立前明确返回 HTTP 404 且结构化原因恰为 `Model not found` 时，原回执会明确返回 `failed` / `MODEL_NOT_FOUND` 和上游 `rejected`；错误详情及发送记录保留，不继续无效结果查询。调用方应展示该原因，不能当作未发送或自动换模型重提。失败响应若有格式有效的 `X-Request-Id`/`OpenAI-Request-Id` 或 `CF-Ray`，`execution.upstream_response_ids` 可选提供净化后的 `request_id`、`cf_ray`；缺失、冲突、格式不合法和历史回执不补填，成功后隐藏。这个判断不适用于普通 404、查询失败或网络超时。

Chat成功状态是 `succeeded` 且有content；图片任务成功状态仍为 `success`，不要混用。只有实际取得的上游usage才可报告，当前未返回usage时应显示未知。现有公共Chat不提供工具执行或结构化输出保证；应用自行校验模型文本，不把JSON解析失败包装为成功。


### 连续工作会话（sequential-v1 增量）

原生 Chat 文字的每个公共回执带脱敏 `execution`。`send_state=not_sent` 需要明确未发送证据，`attempted` 只证明进入发送边界，`response_received` 只证明收到 HTTP 响应头；均不能单独证明生成成功。`sent_at`、`response_received_at`、`local_finished_at` 分别记录发送、响应、本地执行结束。`first_stream_event_at` 是首个流事件，不是思考或首个文字 token；旧回执缺发送证据时返回 `unknown`。不要将 `running` 一律展示为“正在生成”。 `stream_end`区分done（收到SSE结束标记）、eof、hard_timeout、transport_error与consumer_closed；`stream_ended_at`、`sse_data_count`、`sse_parse_errors`及`sse_error_event`只保存结构诊断，不包含原始正文或错误内容。出现流错误时，`sse_error_category`只按结构化`type/code`的固定白名单返回`rate_limit/quota/auth/upstream/unknown`，不根据错误文案猜测；历史缺失字段保持缺失。此分类不等于HTTP状态429，也不证明额度归零或远端取消，不改变发送与冷却策略。done和HTTP 200都不证明生成完成：兼容流也要读回原分支的最终文本。缺尾文本仅从核验的原结果补回，空结果保持UNKNOWN；已发文本与最终结果冲突时保留旧流，原ID恢复读取生成新的完整结果文件，不再发送模型请求。历史回执缺诊断字段不补猜。 原分支仍未确认、但同一明确当前链已存在后续用户轮次及完成回答时，recovery.reason=REQUEST_CONVERSATION_ADVANCED：显示“原请求无最终结果，会话已被外部继续”，结束原请求前台等待。后续回答不归原ID，不覆盖原输入/游标，不证明原请求已取消，不回退到旧位置；若满足下文的空回复自动重试条件，沿最新已完成位置追加原输入，保留人工后继及原UNKNOWN证据。

`observation_started_at` 是首次有效原结果观察，`last_checked_at` 是最近有效观察，`last_progress_at` 仅在同一原请求的有效消息结构、状态或文本长度发生变化时出现。原分支的已知 `code`、`execution_output`、`thoughts`、`reasoning_recap` 封装也可观测，只保留类型、长度和条目计数，不持久化或公开正文；未知／媒体封装不计为有效空结果。上游 `update_time` 单独变化、无关分支变化、网络／429／授权失败不算进展。

本地等待与自动查询分别结束。对有有效原分支观测的 `REQUEST_RESULT_INCOMPLETE`，首次观察起的 15 分钟本地等待窗口结束后，持久化 `wait_state=ended / wait_ended_at`；只有已发送、发送器退出、原身份和领取条件等完整容量证明成立，才释放账号执行位置。后续有效进展不重新占据这个已释放位置，也不放行同一物理会话的后续发送。实际位置与会话保护以回执 `resources.account_turn/conversation` 为准。

如果同一原结果随后满足至少 15 分钟无可验证变化、至少 3 次有效无变化读取，并且没有活跃发送／恢复领取、completion 接管、通用 work 生命周期或暂停／停止控制，账号池还会结束自动查询。原回执保持 `status=unknown`、`upstream_outcome=unknown`、`recovery_reason=REQUEST_RESULT_INCOMPLETE`，返回 `recovery_automatic_stopped=true`、`recovery_stop_reason=ORIGINAL_RESULT_INCOMPLETE`；公共 Chat 回执对应 `recovery.automatic_stopped/stop_reason`，`execution.attempt_state=ended`。`recovery_control.state=stopped` 且 `operator_stopped=false` 表示预算停止，不是用户操作。没有最终正文并不证明空回答或上游已经结束，不能改判为 `ORIGINAL_RESULT_NO_FINAL` 或据此自动重发。

客户端读到 `wait_state=ended` 应停止本次前台等待；读到自动停止标记后，不再反复编排自动核查。保存原 ID、输入和最后回执，显示“原结果长期无进展，自动查询已停止；结果仍未确认”。普通读取与重启保留停止记录；现有显式原请求 `/recover` 仍可进行一次受领取、节拍和冷却约束的原结果读取，并采用身份匹配的迟到最终答案。读取失败或结果仍不完整时不会重新开启自动查询。显式读取证明原终态或已完成后继分支后，移除旧的不完整停止标记，由原有终态、容量及关闭规则重新核验；后继答案仍不归原请求。停止记录不等于归档、完成商品或获得新请求发送许可；其他既有显式接续操作仍独立检查全部资格及授权。这是接口合同，不是生产或业务验收结论。

持续推进的应用可在现有 `/api/chat-requests` 请求中提供 `client_conversation_id`；这是调用者的工作会话引用，不是上游 ChatGPT conversation ID。每轮使用不同的 `client_request_id`，除首轮外传 `previous_request_id` 指向已受理的同会话原请求。每次只提供新增输入/工具结果与必要附件，不把全部旧历史再次追加。服务在原 owner 范围和原 SQLite 插入事务中核对前序、唯一后继，并沿前轮实际账号、上游会话和已证明最终回答承接；不允许客户端传管理绑定或原始上游游标。

回执增加 `conversation={protocol:"sequential-v1",client_conversation_id,previous_request_id}`，不暴露池账号/上游ID。前序为queued/running时可以预受理后轮，后轮持久排队，直到前序succeeded并核验原承接位置才实际发送；前序unknown/failed返回409 `CHAT_PREVIOUS_REQUEST_PENDING`。漏前序、跨会话或已有后继返回明确409；这些拒绝不代表新请求已受理。依赖前轮结果才能构造输入的步骤须先等结果，不能用占位输入提前提交。重复同ID同输入仍返回原回执，即使会话已推进到更后面；旧不带此字段的请求保持原哈希及单次调用方式。

唯一例外是原请求已发送且原账号读回确认最终轮次 `end_turn=true`、文字为空：原回执继续为 `unknown`，并显示 `terminal_empty={verified:true,original_request_id,observed_at,same_conversation_continuation:true}`。应用若确需纠正协议，可用**新的** `client_request_id`、相同 `client_conversation_id`、指向该原请求的 `previous_request_id`、新的纠正说明作为末尾 user 消息，并显式传 `continue_after_terminal_empty:true`。服务原子限制该前序只有一个后继，绑定原账号、原上游会话与空回答的最终节点，发送前重新读取原结果；证据不符、读取失败或会话位置已变时不发送纠正轮次。此字段不表示原业务请求失败或可重发，也不允许绕过其他 `unknown`。普通 CLI 接受succeeded/queued/running前序，不会自动把UNKNOWN变成纠正轮次。

若这条**纠正请求本身**已受理，却在发送前以 `failed`／`CHAT_TERMINAL_EMPTY_UNVERIFIED`／`recovery.upstream_outcome=not_sent` 结束，升级或普通状态读取不会自动重发。核实原 ID、未发送时间线和持久输入后，可显式 `POST /api/chat-requests/{纠正请求ID}/recover`，请求体为 `{"resume_unsent_correction":true}`。服务仅在同一调用身份、原输入哈希、原账号/会话/消息位置和新鲜空终态证明都通过时，将**同一请求 ID** 原子放回原等待队列；派发前仍再次读取原结果。证据变化、输入缺失或曾开始发送均拒绝，不创建新 ID，也不修改原 `unknown`。默认 `{}` 的 recover 仅查询原结果，不重新发送模型请求；客户端不得自动给所有 failed/UNKNOWN 请求加此标志。

公共客户端现支持 `--session-id` 和 `--previous-request-id`，用于从新会话开始的连续工作，不自动承接缺少sequential-v1回执的旧请求。每轮使用独立的 `--state` 文件，输入已知时可在上一轮queued/running期间提交后轮；依赖其输出时先等到succeeded再构造输入。客户端在新POST前读取前序并核对协议、会话和可受理状态，服务端最终原子核对唯一后继。下面三轮不依赖Happy或DSH；示例ID须替换为实际工作持久保存的ID，模型须从实时目录选择。先运行第一轮：

```sh
python3 examples/image_client.py --env-file .image-client.env chat-submit \
  --state ./work-1.json --request-id work-example-1 --session-id work-example \
  --model DISCOVERED_TEXT_MODEL --prompt '先给出商品文案的事实核对步骤。'
python3 examples/image_client.py --env-file .image-client.env chat-status --state ./work-1.json
```

第一轮成功后，只提供新增事实：

```sh
python3 examples/image_client.py --env-file .image-client.env chat-submit \
  --state ./work-2.json --request-id work-example-2 --session-id work-example \
  --previous-request-id work-example-1 --model DISCOVERED_TEXT_MODEL \
  --prompt '已核实商品为蓝色发夹，包装内2个，请继续核对。'
python3 examples/image_client.py --env-file .image-client.env chat-status --state ./work-2.json
```

第二轮成功后，沿同一会话继续：

```sh
python3 examples/image_client.py --env-file .image-client.env chat-submit \
  --state ./work-3.json --request-id work-example-3 --session-id work-example \
  --previous-request-id work-example-2 --model DISCOVERED_TEXT_MODEL \
  --prompt '请按已核实事实给出一句中文描述，不增加未证实属性。'
python3 examples/image_client.py --env-file .image-client.env chat-status --state ./work-3.json
```

收到202、断线或进程退出后，以该轮原状态文件运行 `chat-status`；需要有界读取上游时运行 `chat-recover`。相同 `chat-submit` 重入也只查该轮原ID，不重发。`unknown`、`failed`、会话或协议不符时不能提交后轮；服务器拒绝字段或回执不确认sequential-v1时也不能去掉会话字段重试。客户端保存会话/前序身份且将其纳入原输入指纹，恢复时核对原回执，不把最新一轮结果当旧轮结果。保存状态文件不是保存全部输入；应用仍应保留原提示词/附件，服务器正式受理后的恢复依赖其持久输入，不能用历史缺输入请求冒充新协议验收。

应用工具结果须在实际执行后作为下一轮新增user文本提交；这不是服务端工具调用协议，不发送 `role=tool` 或 `tools`。同一步的已知输入由调用方在受理前组为有序messages，服务保存完整顺序；不能合并或改写已受理的不同请求。每轮最后一条消息必须是user。`client_conversation_id`、`previous_request_id`遵循原请求ID字符规则，缺省字段省略而非null。账号、上游会话和父消息位置由服务器保留；客户端不能用这些字段选账号，也不要把保存的会话数当执行占用。

服务端在模型发送前持久保存本轮最后一个 user 的实际父消息和整次上传的根父消息，二者在多段上下文时不同。新连续会话必须取得本请求唯一终态分支，不能用流断开或聊天的“最新回答”推进下一轮。显式承接旧已成功的原请求时，先重新读取证明原结果及游标；缺证明则保留等待（旧非准入执行模式明确失败），不重新建聊、不改旧收据。原 UNKNOWN 不自动迁移。新客户端需与本协议的 Provider 成对部署；无此协议的服务会拒绝字段，不能静默退回每轮新聊。

Happy 主循环依据原生 DSH 消息 `source.replayState.response.requestId` 承接，并保留收到的消息指纹和系统/工具版本指纹。截图内多个连续 user 气泡可能是一次请求中的上下文数组，不应据此判断有几次上游发送。图片工具仍有独立持久图片任务；主推理的会话连续不等于把独立图片任务合并成一条图片请求。本增量不改变额度、并发设置、员工权限或原生 Codex 路线。


### 状态查询与后台原结果恢复

调度器检查文字任务时，使用 `GET /api/chat-requests/{original_request_id}/snapshot`。
工作台旧绑定调用者使用 `GET /api/conversation-bindings/text-requests/{original_request_id}/snapshot`。
两者沿用原认证和 owner 隔离，无请求体或额外参数，返回 `Cache-Control: private, no-store`。
它们读取原 ID 的已持久化本地回执，不等待上游、不抢恢复 claim、不修改暂停或读取时钟，
也不触发新生成。公共端返回既有公共回执投影；旧绑定端返回既有绑定回执投影。
公共端不存在/非本 owner 的 ID 返回 404，旧绑定端返回 `status:not_found`。

```sh
curl "$SERVER_ROOT/api/chat-requests/$ORIGINAL_REQUEST_ID/snapshot" \
  -H "Authorization: Bearer $CHATGPT2API_BEARER_TOKEN"
```

`succeeded` 且有正文时立即保存该原 ID 的结果、接着推进下一步；`queued`、`running`、
`unknown` 时本次检查结束，释放调用方执行通道，稍后再查本地快照。
`failed` 保留可查错误与恢复详情；`not_started` 不等于允许自动重发。
`recovery_control`、公共 `recovery.automatic_stopped` 或旧绑定
`recovery_automatic_stopped` 指明暂停/停止时，不能用轮询擅自恢复。
快照包含已持久化的 completion 安全摘要，保留 `replacement_id`/`selected_id`；
它不运行 completion 的选择或清理，也不把选中后继的成功冒充原请求成功。
旧绑定端已证实未发送的目录后继仍通过原本地输入/前序证明返回
`bound_successor_resume_retryable:true`；这只是可执行资格，查询本身不会恢复发送，
显式恢复入口仍会再次验证原输入与身份。

自动原结果读取仍由 Provider 启动后的 `PoolAdmission` 后台承担：按有效的 `recovery_next_at`
和账号读取节奏执行，最多 4 个后台原读，并沿原账号、请求、会话和父消息位置恢复。
到期的同步文字原读先进入账号现有的会话读取 FIFO，每账号最多保留一个等待派发的位置；
轮到该原读且账号时钟允许后才取得后台读取通道，普通读取仍按队列顺序获得机会。
同一实际会话的在途读取不会重复占位，停止运行的等待位置沿现有到期机制清除；
图片异步恢复继续沿用原有调度路径。这不改变生成顺序、账号冷却或商品业务顺序。
占容量请求的原读先获得机会；同一账号连续三次成功派发这类读取后，优先尝试一个已释放
容量的到期原请求，并按各层原有到期时间排序。初始化优先阶段后，只有已释放原请求的
账号也参加账号轮转。补全流程共享这套调度，并保留自己的恢复资格和回调。
失败的预留、重复会话和无可用读取通道不消耗轮次；已有 FIFO 位置不被抢占，因此这是
派发偏好，不承诺固定秒数内或第四次 GET 必定完成。轮转计数只在当前进程保留。
普通已提交 Chat 文字请求的常规退避最长为 300 秒；历史更长间隔按最近更新时间加 300 秒核对，
公共 `recovery.next_at` 与绑定回执 `recovery_next_at` 返回同一有效时间，不改写原持久记录。
上游明确的 Retry-After 仍优先保留，暂停、特殊后继和其它受保护路径不被提前读取。
已明确在会话锁或账号排队阶段耗尽预算、尚未发出原结果 GET 的超时，沿用首轮 30 秒
恢复间隔，不因本地等待次数增加到五分钟；账号冷却仍阻止提前 GET。这类等待不算原结果
观察，不释放生成占位，也不授权重发。仅缺少 GET 标记的历史超时不能推定为此类等待。
会话级在途去重与持久恢复租约共同防止重复原读；客户端断开快照查询不会取消该恢复。
暂停、suppression、已结束的自动恢复预算仍生效；没有后台 worker 的单独服务实例不会因为
读取快照而自行启动恢复。状态为 `active` 也不表示当前一定有原读在途，应同时看 `in_flight`
及下一次读取时间。现有 completion 授权范围保持不变。

旧普通 GET 和显式 `POST .../{original_request_id}/recover` 为兼容保留原行为，可能同步等候
上游。它们不应作为短状态检查的失败回退。显式 `/recover` 用于需要重新核对已停止原请求时，
执行原合同允许的一次受节奏约束的原读，不替代后台定时调度。
新 `/snapshot` 路径需与调用方配对部署。公共端真正的 owner miss 是 HTTP 404
`{"detail":{"code":"CHAT_REQUEST_NOT_FOUND","request_id":"原ID"}}`；旧绑定端是 HTTP 200
`{"request_id":"原ID","status":"not_found"}`。旧服务器的静态页面回退可能让未安装路由
返回 200 HTML，或通用 404 `{"detail":"Not Found"}`。调用方必须核验 JSON 类型、原请求 ID
和合法状态；HTML、通用 404 或不符回执结构均为接口未就绪/协议错误，不能据此触发原请求恢复、
回退到长时间同步 GET，或换请求 ID 重做生成。

### 整件商品的迟到回答

账号池已接管整件商品时，只有当前步骤实际发出过的文字请求，才会在常规等候结束后继续检查原对话。这适用于采购、附图、属性、文案和图片复审。按原来采购流程的间隔，第一次至少等 5 分钟，之后依次至少等 30、120 和 480 分钟。每个实际请求最多补查四次，次数和时间随原回执保存。重启沿用剩余次数，账号冷却可推迟读取。商品暂停期间不领取新的检查。

只查同一账号、会话和消息。发生过换号时，只查当前实际发送的那一次。拿到能确认归属的完整回答后，从同一件商品的下一步继续。补查不占用生成位置，不会据此重发、另开会话或判定商品完成。普通请求、仅有商品归属的请求和已交给其他恢复流程的请求继续遵循各自原有规则。

### 已结束等待、仍无最终文字的旧请求

商品归属本身不延长原结果的自动读取预算。仅带 `_product_work_key` 的请求可以按下述规则结束自动等待，同时保留商品父任务和全部原回执；普通 `_work_key`、completion、暂停和活动领取仍受各自保护。停止自动读取不会自动重发生成，也不等于确认空回复；后续只可沿已有的显式原请求恢复合同推进。

没有旧式 `_work_key` 生命周期或 completion 处理器的原生 Chat 请求，在达到既有无结果预算、释放本地执行占用后，如果原会话仍为 `REQUEST_RESULT_NOT_FOUND` 且没有上游结束证明，会停止自动读取。已保存的原分支读取游标不会让轮询无限继续；该游标仍保留，不能据此自动重发生成。普通状态 GET 和后台扫描不会重新开启查询；原 ID、输入、账号、会话和 `upstream_outcome=unknown` 保留。这也适用于升级前已经重复读取很多次的记录。工具步骤 `finished_successfully` 不代表最终 assistant 回答完成。 旧绑定接口返回 `recovery_automatic_stopped:true`、`recovery_stop_reason:ORIGINAL_RESULT_NO_FINAL`；公共 Chat 回执对应 `recovery.automatic_stopped`／`recovery.stop_reason`。客户端收到此标记应结束自动查询并显示原任务仍缺最终结果；`retryable:true` 仅表示允许显式原读，不表示继续定时查询或重新生成。

需要再次核对时，使用已有 `POST /api/chat-requests/{request_id}/recover`（默认空请求体），只执行一次受账号节奏与冷却限制的原会话读取。仍无结果则保持停止；迟到的有效最终回答可沿原 ID 收回。此操作不直接重发生成、不换会话，也不把原任务标成完成。已有工作 completion 调查和明确空终态的有界恢复仍沿原合同执行。

如果成功读取原会话后找不到原请求节点（`REQUEST_MESSAGE_NOT_FOUND`），同样使用既有预算：原请求至少 900 秒、至少 3 次合格的无结果读取，并已结束本地执行等待且无活动执行/恢复 claim。此时返回 `automatic_stopped:true`、`stop_reason:ORIGINAL_REQUEST_MESSAGE_NOT_FOUND`，停止普通 GET 和后台的自动上游查询。此分支也适用于有 work/product-work 归属但没有活动 completion 调查的请求；它保留原工作归属及会话保护，不关闭商品任务、不归档、不重新发送。已有满足预算的旧回执无需再查一次才能停止。

该原因只表示自动查询预算已用完，不能作为“上游确定没有执行”或 `ORIGINAL_RESULT_NO_FINAL` 的证据。HTTP 404 和节点缺失仍保留原 `upstream_outcome:unknown`；客户端不能据此自动创建 successor。读取超时、鉴权/限流错误、无效 mapping、扫描未完成，以及明确仍在运行的 assistant/tool 不计入这项缺失证据。显式原 `/recover` 仍可按冷却执行一次；若取回迟到的最终答案，沿原 ID 返回。显式接续继续遵守原合同及发送前原分支校验，此标记不扩大资格。

对于已经是后继、又发生节点缺失的旧内部任务，普通同 ID POST 仍只查原回执。
受信任的 admin/Content 调用方另有明确授权后的同 ID 一次性恢复契约，详见
[内部恢复说明](deployment.md#已发送后继节点缺失时同一请求的一次性恢复)。这不是普通 API 客户端的自动重试入口；
`automatic_stopped` 也不授权生成新请求。原结果查询和新模型执行应分别处理。

内部商品任务若另有一条确认不再需要且从未发送的文字步骤，受信任的 Workbench 调用方可使用
[`cancel-step` 合同](deployment.md#取消一条确定未发送的商品文字步骤) 单独取消它。
该操作保留全部历史与父任务，不取消已发送或结果未知的原请求；普通 API Key 不提供此入口。
调用方须核验原回执的 `cancelled_unsent` 证明后退役对应的本地尝试，随后继续原结果恢复、保存及归档。
一次“暂未找到回复”不能当作确定空回复，也不能当作该请求从未发送的证据。

### Advanced account selection (separate from default setup)

Automatic account routing remains the default. For an advanced ordinary Chat text or image-input request, an application may copy an opaque `account_ref` from a text model's public `accounts` directory and include it in `POST /api/chat-requests`:

```json
{
  "client_request_id": "selected-chat-1",
  "model": "gpt-5-6-thinking",
  "account_ref": "car_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
  "messages": [{"role": "user", "content": "Explain the supplied product."}]
}
```

The example reference is a placeholder; use an actual advertised `car_` reference (43 URL-safe characters after the prefix). Never send an upstream token, email, or raw account identity. The companion client supports `chat-submit --account-ref <reference>` and saves this choice with its original request envelope. The default copyable instructions continue to use automatic routing.

A selection means **only that account**. The durable admission path queues a known account under the same request ID while it is unavailable, rate limited, or not currently observed to support the model; it never substitutes another account. It becomes executable only when that exact account and model are eligible. Deployments using the legacy executor without admission safely fail an unavailable selection instead of falling back. Invalid references fail schema validation (422); nonexistent or ambiguous references are rejected with `CHAT_ACCOUNT_NOT_FOUND` or `CHAT_ACCOUNT_AMBIGUOUS` (409).

Changing or removing an explicit selection on the same request ID is `CHAT_REQUEST_CONFLICT`. Retrying an identical ID reads the original receipt before account/model rediscovery, including after a restart or directory outage. Do not create a replacement ID to bypass an unknown original outcome. A sequential continuation inherits its predecessor's bound account when the selector is omitted; an explicit different account returns `CHAT_ACCOUNT_SELECTION_CONFLICT`. Original owner, session, recovery and archive rules continue to apply.

The image task JSON and multipart APIs also accept `account_ref`; the same durable choice reaches the original scheduler and final send. `submit --account-ref <reference>` supports both generation and edits. It is included in the local input fingerprint before POST, and changing or omitting it on a saved state is rejected. Keep the original ID during quota/observation waits. Image thread continuations must keep their original account; selecting another is an explicit conflict. Public receipt projections do not expose internal account identities, bindings, or credentials.

| Entrance | Selection and original identity |
| --- | --- |
| `/api/chat-requests` | JSON `account_ref`; persist `client_request_id`. |
| `/api/image-tasks/generations`, `/edits` | JSON or multipart `account_ref`; persist `client_task_id`. |
| `/v1/chat/completions`, `/responses`, `/messages`, `/search` | Optional safe reference, with pre-saved `X-Client-Request-ID`; preserved in durable admission and stripped before upstream protocol forwarding. |
| `/v1/images/generations`, `/edits` | Same safe reference; use the required original task identity and stable request header for selected compatibility calls. |
| `/codex/v1/responses`, `/responses/compact` | Safe reference plus stable request header; original native session/response affinity still wins and conflicting selection is rejected. |
| Company forwarding | The native Chat/image task entrances above retain the same JSON/multipart bytes. Company ingress does not open arbitrary compatibility or account-management routes. |

Malformed or null selection is rejected. Selected compatibility requests without a stable request header or durable admission fail explicitly, never fall back to an automatic account. Codex image aliases currently lack verified image-specific capacity evidence: they retain an original waiting receipt instead of borrowing text quota or probing by generating an image. This does not imply a working public persistent Codex image API.

For example, after `models` returns a real image account reference:

```sh
# Replace the placeholder with the opaque reference actually returned by models.
python3 examples/image_client.py --env-file .image-client.env submit \
  --state ./selected-image.json --client-task-id selected-image-1 \
  --model gpt-image-2 --prompt 'Create the requested product illustration.' \
  --account-ref DISCOVERED_ACCOUNT_REF
python3 examples/image_client.py --env-file .image-client.env status --state ./selected-image.json
```

The submit response can remain `queued` with a waiting reason. Exit and run `status` with the same state until the original receipt is successful, then use `download`; this example does not require Happy, DSH, or prior project conversations. Editing adds one or more `--image` arguments to the same flow. The caller never supplies private provider binding/account IDs.


## Complete a work task and return to its original conversation

A request result is one turn, not the end of the application's whole work. Keep the application work reference, original session/thread and last successful request ID together. After the application's review is complete and the final results have been saved, its work-complete action should archive by default. Do not archive a pending/unknown turn or clear a failed receipt to claim completion.

The same client supports `chat-complete --state ./work-3.json` for the last successful sequential Chat turn. On rework, run `chat-rework --state ./work-3.json`, confirm `archived:false`, then create a new turn with the same `--session-id` and `--previous-request-id work-example-3`. These commands call the existing `archive-conversation`/`restore-conversation` endpoints and store the original-work lifecycle result before/after the request. Network ambiguity remains `unknown`; explicit recovery uses the same original object, whose server-side method reads the actual state before any PATCH. It does not generate a new answer.

For a continuous image work, start `submit --thread-id product-work` with model `gpt-image-2`. Download the successful original image. An edit uses a new task/state, the same `--thread-id`, `--source-task-id ORIGINAL_SUCCESSFUL_TASK`, and `--image ./downloaded-original.png`; `--source-index` identifies that original among multiple supplied images (default 0). The server checks exact original-result bytes, owner and completed predecessor. Do not replace those with an upstream URL or another task's latest image.

After review and saving, run `complete --state ./last-image.json`; it calls `archive-thread` for that work's latest successful task. To rework, run `rework` on the same state, confirm the original thread is restored, then submit a new edit along that thread. Lifecycle operations reject incomplete, mismatched or superseded work, and keep all original results and immutable input identities.

`complete` and `chat-complete` may exit with code 2 and `waiting:true`: a verified `WORK_TURN_UNFINISHED` response means the saved turn is still releasing its execution claim (`lifecycle.status:waiting_turn`); `WORK_ARCHIVE_UNCONFIRMED` is checked against that same work. Only an archive intent still `pending`/`running` without an error is recorded as `lifecycle.status:pending`; an already confirmed archive returns success. An unknown/failed archive remains an error, with the original work and its error preserved. Read `work-status`/`chat-work-status` using the same state file. If the work is still active, retry the same complete action after the turn settles; if it is completed, await its existing archive intent. Neither state authorizes another model submission or a different conversation. Unknown transport failures and mismatched work identities remain errors.

The `--timeout` option is a network-wait timeout only. It does not cancel durable server work or release an unknown upstream outcome. Set a finite application in-flight count and query according to server backoff; stop local waiting by saving the original state and resume querying later. Do not invent unsupported server cancellation/deadline fields. Same-session turns are serialized, while independent sessions can share eligible account capacity under the existing scheduler and upstream pacing.

### Persisted scheduling and automatic work completion

Pass an optional `scheduling` object on model submission. Multipart edits encode it as JSON text in the `scheduling` form field. The server stores it with immutable input and applies it both in the original queue and immediately before sending:

| Field | Scope and default |
| --- | --- |
| `workflow_id` | Nonempty application workflow reference, at most 128 characters; grouped under the authenticated stable caller, not caller-supplied identity. |
| `workflow_concurrency` | 1–64 simultaneously held work-conversation slots; requires a workflow ID, whose default concurrency is 1. These are interface bounds, not measured safe account concurrency. |
| `min_send_interval_seconds` | Extra minimum interval between actual sends in this workflow, 0–86400; omitted adds no delay. Existing upstream pacing still applies. |
| `not_before` | UTC ISO8601 earliest actual send; omitted has no extra earliest time. |
| `wait_deadline` | UTC ISO8601 cutoff for still-unsent work; omitted has no extra cutoff. Already-sent or UNKNOWN work is never replayed or cancelled by this date. |

The response returns effective `scheduling` and scoped `waiting.reasons`. Same-work continuation inherits workflow/interval choices when omitted; timestamps apply only to their original request. A model turn ending does not free a continuing work's slot. A completed or paused work does. Distinct keys of one known caller do not gain extra scheduling shares; original receipt ownership is unchanged.

The application persists final results first (`chat-save --state ./work-3.json --output ./result.json`, or image `download`), then emits its work-complete event automatically:

```text
POST /api/chat-requests/ORIGINAL_LAST_ID/work
{"state":"completed","results_saved":true}

POST /api/image-tasks/ORIGINAL_LAST_ID/work
{"state":"completed","results_saved":true}
```

GET the same `/work` path to read `protocol:work-v1`, `kind`, `request_id`, `work_ref`, `state`, `slot_held`, and `archive`. Completion and the archive intent are stored atomically; `state:completed` releases this work's slot, while `archive.status:pending/running/unknown` truthfully retains unconfirmed upstream archive. Background recovery continues the original target after failure/restart; only `confirmed` with `archived:true` proves archive. `chat-work-status`/`work-status` expose this through the same standalone client. Existing `complete`/`rework` commands use compatible archive/restore entrances backed by the same durable work state; a timeout requires original work readback, not a new model submission.

POST `{"state":"paused"}` to suspend an unsent/finished-turn work without archiving. POST `{"state":"active"}` to resume or rework; an archived work remains `restoring` until original restore is confirmed. A late prior completion cannot close a new work or its slot. UNKNOWN/in-flight work rejects release. Legacy single-request protocols and native Codex without a verified upstream archive API explicitly use `archive.scope:provider_work` / `status:not_applicable`; no upstream archive is claimed.

Paused, completed, and restoring work does not trigger background admission capacity or model-catalog probes from its queued receipts. Resuming the same work re-enables the normal metadata checks for its original requests. Legacy receipts without a work projection retain their existing behavior.

For example, start two independent sessions under `--workflow-id product-copy --workflow-concurrency 2 --min-send-interval-seconds 12`. Each session keeps its own state files and ordered predecessor IDs. Add `--not-before`/`--wait-deadline` with actual UTC times when needed. Leave the same original ID in place while queued; the scheduler resumes it after capacity or timing constraints clear. `WAIT_DEADLINE_EXCEEDED` with `not_sent` ends only unsent waiting. The client's HTTP timeout is still separate from these server controls.
# Bounded completion of an abnormal pure-generation step

Native sequential Chat text automatically retries a confirmed empty reply **once,
in the same account and conversation, with the retained original input**. No
caller retry action or root-cause diagnosis is required first. The original
request must have a matching upstream user message and an empty text final;
normal SSE completion plus local execution completion establishes the response
boundary. Legacy receipts without stream diagnostics additionally require the
persisted bounded unchanged-result observation. A stale `in_progress` final does
not by itself block this path. A timeout, arbitrary EOF, missing message, media,
transport error or HTTP 200 alone is not confirmed empty. Known insufficient
quota still excludes the account before admission and at the send check.

The service reuses the durable completion record and creates one linked request.
It keeps the model, account_ref, effective scheduling and work slot, transfers
only this original's local turn reservation, and rechecks the actual conversation
head immediately before POST. A completed manual continuation is preserved and
the retry appends after its latest head; changed or unreadable evidence keeps the
attempt unsent. This is not a remote cancellation claim: `original_turn_ended`
may remain false, the original receipt stays UNKNOWN, and `stop.confirmed` stays
false. `local_reservation=transferred/released` reports local accounting explicitly.

GET of the original request exposes `completion` progress, `replacement_id`,
`selected_id` and the selected result without rewriting the original receipt.
The supplied CLI's normal `chat-save` (images: `download`) saves that selected result and retains both
IDs. A second empty reply stops automatic sends (`COMPLETION_ATTEMPT_EXHAUSTED`)
and releases that verified-empty attempt's local account turn while preserving
UNKNOWN and conversation ordering for diagnosis; no silent prompt shortening, new account,
new conversation or unbounded retry is performed. Business output requirements
must still be checked before work completion and archive. Explicitly pausing a
verified-empty test work releases its local turn and workflow slot without
claiming remote cancellation or discarding the failed sample. Unconfirmed
transport failures and in-flight requests do not get this exception.

For other approved pure-generation recovery, POST to the original
`/api/chat-requests/{original-id}/completion` (images: `image-tasks`) with
`{"action":"recover"}`. Strict ended-empty evidence continues to support the
existing same-conversation path. Uncertain results that do not meet the empty
response rule return `COMPLETION_ORIGINAL_END_UNCONFIRMED`. The current adapter
has no verified remote stop operation; no local disconnect or archive pretends
to stop upstream generation. Image `/resume-poll` remains result recovery only.

Newly accepted native Chat text and retained Chat image generation requests also
use bounded failure recovery. An explicitly unsubmitted transient failure is
requeued once under the **same request ID and exact stored input**. Long-stalled
sent attempts get a 15-minute no-progress window plus a bounded five-minute
investigation. Only a fresh, unbranched original user-message chain with no usable
result permits one linked retry in the **original account and conversation**.
The current head is rechecked immediately before POST. Partial text, generated
image references, a later user turn, missing history, failed reads or unknown
bindings block this path; the service does not reconstruct another conversation.
Known image results only resume download. The retry keeps the original prompt,
model, account selection, scheduling and image inputs; it never silently shortens
or rewrites a task. Historical UNKNOWN receipts are not opted in by an upgrade.
The existing `allow_unconfirmed_retry:true` flag explicitly enables this same
bounded original-conversation policy for an older pure-generation request; it
no longer authorizes a new conversation.

When a bounded attempt is retired, automatic reads of that attempt stop and its
local turn is released or transferred to its unique child. After a second failed
attempt, `COMPLETION_ATTEMPT_EXHAUSTED` ends automatic sending and releases the
work slot only if no other member is executing, reading or pending. A query
failure keeps its real error and UNKNOWN evidence; it is never rewritten as
“not sent.” `execution.attempt_state=ended` and `execution.result_state` distinguish
this local ending from an upstream terminal result. Other operator pauses remain
in force. A successful child still requires actual save/review before completion,
archive and rework of that original conversation. No remote cancellation or
exactly-once guarantee is implied. These rules exclude external business writes,
compatibility forwarding and Codex routes.

The independent client accepts explicit authenticated `recovery.upstream_outcome`
or `detail.upstream_outcome=not_sent` as transport evidence. A transient 429/503
with Retry-After permits one automatic same-ID transport retry; long cooldowns
are persisted for a later invocation. A subsequent invocation may resend only
when this proof is retained, input is unchanged and the exact original ID is
absent. HTTP 404/429 alone, a timeout or a client crash never proves non-submission.
The client saves `phase=unknown` before each POST and replaces that state only
with an actual response; it never clears the original ID.

`GET` the same `/completion` to inspect `state`, `reason`, `waiting`,
`original_status`, `replacement_status`, `replacement_id` and `selected_id`.
Selection is durable and write-once. An original found before the replacement
send cancels the unsent replacement. Once the replacement has been sent, its
completion retains result ownership; a late original cannot strand it. GET and upstream POST are not atomic: a
late original can still appear after replacement submission. Both receipts stay
available; only the selected result enters downstream saving/review.

The shipped independent CLI preserves its original state file:

```sh
python examples/image_client.py chat-completion-recover --state original.json
python examples/image_client.py chat-completion-status --state original.json
python examples/image_client.py chat-completion-save --state original.json --output answer.json
python examples/image_client.py chat-completion-complete --state original.json --reviewed
python examples/image_client.py chat-completion-rework --state original.json
```

For images omit the `chat-` prefix and save an image output. `complete` verifies
the selected local file still matches the saved bytes, then acknowledges the
result as saved and reviewed. `result_ready` is not completion. API clients send
`{"action":"complete","selected_id":"returned-id","results_saved":true,"reviewed":true}`
only after their actual durable save/readback/review. The selected conversation
archives at that task-complete boundary. A same-conversation correction closes
its shared work only after the verified correction has succeeded and its result
is selected; an ended-empty original alone cannot be marked completed. `work.archive` reports pending, failure
or confirmation; `original_work.cleanup_pending` separately preserves old
unknown occupancy and its deferred cleanup. Rework restores the selected
conversation and never sends a new model request. The original conversation
is retained. Applications continue using the selected result's public session
reference after confirmed restore. For `image-thread-v1`, subsequent edits may
keep `edit_source_task_id` equal to the original business task ID: the service
resolves its selected same-thread result and checks the supplied bytes against
that result. Archive/restore also resolves that selected turn while retaining
the original failed receipt. A late successful original never replaces the
already selected child, and any newer unfinished task still blocks archive.
When a later image task already owns the same work, `complete` can acknowledge
the earlier, durably selected successful image as saved and reviewed. This
updates only that original task's completion: `work.request_id` still identifies
the later task, and its state, slot and archive intent remain unchanged. Complete
the legal latest task to close the shared conversation. `rework` of a superseded
intermediate result returns `WORK_SUPERSEDED`; it cannot roll back over later
turns. Company image ingress supports the same selected-result `complete` and
`rework` fields, while its `recover` remains restricted to the original request.
Historical UNKNOWN receipts do not
opt in merely because the service upgrades; new pure-generation requests use
the bounded policy described above.

If an image failed before sending and its automatic retry also failed, fix the
reported problem first, then use `completion-recover --state original.json
--retry-not-sent`. This explicitly requeues the same ID and verified original
input; it never authorizes an UNKNOWN request or discards a generated result.
The client durably binds the action to `last_recovery_failure.at` before POST.
API callers use `{"action":"recover","retry_not_sent_failure_at":<observed at>}`
and repeat that exact value after an uncertain response. Repeating it cannot
authorize another attempt, including after restart. Each confirmed unsent
image retry gets a fresh active-attempt deadline; previous deadlines and failure
evidence remain in the receipt timeline. Automatic retry counts stay bounded.

### 等待已保存的原结果

普通程序 Key 可以 GET `/api/image-tasks/{task_id}/events` 或
`/api/chat-requests/{request_id}/events` 订阅 `text/event-stream`，无需额外凭据。
Python 客户端提供 `wait --state 原图片状态.json` 和
`chat-wait --state 原文字状态.json`，可用 `--max-wait-seconds` 限定本次等待。
收到 `result_ready` 后命令成功退出，立即运行原 `download` 或 `chat-save` 保存并读回结果；
无需再固定等几秒。通知仅说明该原请求已有持久结果，不表示审核完成、工作完成或已归档。

通知读取账号池的本地持久回执，不触发上游查询或提交。它不是上游生成结束的推送协议，
也不能把上游 SSE 断开当成生成成功。连接最长 30 秒；`reconnect`、EOF 或重连只重新 GET
原 ID，可能再次收到相同状态，客户端不得因此重发任务或重复处理文件。
`needs_attention` 表示需要读取原回执/completion，不能据此自动重画；
`access_lost` 表示密钥访问结束。等待超时保留原 ID，客户端退出码 2，不创建新任务。
图片原回执暂时为 `error`、但账号池仍会自动读取或保存原结果时，事件包含
`recovering_original:true`，客户端继续等原 ID，不提前报终局失败。明确暂停、停止恢复，
或不再具备自动恢复条件时才发送 `needs_attention`；冷却期间不会触发额外查询。
图片回执和事件还包含 `result_stage`：`queued`（排队）、`preparing`（尚未开始上游提交）、
`submission_unconfirmed`（旧回执等缺少提交证据，不能断言未发送）、
`submitted`（已开始上游提交，尚未发现图片）、`assets_discovered`（已发现图片标识，结果尚未确认保存）、
`downloaded_waiting_original_confirmation`（图片已私密下载，等待核对原会话）、
`result_ready`（原结果已确认并保存）、`needs_attention`（已暂停、停止或需要处理的失败）。
`submitted` 本身不证明上游已接受；`assets_discovered` 不证明生成已结束。
中间阶段变化也会发 `state`，但不触发重发、额外上游查询或自动宣布任务完成。
仍须结合原有 `status`、恢复状态与冷却信息处理失败和等待；收到 `result_ready` 才下载交付文件。
事件不传密钥、结果正文、私密缓存引用或上游图片标识。
