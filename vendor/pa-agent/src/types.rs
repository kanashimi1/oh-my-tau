//! Domain types for the agent loop.
//!
//! Serde field names use camelCase so serialized messages match the TS wire
//! format exactly (important for the proxy protocol and session JSONL parity).

use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::abort::AbortSignal;
use crate::BoxFut;

/// Thinking/reasoning level for models that support it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    Off,
    Minimal,
    Low,
    #[default]
    Medium,
    High,
    Xhigh,
    Max,
}

/// The requested provider service tier; the wire names match the shared
/// AI package's (serde lowercase).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServiceTier {
    Auto,
    Default,
    Flex,
    Scale,
    Priority,
}

/// How tool calls from one assistant message are executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolExecutionMode {
    Sequential,
    /// Preflight sequentially, execute allowed calls concurrently.
    #[default]
    Parallel,
}

/// Why an assistant response stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    #[serde(rename = "stop")]
    Stop,
    #[serde(rename = "length")]
    Length,
    #[serde(rename = "toolUse")]
    ToolUse,
    #[serde(rename = "error")]
    Error,
    #[serde(rename = "aborted")]
    Aborted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextContent {
    pub text: String,
    /// e.g. `OpenAI` responses message metadata (legacy id or `TextSignatureV1` JSON).
    #[serde(
        rename = "textSignature",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub text_signature: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThinkingContent {
    pub thinking: String,
    #[serde(
        rename = "thinkingSignature",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub thinking_signature: Option<String>,
    /// True when safety filters redacted the thinking; the opaque payload lives
    /// in `thinking_signature` so it can be passed back to the API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redacted: Option<bool>,
}

/// Base64-encoded image content block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageContent {
    /// Base64 encoded image data.
    pub data: String,
    /// e.g. "image/jpeg", "image/png".
    #[serde(rename = "mimeType")]
    pub mime_type: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum AssistantContent {
    Text(TextContent),
    Thinking(ThinkingContent),
    ToolCall(ToolCall),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Must be a JSON object; kept as `Value` like the TS `Record<string, any>`.
    pub arguments: serde_json::Value,
    /// Google-specific: opaque signature for reusing thought context.
    #[serde(
        rename = "thoughtSignature",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub thought_signature: Option<String>,
}

/// Token and cost usage for one assistant message.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UsageCost {
    #[serde(default)]
    pub input: f64,
    #[serde(default)]
    pub output: f64,
    #[serde(rename = "cacheRead", default)]
    pub cache_read: f64,
    #[serde(rename = "cacheWrite", default)]
    pub cache_write: f64,
    #[serde(default)]
    pub total: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub input: u64,
    #[serde(default)]
    pub output: u64,
    #[serde(rename = "cacheRead", default)]
    pub cache_read: u64,
    #[serde(rename = "cacheWrite", default)]
    pub cache_write: u64,
    #[serde(rename = "totalTokens", default)]
    pub total_tokens: u64,
    /// Provider-reported reasoning tokens (already included in `output`).
    #[serde(
        rename = "reasoningTokens",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub reasoning_tokens: Option<u64>,
    #[serde(default)]
    pub cost: UsageCost,
}

impl Usage {
    #[must_use]
    pub const fn zero() -> Self {
        Usage {
            input: 0,
            output: 0,
            cache_read: 0,
            cache_write: 0,
            total_tokens: 0,
            reasoning_tokens: None,
            cost: UsageCost {
                input: 0.0,
                output: 0.0,
                cache_read: 0.0,
                cache_write: 0.0,
                total: 0.0,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssistantMessageDiagnostic {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub timestamp: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
}

pub fn assistant_message_diagnostic(
    kind: impl Into<String>,
    error: &anyhow::Error,
    details: Option<serde_json::Value>,
) -> AssistantMessageDiagnostic {
    AssistantMessageDiagnostic {
        kind: kind.into(),
        timestamp: crate::now_ms(),
        error: Some(serde_json::Value::String(format!("{error:#}"))),
        details,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserMessage {
    #[serde(default)]
    pub content: UserContent,
    #[serde(default)]
    pub timestamp: i64,
}

/// TS `DeveloperMessage`: only ever produced by a host's `convert_to_llm` (extension-injected custom
/// messages, hook/continuation messages) and sent to the provider as `role: "developer"`. It never
/// deserializes from session JSON (`skip_deserializing` on the variant): persisted developer/custom
/// rows stay [`CustomAgentMessage`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeveloperMessage {
    pub content: UserContent,
    pub timestamp: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum UserContent {
    Text(String),
    Parts(Vec<UserPart>),
}

impl Default for UserContent {
    fn default() -> Self {
        UserContent::Text(String::new())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum UserPart {
    Text(TextContent),
    Image(ImageContent),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssistantMessage {
    pub content: Vec<AssistantContent>,
    #[serde(default)]
    pub api: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub model: String,
    /// Concrete `chunk.model` when different from the requested model.
    #[serde(
        rename = "responseModel",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub response_model: Option<String>,
    /// Provider-specific response/message identifier when exposed.
    #[serde(
        rename = "responseId",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub response_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<Vec<AssistantMessageDiagnostic>>,
    pub usage: Usage,
    #[serde(rename = "stopReason")]
    pub stop_reason: StopReason,
    /// Provider's raw stop/finish reason when it mapped to "error".
    #[serde(
        rename = "stopReasonRaw",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub stop_reason_raw: Option<String>,
    #[serde(
        rename = "errorMessage",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub error_message: Option<String>,
    /// HTTP status the provider surfaced when the request failed (TS `errorStatus`).
    #[serde(
        rename = "errorStatus",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub error_status: Option<u16>,
    #[serde(default)]
    pub timestamp: i64,
    /// Request timing, credential and context-accounting extras (flattened onto the wire object).
    #[serde(flatten)]
    pub meta: AssistantMeta,
}

/// Provider-turn metadata omp stamps onto assistant messages. Every field is
/// optional and absent from the wire when unset.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AssistantMeta {
    /// Stored credential row that produced this turn (absent for env/config keys).
    #[serde(
        rename = "credentialId",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub credential_id: Option<i64>,
    /// Prompt accounting recorded when the message was committed.
    #[serde(
        rename = "contextSnapshot",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub context_snapshot: Option<ContextSnapshot>,
    /// Request duration in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// Time to first token in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft: Option<f64>,
    /// Local wall-clock ms when the response finished streaming.
    #[serde(
        rename = "completedAt",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub completed_at: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ContextSnapshot {
    #[serde(rename = "promptTokens", default)]
    pub prompt_tokens: u64,
    #[serde(rename = "nonMessageTokens", default)]
    pub non_message_tokens: u64,
    #[serde(rename = "compactionEpoch", default)]
    pub compaction_epoch: u64,
}

impl AssistantMessage {
    #[must_use]
    pub fn tool_calls(&self) -> Vec<&ToolCall> {
        self.content
            .iter()
            .filter_map(|c| match c {
                AssistantContent::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResultMessage {
    #[serde(rename = "toolCallId")]
    pub tool_call_id: String,
    #[serde(rename = "toolName")]
    pub tool_name: String,
    pub content: Vec<ToolResultContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
    #[serde(rename = "isError")]
    pub is_error: bool,
    #[serde(default)]
    pub timestamp: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum ToolResultContent {
    Text(TextContent),
    Image(ImageContent),
}

impl ToolResultContent {
    pub fn text(s: impl Into<String>) -> Self {
        ToolResultContent::Text(TextContent {
            text: s.into(),
            text_signature: None,
        })
    }
}

// Variants mirror the session-log wire schema; boxing would change serde output.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "camelCase")]
pub enum Message {
    User(UserMessage),
    #[serde(skip_deserializing)]
    Developer(DeveloperMessage),
    Assistant(AssistantMessage),
    ToolResult(ToolResultMessage),
}

/// An app-specific custom agent message: hosts use arbitrary roles here
/// and filter/convert them in `convert_to_llm`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomAgentMessage {
    pub role: String,
    #[serde(flatten)]
    pub payload: serde_json::Value,
}

/// Agent-level message: standard messages plus custom app messages.
// Boxing `Standard` would ripple through every consumer of the wire type.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AgentMessage {
    Standard(Message),
    Custom(CustomAgentMessage),
}

impl AgentMessage {
    #[must_use]
    pub fn role(&self) -> &str {
        match self {
            AgentMessage::Standard(Message::User(_)) => "user",
            AgentMessage::Standard(Message::Developer(_)) => "developer",
            AgentMessage::Standard(Message::Assistant(_)) => "assistant",
            AgentMessage::Standard(Message::ToolResult(_)) => "toolResult",
            AgentMessage::Custom(custom) => custom.role.as_str(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        AgentMessage::Standard(Message::User(UserMessage {
            content: UserContent::Text(content.into()),
            timestamp: crate::now_ms(),
        }))
    }

    pub fn timestamp(&self) -> i64 {
        match self {
            AgentMessage::Standard(Message::User(m)) => m.timestamp,
            AgentMessage::Standard(Message::Developer(m)) => m.timestamp,
            AgentMessage::Standard(Message::Assistant(m)) => m.timestamp,
            AgentMessage::Standard(Message::ToolResult(m)) => m.timestamp,
            // Custom messages carry arbitrary payloads; a missing/absent
            // timestamp property reads as 0.
            AgentMessage::Custom(m) => m
                .payload
                .get("timestamp")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(0),
        }
    }
}

impl From<Message> for AgentMessage {
    fn from(m: Message) -> Self {
        AgentMessage::Standard(m)
    }
}

impl From<AssistantMessage> for AgentMessage {
    fn from(m: AssistantMessage) -> Self {
        AgentMessage::Standard(Message::Assistant(m))
    }
}

impl From<ToolResultMessage> for AgentMessage {
    fn from(m: ToolResultMessage) -> Self {
        AgentMessage::Standard(Message::ToolResult(m))
    }
}

impl From<UserMessage> for AgentMessage {
    fn from(m: UserMessage) -> Self {
        AgentMessage::Standard(Message::User(m))
    }
}

/// Minimal model descriptor the loop needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub api: String,
    pub provider: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub reasoning: bool,
    #[serde(default)]
    pub cost: UsageCost,
    #[serde(rename = "contextWindow", default)]
    pub context_window: u64,
    #[serde(rename = "maxTokens", default)]
    pub max_tokens: u64,
    /// Set when `maxTokens` came from explicit configuration: rides the
    /// wire-shape round-trips with the pa-ai model so the flag survives
    /// the crate boundary and the persisted session state.
    #[serde(
        rename = "maxTokensExplicit",
        default,
        skip_serializing_if = "is_false"
    )]
    pub max_tokens_explicit: bool,
}

/// `skip_serializing_if` predicate for [`Model::max_tokens_explicit`]: the
/// persisted/proxied JSON stays byte-identical when the flag is unset.
#[allow(clippy::trivially_copy_pass_by_ref)] // serde's skip predicate ABI takes the field by reference
fn is_false(value: &bool) -> bool {
    !*value
}

impl Model {
    #[must_use]
    pub fn unknown() -> Self {
        Model {
            id: "unknown".into(),
            name: "unknown".into(),
            api: "unknown".into(),
            provider: "unknown".into(),
            base_url: String::new(),
            reasoning: false,
            cost: UsageCost::default(),
            context_window: 0,
            max_tokens: 0,
            max_tokens_explicit: false,
        }
    }
}

/// Final or partial result produced by a tool.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AgentToolResult {
    pub content: Vec<ToolResultContent>,
    #[serde(default)]
    pub details: serde_json::Value,
    /// Hint that the agent should stop after the current tool batch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminate: Option<bool>,
    /// TS `isError`: soft-error results keep their content/details but are
    /// reported to the agent loop as errors.
    #[serde(rename = "isError", default, skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
}

impl AgentToolResult {
    pub fn text(s: impl Into<String>) -> Self {
        AgentToolResult {
            content: vec![ToolResultContent::text(s)],
            details: serde_json::Value::Null,
            terminate: None,
            is_error: None,
        }
    }

    pub fn error(s: impl Into<String>) -> Self {
        AgentToolResult {
            content: vec![ToolResultContent::text(s)],
            details: serde_json::Value::Object(serde_json::Map::new()),
            terminate: None,
            is_error: Some(true),
        }
    }
}

/// Callback used by tools to publish partial execution updates.
pub type AgentToolUpdateCallback = Arc<dyn Fn(AgentToolResult) + Send + Sync>;

/// Tool definition used by the agent runtime.
///
/// The schema is a plain JSON Schema `Value` (TS validates against a `TypeBox`
/// schema); validation runs through [`crate::validation`], the subset of
/// JSON Schema the product's tool schemas use.
pub trait AgentTool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters(&self) -> &serde_json::Value;
    /// Explicit host capability: execution cannot mutate state. Conservative
    /// by default; used to overlap safe tools with the assistant stream tail.
    fn is_read_only(&self) -> bool {
        false
    }
    fn label(&self) -> &str {
        self.name()
    }
    /// Optional compatibility shim for raw tool-call arguments before schema
    /// validation. Return `None` to keep the arguments unchanged.
    fn prepare_arguments(&self, _args: &serde_json::Value) -> Option<serde_json::Value> {
        None
    }
    /// Host hook: stamp the session-scoped a2a owner token into the tool's
    /// environment, when it carries one (default no-op). Lets a runtime
    /// label its live tools without knowing concrete tool types.
    fn set_a2a_owner(&self, _owner: &std::sync::Arc<str>) {}
    /// The a2a owner token stamped via [`AgentTool::set_a2a_owner`], when the
    /// tool carries one (default `None`).
    fn a2a_owner(&self) -> Option<std::sync::Arc<str>> {
        None
    }
    /// Execute the tool call. Return `Err` on failure instead of encoding
    /// errors in `content`, like a `throw` in the TS reference.
    fn execute(
        self: Arc<Self>,
        tool_call_id: String,
        params: serde_json::Value,
        signal: AbortSignal,
        on_update: AgentToolUpdateCallback,
    ) -> BoxFut<'static, anyhow::Result<AgentToolResult>>;
    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        None
    }
}

/// A transcript that clones in O(segments + tail) instead of deep-copying every message.
///
/// The TS agent snapshots its context with `messages.slice()` — a shallow copy of
/// references. A `Vec<AgentMessage>` clone in Rust is a deep copy of the whole
/// transcript, made at every run start, every turn (`should_stop_after_turn`) and every
/// tool call (hook / execution contexts). Here frozen history lives in shared
/// `Arc` segments and only the messages appended since the last [`Self::freeze`] are
/// owned, so those snapshots copy pointers plus a short tail. Mutating a shared
/// segment (rare: [`Self::last_mut`] on a frozen last message,
/// [`Self::make_contiguous`]) copies on write.
#[derive(Clone, Default)]
pub struct ContextMessages {
    segments: Vec<Arc<Vec<AgentMessage>>>,
    tail: Vec<AgentMessage>,
}

impl ContextMessages {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.segments.iter().map(|s| s.len()).sum::<usize>() + self.tail.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tail.is_empty() && self.segments.iter().all(|s| s.is_empty())
    }

    /// Messages in order.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &AgentMessage> + '_ {
        self.segments
            .iter()
            .flat_map(|s| s.iter())
            .chain(self.tail.iter())
    }

    #[must_use]
    pub fn last(&self) -> Option<&AgentMessage> {
        self.iter().next_back()
    }

    /// The last message, mutable. A last message inside a shared frozen segment is
    /// copied on write (that segment only).
    pub fn last_mut(&mut self) -> Option<&mut AgentMessage> {
        if !self.tail.is_empty() {
            return self.tail.last_mut();
        }
        let seg = self.segments.iter_mut().rev().find(|s| !s.is_empty())?;
        Arc::make_mut(seg).last_mut()
    }

    pub fn push(&mut self, message: AgentMessage) {
        self.tail.push(message);
    }

    pub fn clear(&mut self) {
        self.segments.clear();
        self.tail.clear();
    }

    /// Move the owned tail into a new shared segment (no message is copied), so the
    /// next [`Clone`] shares it.
    pub fn freeze(&mut self) {
        if !self.tail.is_empty() {
            self.segments.push(Arc::new(std::mem::take(&mut self.tail)));
        }
    }

    /// Deep copy into a plain vector.
    #[must_use]
    pub fn to_vec(&self) -> Vec<AgentMessage> {
        let mut out = Vec::with_capacity(self.len());
        out.extend(self.iter().cloned());
        out
    }

    /// Into a plain vector; segments nobody else holds are moved, not copied.
    #[must_use]
    pub fn into_vec(self) -> Vec<AgentMessage> {
        let mut out = Vec::with_capacity(self.len());
        for seg in self.segments {
            match Arc::try_unwrap(seg) {
                Ok(v) => out.extend(v),
                Err(shared) => out.extend(shared.iter().cloned()),
            }
        }
        out.extend(self.tail);
        out
    }

    /// The whole transcript as one mutable vector. Collapses into a single owned run:
    /// free when nothing else shares the segments, a copy of the shared ones otherwise.
    ///
    /// # Panics
    /// If the single-segment `Arc` is poisoned between the length check and the pop.
    pub fn make_contiguous(&mut self) -> &mut Vec<AgentMessage> {
        if !(self.segments.is_empty()
            || (self.segments.len() == 1
                && self.tail.is_empty()
                && Arc::get_mut(&mut self.segments[0]).is_some()))
        {
            let all = std::mem::take(self).into_vec();
            self.tail = all;
        } else if self.segments.len() == 1 {
            // invariant: len == 1 was checked above, so pop always yields a segment.
            #[allow(clippy::expect_used)]
            let only = self.segments.pop().expect("one segment");
            self.tail = Arc::try_unwrap(only).unwrap_or_else(|shared| (*shared).clone());
        }
        &mut self.tail
    }
}

impl From<Vec<AgentMessage>> for ContextMessages {
    fn from(messages: Vec<AgentMessage>) -> Self {
        Self {
            segments: Vec::new(),
            tail: messages,
        }
    }
}

impl Extend<AgentMessage> for ContextMessages {
    fn extend<I: IntoIterator<Item = AgentMessage>>(&mut self, iter: I) {
        self.tail.extend(iter);
    }
}

impl std::fmt::Debug for ContextMessages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Context snapshot passed to the low-level agent loop and tool hooks.
#[derive(Clone, Default)]
pub struct AgentContext {
    pub system_prompt: String,
    pub messages: ContextMessages,
    pub tools: Vec<Arc<dyn AgentTool>>,
}

/// Events emitted by the agent loop.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    AgentStart,
    /// Last event of a run; carries all messages produced by the run.
    AgentEnd {
        messages: Vec<AgentMessage>,
    },
    TurnStart,
    TurnEnd {
        message: AgentMessage,
        tool_results: Vec<ToolResultMessage>,
    },
    MessageStart {
        message: AgentMessage,
    },
    /// Only emitted for assistant messages during streaming. The message
    /// and the delta event are shared snapshots: a listener clone bumps two
    /// references instead of deep-copying the partial.
    MessageUpdate {
        message: Arc<AgentMessage>,
        assistant_message_event: Arc<crate::stream::AssistantMessageEvent>,
    },
    MessageEnd {
        message: AgentMessage,
    },
    ToolExecutionStart {
        tool_call_id: String,
        tool_name: String,
        args: serde_json::Value,
    },
    ToolExecutionUpdate {
        tool_call_id: String,
        tool_name: String,
        args: serde_json::Value,
        partial_result: AgentToolResult,
    },
    ToolExecutionEnd {
        tool_call_id: String,
        tool_name: String,
        result: AgentToolResult,
        is_error: bool,
    },
}

/// Result returned from `beforeToolCall`: `block: true` prevents execution and
/// the loop emits an error tool result with `reason` instead.
#[derive(Debug, Clone, Default)]
pub struct BeforeToolCallResult {
    pub block: bool,
    pub reason: Option<String>,
    /// Revised tool arguments; revalidated against the tool schema and used
    /// for execution. Ignored when `block` is set.
    pub args: Option<serde_json::Value>,
    /// Passive context delivered as a `developer` message after the batch's
    /// tool results, only when the call finishes without error. Ignored when
    /// `block` is set.
    pub additional_context: Option<String>,
}

/// Partial override returned from `afterToolCall` (field-by-field merge, no
/// deep merge; `None` keeps the original executed value).
#[derive(Debug, Clone, Default)]
pub struct AfterToolCallResult {
    pub content: Option<Vec<ToolResultContent>>,
    pub details: Option<serde_json::Value>,
    pub is_error: Option<bool>,
    /// Hint that the agent should stop after the current tool batch. Early
    /// termination only happens when every finalized tool result in the batch
    /// sets this to true.
    pub terminate: Option<bool>,
    /// Passive context delivered as a `developer` message after the batch's
    /// tool results (regardless of the call's error state).
    pub additional_context: Option<String>,
}

/// Context passed to `beforeToolCall` after arguments are validated.
#[derive(Clone)]
pub struct BeforeToolCallContext {
    pub assistant_message: AssistantMessage,
    pub tool_call: ToolCall,
    pub args: serde_json::Value,
    pub context: AgentContext,
}

#[derive(Clone)]
pub struct AfterToolCallContext {
    pub assistant_message: AssistantMessage,
    pub tool_call: ToolCall,
    pub args: serde_json::Value,
    pub result: AgentToolResult,
    pub is_error: bool,
    pub context: AgentContext,
}

/// Context passed to `should_stop_after_turn` and `get_continuation_messages`.
#[derive(Clone)]
pub struct ShouldStopAfterTurnContext {
    pub message: AssistantMessage,
    pub tool_results: Vec<ToolResultMessage>,
    pub context: AgentContext,
    /// Messages returned by this invocation; prompts include initial prompts,
    /// continuations exclude prior context.
    pub new_messages: Vec<AgentMessage>,
}

pub type GetContinuationMessagesContext = ShouldStopAfterTurnContext;

#[cfg(test)]
mod context_messages_tests {
    use super::*;

    fn texts(m: &ContextMessages) -> Vec<String> {
        m.iter().map(|x| format!("{x:?}")).collect()
    }

    #[test]
    fn snapshot_shares_history_and_stays_isolated() {
        let mut state: ContextMessages =
            vec![AgentMessage::user("a"), AgentMessage::user("b")].into();
        state.freeze();
        let mut snap = state.clone();
        // Shared, not copied: both point at the same frozen segment.
        assert!(Arc::ptr_eq(&state.segments[0], &snap.segments[0]));
        state.push(AgentMessage::user("state-only"));
        let loop_only = AgentMessage::user("loop-only");
        snap.push(loop_only.clone());
        assert_eq!(state.len(), 3);
        assert_eq!(snap.len(), 3);
        assert_ne!(texts(&state), texts(&snap));
        assert_eq!(
            format!("{:?}", snap.last().unwrap()),
            format!("{loop_only:?}")
        );
    }

    #[test]
    fn last_mut_on_shared_segment_copies_on_write() {
        // Build each message once: `user()` stamps the current time, so a
        // second construction differs whenever the clock ticks in between.
        let x = AgentMessage::user("x");
        let y = AgentMessage::user("y");
        let mut a: ContextMessages = vec![x.clone()].into();
        a.freeze();
        let b = a.clone();
        *a.last_mut().unwrap() = y.clone();
        assert_eq!(format!("{:?}", b.last().unwrap()), format!("{x:?}"));
        assert_eq!(format!("{:?}", a.last().unwrap()), format!("{y:?}"));
    }

    #[test]
    fn make_contiguous_preserves_order_and_isolation() {
        let mut a: ContextMessages = vec![AgentMessage::user("1")].into();
        a.freeze();
        a.push(AgentMessage::user("2"));
        a.freeze();
        a.push(AgentMessage::user("3"));
        let b = a.clone();
        let before = texts(&a);
        let v = a.make_contiguous();
        assert_eq!(v.len(), 3);
        v.push(AgentMessage::user("4"));
        assert_eq!(texts(&b), before);
        assert_eq!(a.len(), 4);
        assert_eq!(a.to_vec().len(), 4);
        assert_eq!(a.segments, [] as [Arc<std::vec::Vec<AgentMessage>>; 0]);
        // Unshared single segment collapses without copying.
        let mut c: ContextMessages = vec![AgentMessage::user("z")].into();
        c.freeze();
        assert_eq!(c.make_contiguous().len(), 1);
        assert_eq!(c.into_vec().len(), 1);
    }
}
