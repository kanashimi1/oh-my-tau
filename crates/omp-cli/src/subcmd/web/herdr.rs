//! Loopback Herdr integration: roster, journals, prompts and hub attachments.
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use omp_session::index::{EntryKind, SessionIndex};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::AsyncReadExt as _;
use tokio::process::Command;
use tokio::sync::Mutex;

const MAX_OUTPUT: u64 = 4 * 1024 * 1024;
const TTL: Duration = Duration::from_secs(4);

type HistoryCacheEntry = (PathBuf, u64, Option<std::time::SystemTime>, HistoryPage);
type ModelCacheEntry = (u64, Option<std::time::SystemTime>, Option<String>);

#[derive(Default)]
pub(super) struct Roster {
    cache: Mutex<Option<(Instant, Snapshot)>>,
    // Indexing journals uses blocking I/O. Limit it independently of roster polls.
    history: Mutex<Option<HistoryCacheEntry>>,
    // Restored Herdr processes initially omit tokens.model. Remember the
    // journal-derived model until that journal changes instead of reindexing
    // every restored session on each five-second sidebar refresh.
    models: Mutex<HashMap<PathBuf, ModelCacheEntry>>,
}

#[derive(Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Snapshot {
    agents: Vec<Row>,
    names_available: bool,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Row {
    pane_id: String,
    workspace: String,
    cwd: String,
    title: String,
    model: String,
    status: String,
    state_change_seq: u64,
    address: Option<String>,
    session_file: Option<String>,
    hub_agent_id: Option<String>,
}

#[derive(Deserialize)]
struct Pane {
    #[serde(rename = "pane_id")]
    id: String,
    workspace_id: String,
    #[serde(default)]
    cwd: String,
    agent: Option<String>,
    agent_status: String,
    #[serde(default)]
    state_change_seq: u64,
    terminal_title_stripped: Option<String>,
    agent_session: Option<Session>,
    #[serde(default)]
    tokens: HashMap<String, String>,
}

#[derive(Deserialize)]
struct Session {
    kind: String,
    value: String,
}

#[derive(Deserialize)]
struct Space {
    workspace_id: String,
    label: String,
}

#[derive(Deserialize)]
struct NamedSpace {
    addresses: Vec<Address>,
}

#[derive(Deserialize)]
struct Address {
    pane_id: Option<String>,
    alias: String,
    pane_type: String,
    retired: bool,
}

impl Roster {
    pub(super) async fn snapshot(&self) -> Snapshot {
        let mut cache = self.cache.lock().await;
        if let Some((_, value)) = cache.as_ref().filter(|(time, _)| time.elapsed() < TTL) {
            return value.clone();
        }
        let mut value = collect().await;
        self.restore_models(&mut value).await;
        *cache = Some((Instant::now(), value.clone()));
        value
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum HistoryError {
    Unavailable,
    TooLarge,
    Invalid,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct HistoryPage {
    messages: Vec<Value>,
    before: Option<u64>,
    omitted: bool,
    offsets: Vec<u64>,
    tokens: JournalTokens,
    model: Option<String>,
    thinking_level: Option<String>,
    ultra: Option<String>,
}

impl Roster {
    async fn restore_models(&self, snapshot: &mut Snapshot) {
        let resume_sources = resumed_session_sources();
        let mut used = HashSet::new();
        let mut cache = self.models.lock().await;
        for row in &mut snapshot.agents {
            let Some(declared) = row.session_file.as_deref().map(PathBuf::from) else {
                continue;
            };
            // During Herdr session restore the advertised fresh journal may
            // not exist yet: omt is actually reading the --resume source.
            // Use it only when exactly one resumed process owns this cwd.
            let path = if declared.is_file() {
                declared.clone()
            } else {
                resume_sources
                    .get(Path::new(&row.cwd))
                    .and_then(|candidates| select_resume_source(candidates, &row.title))
                    .map_or_else(|| declared.clone(), |source| source.path.clone())
            };
            if path != declared {
                // History and the selected panel must follow the journal that
                // the resumed process actually opened, not a placeholder that
                // may never be created.
                row.session_file = Some(path.to_string_lossy().into_owned());
            }
            if !matches!(row.model.as_str(), "" | "omp" | "omt") {
                continue;
            }
            used.insert(path.clone());
            let Ok(meta) = tokio::fs::metadata(&path).await else {
                continue;
            };
            let stamp = (meta.len(), meta.modified().ok());
            if let Some((_, _, model)) = cache
                .get(&path)
                .filter(|(len, mtime, _)| (*len, *mtime) == stamp)
            {
                if let Some(model) = model {
                    row.model.clone_from(model);
                }
                continue;
            }
            let job_path = path.clone();
            let model = tokio::task::spawn_blocking(move || read_history(&job_path, None))
                .await
                .ok()
                .and_then(Result::ok)
                .and_then(|page| page.model);
            if let Some(model) = &model {
                row.model.clone_from(model);
            }
            cache.insert(path, (stamp.0, stamp.1, model));
        }
        cache.retain(|path, _| used.contains(path));
    }

    pub(super) async fn history(
        &self,
        pane: &str,
        before: Option<u64>,
    ) -> Result<HistoryPage, HistoryError> {
        // Only resolve pane IDs from Herdr; never accept a file path from the browser.
        let path = self
            .snapshot()
            .await
            .agents
            .into_iter()
            .find(|row| row.pane_id == pane)
            .and_then(|row| row.session_file)
            .map(PathBuf::from)
            .ok_or(HistoryError::Unavailable)?;
        let mut cache = self.history.lock().await;
        let meta = tokio::fs::metadata(&path)
            .await
            .map_err(|_| HistoryError::Unavailable)?;
        let stamp = (meta.len(), meta.modified().ok());
        if before.is_none() {
            if let Some((_, _, _, history)) = cache
                .as_ref()
                .filter(|(p, len, mtime, _)| p == &path && (*len, *mtime) == stamp)
            {
                return Ok(history.clone());
            }
        }
        let job_path = path.clone();
        let history = tokio::task::spawn_blocking(move || read_history(&job_path, before))
            .await
            .map_err(|_| HistoryError::Invalid)??;
        if before.is_none() {
            *cache = Some((path, stamp.0, stamp.1, history.clone()));
        }
        Ok(history)
    }
}

#[derive(Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct JournalTokens {
    input: u64,
    output: u64,
    cache_read: u64,
    cache_write: u64,
    reported: bool,
}

#[allow(clippy::too_many_lines)] // one pass over the journal in record order; the arms read top to bottom
fn read_history(path: &Path, before: Option<u64>) -> Result<HistoryPage, HistoryError> {
    const MAX_JOURNAL: u64 = 256 * 1024 * 1024;
    const PAGE_BYTES: u64 = 4 * 1024 * 1024;
    const PAGE_MESSAGES: usize = 96;
    if !path.is_absolute() || path.extension().is_none_or(|ext| ext != "jsonl") {
        return Err(HistoryError::Unavailable);
    }
    let metadata = std::fs::metadata(path).map_err(|_| HistoryError::Unavailable)?;
    if !metadata.is_file() {
        return Err(HistoryError::Unavailable);
    }
    if metadata.len() > MAX_JOURNAL {
        return Err(HistoryError::TooLarge);
    }
    let index = SessionIndex::load(path).map_err(|_| HistoryError::Invalid)?;
    if index.invalid_header {
        return Err(HistoryError::Invalid);
    }
    let mut page = Vec::new();
    let mut bytes = 0;
    let mut omitted = false;
    let mut cursor = None;
    let mut has_more = false;
    let branch = index.branch();
    let bookkeeping: Vec<u32> = branch
        .iter()
        .copied()
        .filter(|&i| {
            matches!(
                index.refs[i as usize].kind,
                EntryKind::ModelChange | EntryKind::ThinkingLevelChange
            )
        })
        .collect();
    let mut model = None;
    let mut thinking_level = None;
    let mut ultra = None;
    index
        .for_each_line(path, &bookkeeping, |entry, raw| {
            let Ok(value) = serde_json::from_str::<Value>(raw) else {
                return Ok(());
            };
            if entry.kind == EntryKind::ModelChange {
                if value
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("default")
                    == "default"
                {
                    model = value
                        .get("model")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
            } else {
                thinking_level = value
                    .get("thinkingLevel")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                ultra = value
                    .get("ultra")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
            }
            Ok(())
        })
        .map_err(|_| HistoryError::Invalid)?;
    for &i in branch.iter().rev() {
        let entry = &index.refs[i as usize];
        if entry.kind != EntryKind::Message || before.is_some_and(|end| entry.offset >= end) {
            continue;
        }
        let len = u64::from(entry.len);
        if page.len() == PAGE_MESSAGES || (len <= PAGE_BYTES && bytes + len > PAGE_BYTES) {
            has_more = true;
            break;
        }
        cursor = Some(entry.offset);
        if len > PAGE_BYTES {
            omitted = true;
            continue;
        }
        bytes += len;
        page.push(i);
    }
    page.reverse();
    let mut offsets = Vec::new();
    let messages = index
        .load_branch(path, &page, true)
        .map_err(|_| HistoryError::Invalid)?
        .into_iter()
        .zip(&page)
        .filter_map(|(line, i)| {
            let message = line.value?.get_mut("message").map(Value::take)?;
            offsets.push(index.refs[*i as usize].offset);
            Some(message)
        })
        .collect();
    let mut tokens = JournalTokens::default();
    if before.is_none() {
        // Read only message entries; compute totals independently of pagination.
        for batch in branch
            .iter()
            .copied()
            .filter(|i| {
                index.refs[*i as usize].kind == EntryKind::Message
                    && u64::from(index.refs[*i as usize].len) <= PAGE_BYTES
            })
            .collect::<Vec<_>>()
            .chunks(16)
        {
            let entries = index
                .load_branch(path, batch, true)
                .map_err(|_| HistoryError::Invalid)?;
            for message in entries
                .iter()
                .filter_map(|line| line.value.as_ref()?.get("message"))
            {
                if message["role"] != "assistant" {
                    continue;
                }
                let Some(usage) = message.get("usage").filter(|v| v.is_object()) else {
                    continue;
                };
                let get = |key: &str| usage[key].as_u64().unwrap_or(0);
                tokens.reported = true;
                tokens.input = tokens.input.saturating_add(get("input"));
                tokens.output = tokens.output.saturating_add(get("output"));
                tokens.cache_read = tokens.cache_read.saturating_add(get("cacheRead"));
                tokens.cache_write = tokens.cache_write.saturating_add(get("cacheWrite"));
            }
        }
    }
    Ok(HistoryPage {
        messages,
        before: cursor.filter(|_| has_more),
        omitted,
        offsets,
        tokens,
        model,
        thinking_level,
        ultra,
    })
}

#[derive(Debug)]
pub(super) enum LiveError {
    Unavailable,
    Rejected,
    Unknown,
}

impl Roster {
    /// Open a terminal client of an already running hub agent, never another
    /// writer of its session. Use a fresh tab in Herdr's active workspace so
    /// existing panes keep their size and focus.
    pub(super) async fn open_attachment(
        &self,
        exe: &Path,
        addr: SocketAddr,
        cwd: &Path,
        id: &str,
    ) -> Result<String, &'static str> {
        let bin = herdr_path().ok_or("Herdr is not installed")?;
        let exe = exe.to_str().ok_or("Unsupported OMT executable path")?;
        let cwd = cwd.to_str().ok_or("Unsupported working directory")?;
        // The tab is opened by Herdr's server, so the pane would otherwise
        // inherit *that* process's environment. The client must look for the
        // hub's agents where this hub keeps them: pass its own locations.
        let pass_env = [
            "HOME",
            "OMP_AGENT_DIR",
            "XDG_STATE_HOME",
            "XDG_DATA_HOME",
            "OMP_AUTH_BROKER_URL",
        ];
        let mut inherited: Vec<String> = Vec::new();
        for name in pass_env {
            if let Some(value) = std::env::var_os(name).and_then(|v| v.into_string().ok()) {
                inherited.push(format!("{name}={value}"));
            }
        }
        let hub_url = format!("OMT_HUB_URL=http://{addr}");
        let omt_bin = format!("TAU_OMT_BIN={exe}");
        let agent_id = format!("TAU_AGENT_ID={id}");
        let mut args: Vec<&str> = vec![
            "tab",
            "create",
            "--no-focus",
            "--label",
            "Tau",
            "--cwd",
            cwd,
            "--env",
            &hub_url,
            "--env",
            &omt_bin,
            "--env",
            &agent_id,
            // Herdr's terminal does not answer the kitty keyboard query,
            // and the TUI's probe aborts start-up on a timeout instead of
            // falling back (omp-tui render.rs). The documented opt-out
            // keeps the attached client alive in the pane.
            "--env",
            "OMP_TUI_KITTY_KEYS=0",
        ];
        for value in &inherited {
            args.extend(["--env", value.as_str()]);
        }
        let tab = command(&bin, &args, &bin)
            .await
            .ok_or("Herdr could not open a tab. Is Herdr running?")?;
        let pane = tab
            .pointer("/result/root_pane/pane_id")
            .and_then(Value::as_str)
            .ok_or("Herdr did not return a pane ID")?;
        // Fixed shell text; paths and arguments are passed as values through
        // the new pane's environment, not interpolated into its shell input.
        if command_output(
            &bin,
            &[
                "pane",
                "run",
                pane,
                r#"exec "$TAU_OMT_BIN" attach "$TAU_AGENT_ID""#,
            ],
            &bin,
        )
        .await
        .is_none()
        {
            let _ = command_output(&bin, &["pane", "close", pane], &bin).await;
            return Err("Could not start the OMT client in Herdr");
        }
        // Tag the view by agent ID, not journal path (which can change on
        // /new, /resume and /fork without changing the attached agent).
        let _ = command_output(
            &bin,
            &[
                "pane",
                "report-metadata",
                pane,
                "--source",
                "tau-desktop",
                "--token",
                &format!("tau-agent={id}"),
            ],
            &bin,
        )
        .await;
        *self.cache.lock().await = None;
        Ok(pane.to_owned())
    }

    async fn live_bin(&self, pane: &str) -> Result<PathBuf, LiveError> {
        if !self
            .snapshot()
            .await
            .agents
            .iter()
            .any(|row| row.pane_id == pane)
        {
            return Err(LiveError::Unavailable);
        }
        herdr_path().ok_or(LiveError::Unavailable)
    }

    pub(super) async fn prompt(&self, pane: &str, text: &str) -> Result<(), LiveError> {
        let bin = self.live_bin(pane).await?;
        // Explicit user chat, not an automated dispatch. Herdr validates the
        // foreground process as an agent before submitting (never a shell).
        let result = tokio::time::timeout(Duration::from_secs(10), async {
            Command::new(&bin)
                .args(["agent", "prompt", pane, text])
                .stdin(Stdio::null())
                .kill_on_drop(true)
                .output()
                .await
        })
        .await
        .map_err(|_| LiveError::Unknown)?
        .map_err(|_| LiveError::Unavailable)?;
        if result.status.success() {
            return Ok(());
        }
        let rejected = [&result.stdout, &result.stderr].iter().any(|bytes| {
            serde_json::from_slice::<Value>(bytes).is_ok_and(|v| {
                matches!(
                    v.pointer("/error/code").and_then(Value::as_str),
                    Some("agent_blocked" | "agent_not_ready" | "agent_not_found")
                )
            })
        });
        Err(if rejected {
            LiveError::Rejected
        } else {
            LiveError::Unknown
        })
    }

    pub(super) async fn activity(&self, pane: &str) -> Result<String, LiveError> {
        let bin = self.live_bin(pane).await?;
        let text = command_output(
            &bin,
            &[
                "agent", "read", pane, "--source", "recent", "--lines", "160", "--format", "text",
            ],
            &bin,
        )
        .await
        .ok_or(LiveError::Unavailable)?;
        Ok(String::from_utf8_lossy(&text).into_owned())
    }
}

fn herdr_path() -> Option<PathBuf> {
    crate::features::browser::find_on_path("herdr").or_else(|| {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|path| path.join(".local/bin/herdr"))
            .filter(|path| path.is_file())
    })
}

/// The Herdr binary the hub hands to a spawned agent (`bind_herdr_pane`).
pub(super) fn herdr_bin() -> Option<PathBuf> {
    herdr_path()
}

async fn command(bin: &Path, args: &[&str], herdr: &Path) -> Option<Value> {
    serde_json::from_slice(&command_output(bin, args, herdr).await?).ok()
}

async fn command_output(bin: &Path, args: &[&str], herdr: &Path) -> Option<Vec<u8>> {
    tokio::time::timeout(Duration::from_secs(3), async {
        let mut child = Command::new(bin)
            .args(args)
            .env("HERDR_BIN_PATH", herdr)
            // The hub may itself run inside a pane (started from Herdr). Only
            // the socket is inherited; pane identity is not, or every tab the
            // hub opens would be addressed as the hub's own pane.
            .env_remove("HERDR_PANE_ID")
            .env_remove("HERDR_TAB_ID")
            .env_remove("HERDR_WORKSPACE_ID")
            .env_remove("HERDR_ENV")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .ok()?;
        let mut bytes = Vec::new();
        child
            .stdout
            .take()?
            .take(MAX_OUTPUT + 1)
            .read_to_end(&mut bytes)
            .await
            .ok()?;
        if bytes.len() as u64 > MAX_OUTPUT || !child.wait().await.ok()?.success() {
            return None;
        }
        Some(bytes)
    })
    .await
    .ok()
    .flatten()
}

fn take_rows<T: serde::de::DeserializeOwned>(
    response: Option<Value>,
    pointers: &str,
) -> Option<Vec<T>> {
    serde_json::from_value(response?.pointer_mut(pointers)?.take()).ok()
}

async fn collect() -> Snapshot {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let Some(herdr) = herdr_path() else {
        return Snapshot::default();
    };
    let (panes, spaces) = tokio::join!(
        command(&herdr, &["agent", "list"], &herdr),
        command(&herdr, &["workspace", "list"], &herdr),
    );
    let panes = take_rows::<Pane>(panes, "/result/agents").unwrap_or_default();
    let Some(first) = panes.first() else {
        return Snapshot::default();
    };
    let spaces = take_rows::<Space>(spaces, "/result/workspaces").unwrap_or_default();
    let state = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|| home.map(|path| path.join(".local/state")))
        .map(|path| path.join("herdr/plugins/namedrop"));
    let names = if let Some(state) = state.filter(|path| path.join("runtime/namedrop").is_file()) {
        if let Some(state_arg) = state.to_str() {
            take_rows::<NamedSpace>(
                command(
                    &state.join("runtime/namedrop"),
                    &[
                        "--plugin-state",
                        state_arg,
                        "address",
                        "list",
                        "--input-json",
                        r#"{"workspaces":"all"}"#,
                        "--herdr-workspace",
                        &first.workspace_id,
                    ],
                    &herdr,
                )
                .await,
                "/data/workspaces",
            )
        } else {
            None
        }
    } else {
        None
    };
    merge(panes, spaces, names)
}

#[derive(Clone)]
struct ResumeSource {
    path: PathBuf,
    title: Option<String>,
}

fn select_resume_source<'a>(
    candidates: &'a [ResumeSource],
    title: &str,
) -> Option<&'a ResumeSource> {
    if candidates.len() == 1 {
        return candidates.first();
    }
    let mut matching: Vec<_> = candidates
        .iter()
        .filter(|candidate| candidate.title.as_deref() == Some(title))
        .collect();
    (matching.len() == 1).then(|| matching.remove(0))
}

#[cfg(target_os = "linux")]
fn journal_title(path: &Path) -> Option<String> {
    use std::io::Read as _;
    let file = std::fs::File::open(path).ok()?;
    let mut head = Vec::new();
    file.take(64 * 1024).read_to_end(&mut head).ok()?;
    String::from_utf8_lossy(&head).lines().find_map(|line| {
        let value: Value = serde_json::from_str(line).ok()?;
        matches!(
            value.get("type").and_then(Value::as_str),
            Some("title" | "title_change")
        )
        .then(|| {
            value
                .get("title")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .flatten()
    })
}

#[cfg(target_os = "linux")]
fn resumed_session_sources() -> HashMap<PathBuf, Vec<ResumeSource>> {
    let mut candidates: HashMap<PathBuf, HashMap<PathBuf, Option<String>>> = HashMap::new();
    for entry in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        if !entry
            .file_name()
            .to_string_lossy()
            .chars()
            .all(|c| c.is_ascii_digit())
        {
            continue;
        }
        let root = entry.path();
        let Ok(cmdline) = std::fs::read(root.join("cmdline")) else {
            continue;
        };
        let args: Vec<&[u8]> = cmdline
            .split(|byte| *byte == 0)
            .filter(|a| !a.is_empty())
            .collect();
        let resume = args.iter().enumerate().find_map(|(i, arg)| {
            arg.strip_prefix(b"--resume=").or_else(|| {
                (*arg == b"--resume")
                    .then(|| args.get(i + 1).copied())
                    .flatten()
            })
        });
        let (Some(resume), Ok(cwd)) = (resume, std::fs::read_link(root.join("cwd"))) else {
            continue;
        };
        let resume = PathBuf::from(String::from_utf8_lossy(resume).into_owned());
        if resume.is_absolute() && resume.extension().is_some_and(|ext| ext == "jsonl") {
            let title = journal_title(&resume);
            candidates.entry(cwd).or_default().insert(resume, title);
        }
    }
    candidates
        .into_iter()
        .map(|(cwd, paths)| {
            (
                cwd,
                paths
                    .into_iter()
                    .map(|(path, title)| ResumeSource { path, title })
                    .collect(),
            )
        })
        .collect()
}

#[cfg(not(target_os = "linux"))]
fn resumed_session_sources() -> HashMap<PathBuf, Vec<ResumeSource>> {
    HashMap::new()
}

fn merge(panes: Vec<Pane>, spaces: Vec<Space>, names: Option<Vec<NamedSpace>>) -> Snapshot {
    let names_available = names.is_some();
    let mut aliases: HashMap<String, String> = HashMap::new();
    for address in names
        .into_iter()
        .flatten()
        .flat_map(|space| space.addresses)
    {
        if !address.retired && address.pane_type == "agent" && !address.alias.is_empty() {
            if let Some(id) = address.pane_id {
                aliases.insert(id, format!("@{}", address.alias));
            }
        }
    }
    let spaces: HashMap<_, _> = spaces
        .into_iter()
        .map(|space| (space.workspace_id, space.label))
        .collect();
    let agents = panes.into_iter().map(|pane| {
        // Herdr commonly prefixes the model with a Nerd Font provider glyph.
        let model = pane.tokens.get("model").map(|model| {
            model.trim_start_matches(|c: char| c.is_whitespace() || matches!(c as u32, 0xe000..=0xf8ff | 0xf0000..=0xffffd | 0x0010_0000..=0x0010_fffd)).to_owned()
        }).filter(|model| !model.is_empty()).or(pane.agent).unwrap_or_default();
        Row {
            address: aliases.remove(&pane.id),
            title: pane.terminal_title_stripped.unwrap_or_default().trim_start_matches("τ > ").to_owned(),
            workspace: spaces.get(&pane.workspace_id).cloned().unwrap_or(pane.workspace_id),
            cwd: pane.cwd,
            pane_id: pane.id,
            model,
            status: pane.agent_status,
            state_change_seq: pane.state_change_seq,
            session_file: pane.agent_session.filter(|session| session.kind == "path").map(|session| session.value),
            hub_agent_id: pane.tokens.get("tau-agent").cloned(),
        }
    }).collect();
    Snapshot {
        agents,
        names_available,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn history_pages_the_active_branch_without_writing_to_the_file() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("session.jsonl");
        let mut file = std::fs::File::create(&path).unwrap();
        writeln!(file, "{}", json!({"type":"session","id":"session"})).unwrap();
        writeln!(
            file,
            "{}",
            json!({"type":"message","id":"abandoned","message":{"content":"skip"}})
        )
        .unwrap();
        writeln!(
            file,
            "{}",
            json!({"type":"model_change","id":"model","model":"kimi-code/k3.1-pro-highspeed"})
        )
        .unwrap();
        writeln!(file, "{}", json!({"type":"thinking_level_change","id":"thinking","parentId":"model","thinkingLevel":"high","configured":"high"})).unwrap();
        for i in 0..100 {
            let parent = Some(if i > 0 {
                (i - 1).to_string()
            } else {
                "thinking".to_owned()
            });
            writeln!(file, "{}", json!({"type":"message","id":i.to_string(),"parentId":parent,"message":{"role":"user","content":i}})).unwrap();
        }
        drop(file);
        let original = std::fs::read(&path).unwrap();
        let latest = read_history(&path, None).unwrap();
        assert_eq!(latest.messages.len(), 96);
        assert_eq!(
            latest.model.as_deref(),
            Some("kimi-code/k3.1-pro-highspeed")
        );
        assert_eq!(latest.thinking_level.as_deref(), Some("high"));
        assert_eq!(latest.messages[0]["content"], 4);
        let older = read_history(&path, Some(latest.before.unwrap())).unwrap();
        assert_eq!(
            older
                .messages
                .iter()
                .map(|m| m["content"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        assert!(older.before.is_none());
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }

    #[test]
    fn disambiguates_resume_journals_by_the_pane_title() {
        let candidates = vec![
            ResumeSource {
                path: PathBuf::from("/a.jsonl"),
                title: Some("first".into()),
            },
            ResumeSource {
                path: PathBuf::from("/b.jsonl"),
                title: Some("second".into()),
            },
        ];
        assert!(select_resume_source(&candidates, "missing").is_none());
        assert_eq!(
            select_resume_source(&candidates, "second").map(|s| s.path.as_path()),
            Some(Path::new("/b.jsonl"))
        );
    }

    #[tokio::test]
    #[allow(clippy::disallowed_methods)] // the test macro drives the future through `Runtime::block_on`
    async fn restores_missing_roster_models_from_session_journals() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("session.jsonl");
        let mut file = std::fs::File::create(&path).unwrap();
        writeln!(file, "{}", json!({"type":"session","id":"session"})).unwrap();
        writeln!(
            file,
            "{}",
            json!({"type":"model_change","id":"model","model":"zai/glm-5.3"})
        )
        .unwrap();
        drop(file);
        let mut snapshot = Snapshot {
            agents: vec![Row {
                pane_id: "w5:p1".into(),
                workspace: "w5".into(),
                cwd: "/tmp".into(),
                title: "agent".into(),
                model: "omp".into(),
                status: "idle".into(),
                state_change_seq: 1,
                address: None,
                session_file: Some(path.to_string_lossy().into_owned()),
                hub_agent_id: None,
            }],
            names_available: false,
        };
        let roster = Roster::default();
        roster.restore_models(&mut snapshot).await;
        assert_eq!(snapshot.agents[0].model, "zai/glm-5.3");
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        writeln!(
            file,
            "{}",
            json!({"type":"model_change","id":"model2","parentId":"model","model":"kimi-code/k3.1-pro"})
        )
        .unwrap();
        drop(file);
        // A fresh Herdr poll again lacks tokens.model; this is not a
        // continuation of the previously enriched Snapshot.
        snapshot.agents[0].model = "omp".into();
        roster.restore_models(&mut snapshot).await;
        assert_eq!(snapshot.agents[0].model, "kimi-code/k3.1-pro");
    }

    #[test]
    fn joins_only_attached_agent_addresses_by_full_pane_id() {
        let panes = serde_json::from_value(json!([
            { "pane_id": "w5:p1", "workspace_id": "w5", "agent_status": "working", "tokens": {"model": "\u{f5e0} k3.1-pro"} },
            { "pane_id": "w6:p1", "workspace_id": "w6", "agent_status": "blocked" }
        ])).unwrap();
        let names = serde_json::from_value(json!([{"addresses": [
            {"pane_id": "w5:p1", "alias": "actor", "pane_type": "agent", "retired": false},
            {"pane_id": "w6:p1", "alias": "shell", "pane_type": "terminal", "retired": false},
            {"pane_id": "w6:p1", "alias": "old", "pane_type": "agent", "retired": true},
            {"pane_id": null, "alias": "detached", "pane_type": "agent", "retired": false}
        ]}]))
        .unwrap();
        let result = merge(panes, vec![], Some(names));
        assert_eq!(result.agents[0].address.as_deref(), Some("@actor"));
        assert_eq!(result.agents[0].model, "k3.1-pro");
        assert_eq!(result.agents[1].address, None);
        assert_eq!(result.agents[1].status, "blocked");
    }
}
