//! `omp-rs <subcommand>` — standalone subcommands operating on data omp-rs
//! already has (model catalog, session usage stats, settings, on-disk session
//! maintenance, session HTML export, provider login/logout), mirroring the TS `omp
//! models|stats|config|gc` CLI surface and the `omp --export <file>` launch
//! flag.

pub mod agent_merge;
pub mod collab;
pub mod config;
/// `omt daemon` needs Unix sockets; not built on Windows.
#[cfg(unix)]
pub mod daemon;
pub mod export;
pub mod gc;
pub mod hub;
pub mod hub_mcp;
pub mod judge_sessions;
#[cfg(unix)]
pub mod laya_serve;
pub mod login;
pub mod models;
pub mod review;
pub mod serve_collab;
pub mod stats;
pub mod stats_judge;
pub mod usage_broker;
pub mod web;

/// Subcommands this module implements.
#[must_use]
pub fn known(name: &str) -> bool {
    let known = matches!(
        name,
        "models"
            | "stats"
            | "config"
            | "gc"
            | "export"
            | "judge-sessions"
            | "laya-serve"
            | "login"
            | "logout"
            | "collab"
            | "serve-collab"
            | "web"
            | "hub"
            | "agent-merge"
            | "review"
            | "attach"
    );
    #[cfg(unix)]
    let known = known || name == "daemon";
    known
}

/// Dispatch `omp-rs <name> <args>`; `args` excludes the subcommand token.
/// Returns the process exit code.
///
/// # Errors
/// Whatever the subcommand handler reports (parse or data errors).
pub fn run(name: &str, args: &[String]) -> anyhow::Result<i32> {
    match name {
        "models" => models::run(args),
        "stats" => stats::run(args),
        "config" => config::run(args),
        "gc" => gc::run(args),
        "export" => export::run(args),
        "judge-sessions" => judge_sessions::run(args),
        #[cfg(unix)]
        "laya-serve" => laya_serve::run(args),
        #[cfg(not(unix))]
        "laya-serve" => {
            anyhow::bail!("laya-serve requires Unix; Laya runs in-process on this platform")
        }
        "login" => login::run_login(args),
        "logout" => login::run_logout(args),
        "collab" => collab::run(args),
        "serve-collab" => serve_collab::run(args),
        "web" => web::run(args),
        "hub" => hub::run(args),
        "agent-merge" => agent_merge::run(args),
        "review" => review::run(args),
        "attach" => crate::attach::run(args),
        #[cfg(unix)]
        "daemon" => daemon::run(args),
        _ => anyhow::bail!("unknown subcommand: {name}"),
    }
}
