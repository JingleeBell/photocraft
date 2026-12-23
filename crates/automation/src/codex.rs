//! Image generation through the person's own Codex CLI, signed in with their ChatGPT plan.
//!
//! PhotoCraft never reads or forwards the sign-in: it runs `codex exec` and picks up the image
//! Codex saves under `$CODEX_HOME/generated_images/<thread id>/`. API keys are removed from the
//! child's environment, so a run draws on the plan and never bills an API account.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::AutomationError;

const TIMEOUT: Duration = Duration::from_secs(300);
const MAX_IMAGE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_EVENT_BYTES: u64 = 16 * 1024 * 1024;

/// Where the Codex CLI and its home folder are.
#[derive(Clone, Debug)]
pub struct CodexImages {
    program: PathBuf,
    home: PathBuf,
}

/// What one `codex exec --json` run reported.
#[derive(Debug, Default)]
struct Events {
    thread: Option<String>,
    failure: Option<String>,
}

impl CodexImages {
    pub fn new(program: PathBuf, home: PathBuf) -> Self {
        Self { program, home }
    }

    /// `codex` on PATH (or `PHOTOCRAFT_CODEX_BIN`) and `CODEX_HOME` (or `~/.codex`).
    pub fn from_env() -> Result<Self, AutomationError> {
        let program = std::env::var_os("PHOTOCRAFT_CODEX_BIN").map_or_else(default_program, PathBuf::from);
        let home = std::env::var_os("CODEX_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(|h| PathBuf::from(h).join(".codex")))
            .ok_or_else(|| AutomationError::Other("cannot find the Codex folder: set CODEX_HOME".into()))?;
        Ok(Self::new(program, home))
    }

    /// Generate one image for `prompt`. Blocks for as long as Codex works.
    pub fn generate(&self, prompt: &str, size: &str) -> Result<Vec<u8>, AutomationError> {
        let work = std::env::temp_dir().join(format!("photocraft-codex-{}", random_name()?));
        std::fs::create_dir(&work).map_err(|e| AutomationError::Io(e.to_string()))?;
        let result = self.run(&work, prompt, size);
        // Best effort: the folder is ours and Codex runs read-only in it.
        let _ = std::fs::remove_dir_all(&work);
        result
    }

    fn run(&self, work: &Path, prompt: &str, size: &str) -> Result<Vec<u8>, AutomationError> {
        let mut child = Command::new(&self.program)
            .args(["exec", "--json", "--sandbox", "read-only", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "-"])
            .current_dir(work)
            .env("CODEX_HOME", &self.home)
            .env_remove("OPENAI_API_KEY")
            .env_remove("CODEX_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| AutomationError::Other(format!("could not start Codex ({}): {e}. Install it and run `codex login`", self.program.display())))?;
        // The prompt goes through stdin, so it is never read as an option.
        if let Some(mut stdin) = child.stdin.take() {
            let request = format!(
                "$imagegen Generate exactly one image with the built-in image tool, size {size}. Do not run commands or edit files. Image description:\n{prompt}\n"
            );
            stdin.write_all(request.as_bytes()).map_err(|e| AutomationError::Io(e.to_string()))?;
        }
        let stdout = child.stdout.take().ok_or_else(|| AutomationError::Other("Codex gave no output".into()))?;
        let reader = std::thread::spawn(move || read_events(stdout));
        let started = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().map_err(|e| AutomationError::Io(e.to_string()))? {
                break status;
            }
            if started.elapsed() > TIMEOUT {
                let _ = child.kill();
                let _ = child.wait();
                return Err(AutomationError::Other("Codex took longer than 5 minutes and was stopped".into()));
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        let events = reader.join().map_err(|_| AutomationError::Other("could not read Codex's output".into()))?;
        if let Some(failure) = events.failure {
            return Err(AutomationError::Other(format!("Codex: {failure}")));
        }
        if !status.success() {
            return Err(AutomationError::Other(format!("Codex exited with {status}. Check that `codex login` is done with your ChatGPT account")));
        }
        let thread = events.thread.ok_or_else(|| AutomationError::Other("Codex did not report a thread id".into()))?;
        newest_image(&self.home.join("generated_images").join(thread))
    }
}

/// `codex`; on Windows the file on PATH, because npm installs `codex.cmd` and a bare name only
/// finds `.exe` files.
fn default_program() -> PathBuf {
    let found = cfg!(windows)
        .then(|| std::env::var_os("PATH"))
        .flatten()
        .and_then(|path| std::env::split_paths(&path).flat_map(|dir| ["codex.exe", "codex.cmd"].map(|n| dir.join(n))).find(|p| p.is_file()));
    found.unwrap_or_else(|| PathBuf::from("codex"))
}

fn random_name() -> Result<String, AutomationError> {
    let mut bytes = [0u8; 12];
    getrandom::fill(&mut bytes).map_err(|e| AutomationError::Other(e.to_string()))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

fn read_events(stdout: impl Read) -> Events {
    let mut events = Events::default();
    for line in BufReader::new(stdout.take(MAX_EVENT_BYTES)).lines().map_while(Result::ok) {
        let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
        match event["type"].as_str() {
            Some("thread.started") => {
                // Used as a folder name: only the characters an id has.
                events.thread = event["thread_id"]
                    .as_str()
                    .filter(|id| !id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'))
                    .map(str::to_owned);
            }
            Some("turn.failed") => events.failure = event["error"]["message"].as_str().map(|m| m.chars().take(500).collect()),
            _ => {}
        }
    }
    events
}

fn newest_image(dir: &Path) -> Result<Vec<u8>, AutomationError> {
    let none = || {
        AutomationError::Other("Codex finished without saving an image (the request may have been refused, or your plan has no image generation left)".into())
    };
    let newest = std::fs::read_dir(dir)
        .map_err(|_| none())?
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter(|e| matches!(e.path().extension().and_then(|x| x.to_str()), Some("png" | "jpg" | "jpeg" | "webp")))
        .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
        .ok_or_else(none)?;
    if newest.metadata().is_ok_and(|m| m.len() > MAX_IMAGE_BYTES) {
        return Err(AutomationError::BudgetExceeded("the generated image is larger than 64 MiB".into()));
    }
    std::fs::read(newest.path()).map_err(|e| AutomationError::Io(e.to_string()))
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    type Outcome = Result<(), Box<dyn std::error::Error>>;

    fn fake(dir: &Path, body: &str) -> std::io::Result<CodexImages> {
        let program = dir.join("codex");
        std::fs::write(&program, format!("#!/bin/sh\ncat >/dev/null\n{body}\n"))?;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755))?;
        Ok(CodexImages::new(program, dir.to_path_buf()))
    }

    #[test]
    fn reads_the_image_of_its_own_thread_and_reports_failures() -> Outcome {
        let dir = tempfile::tempdir()?;
        let ok = fake(
            dir.path(),
            r#"mkdir -p "$CODEX_HOME/generated_images/t1" && printf mine > "$CODEX_HOME/generated_images/t1/a.png"
printf '%s\n' '{"type":"thread.started","thread_id":"t1"}'"#,
        )?;
        assert_eq!(ok.generate("a cat", "1024x1024")?, b"mine");

        let failed = fake(dir.path(), r#"printf '%s\n' '{"type":"turn.failed","error":{"message":"usage limit"}}'; exit 1"#)?;
        assert!(failed.generate("a cat", "1024x1024").is_err_and(|e| e.to_string().contains("usage limit")));

        // An id that is not a plain name never becomes a path.
        let odd = fake(dir.path(), r#"printf '%s\n' '{"type":"thread.started","thread_id":"../.."}'"#)?;
        assert!(odd.generate("a cat", "1024x1024").is_err());
        Ok(())
    }
}
