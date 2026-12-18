//! The OS notification, through the platform's own command (no extra dependency).

use std::process::{Command, Stdio};

/// Show a desktop notification; a missing tool is only logged.
pub(super) fn show(title: &str, body: &str) {
    if cfg!(test) {
        return;
    }
    let mut command = command(title, body);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000);
    match command.spawn() {
        Ok(mut child) => {
            // Reap it without holding a thread of ours for the whole notification.
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        }
        Err(e) => tracing::debug!("could not show a notification: {e}"),
    }
}

#[cfg(target_os = "linux")]
fn command(title: &str, body: &str) -> Command {
    let mut c = Command::new("notify-send");
    c.args(["--app-name=Graft", "--icon=graft", "--", title, body]);
    c
}

#[cfg(target_os = "macos")]
fn command(title: &str, body: &str) -> Command {
    let quote = |s: &str| s.replace(['\\', '"'], " ");
    let mut c = Command::new("osascript");
    c.args([
        "-e",
        &format!(
            "display notification \"{}\" with title \"{}\"",
            quote(body),
            quote(title)
        ),
    ]);
    c
}

#[cfg(windows)]
fn command(title: &str, body: &str) -> Command {
    let quote = |s: &str| s.replace('\'', "''").replace(['\r', '\n'], " ");
    let script = format!(
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null; \
         $t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02); \
         $n = $t.GetElementsByTagName('text'); \
         $n.Item(0).AppendChild($t.CreateTextNode('{}')) | Out-Null; \
         $n.Item(1).AppendChild($t.CreateTextNode('{}')) | Out-Null; \
         $id = '{{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}}\\WindowsPowerShell\\v1.0\\powershell.exe'; \
         [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($id).Show([Windows.UI.Notifications.ToastNotification]::new($t))",
        quote(title),
        quote(body)
    );
    let mut c = Command::new("powershell");
    c.args(["-NoProfile", "-NonInteractive", "-Command", &script]);
    c
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn command(_: &str, _: &str) -> Command {
    Command::new("true")
}
