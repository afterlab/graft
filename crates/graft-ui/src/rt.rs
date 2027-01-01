//! A small tokio runtime for the engine calls the panels make (run, scan, open a document). The UI
//! thread never blocks on them: a call is spawned here and its answer comes back through a channel
//! to a foreground task, which updates the view.

use gpui_kit::*;
use std::{future::Future, sync::OnceLock};

fn runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("graft-ui-calls")
            .enable_all()
            .build()
            .expect("the UI call runtime starts")
    })
}

/// Run `fut` off the UI thread; the answer arrives on the returned channel.
pub fn spawn<T: Send + 'static>(
    fut: impl Future<Output = T> + Send + 'static,
) -> async_channel::Receiver<T> {
    let (tx, rx) = async_channel::bounded(1);
    runtime().spawn(async move {
        tx.send(fut.await).await.ok();
    });
    rx
}

/// Run `fut` off the UI thread and hand its answer to `then` on the UI thread. `then` is not called when `fut` panics.
pub fn call<V: 'static, T: Send + 'static>(
    cx: &mut Context<V>,
    fut: impl Future<Output = T> + Send + 'static,
    then: impl FnOnce(&mut V, T, &mut Context<V>) + 'static,
) {
    let rx = spawn(fut);
    cx.spawn(async move |this, cx| {
        if let Ok(answer) = rx.recv().await {
            this.update(cx, |view, cx| then(view, answer, cx)).ok();
        }
    })
    .detach();
}
