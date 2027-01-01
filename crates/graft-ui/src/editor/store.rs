//! Where a document's session lives: in the editor itself (no engine attached), or in the engine's
//! document table, so the engine, the MCP server and the canvas all edit the same document. The
//! canvas reaches either through [`Store::with`]; an engine document is closed with its editor.

use super::Catalog;
use graft_core::{DocId, DocSource, EngineApi, LocalEngine};
use graft_graph::{GraphDoc, Session};
use std::{
    cell::RefCell,
    future::Future,
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Waker},
};

pub enum Store {
    Local(RefCell<Session>),
    Engine {
        engine: Arc<LocalEngine>,
        doc: DocId,
        /// Stands in when another client closed the document under the editor (the tab closes at the
        /// next engine event; until then the canvas keeps drawing an empty document instead of failing).
        spare: RefCell<Option<Session>>,
        catalog: Arc<Catalog>,
    },
}

/// The engine's document calls finish without waiting (they only take a lock), so one poll is
/// enough; a call that did wait would be a bug in the engine and reports an error instead.
fn ready<T>(fut: impl Future<Output = T>) -> Option<T> {
    match pin!(fut).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(v) => Some(v),
        Poll::Pending => None,
    }
}

impl Store {
    /// Opens `doc` in the engine as a new document and makes it the active one.
    pub fn open_in_engine(
        engine: &Arc<LocalEngine>,
        doc: GraphDoc,
        path: Option<std::path::PathBuf>,
        catalog: Arc<Catalog>,
    ) -> Result<Store, String> {
        let id = ready(engine.open_document(DocSource::Json { graph: doc }))
            .ok_or("the engine did not answer")?
            .map_err(|e| e.to_string())?;
        if let Some(path) = path {
            engine.with_session(&id, |s| s.mark_saved(path));
        }
        Ok(Store::Engine {
            engine: engine.clone(),
            doc: id,
            spare: RefCell::new(None),
            catalog,
        })
    }

    /// A store for a document that is already open in the engine (a client other than this canvas opened it).
    pub fn attach(engine: &Arc<LocalEngine>, doc: DocId, catalog: Arc<Catalog>) -> Option<Store> {
        engine.with_session(&doc, |_| ())?;
        Some(Store::Engine {
            engine: engine.clone(),
            doc,
            spare: RefCell::new(None),
            catalog,
        })
    }

    pub fn with<R>(&self, f: impl FnOnce(&mut Session) -> R) -> R {
        match self {
            Store::Local(session) => f(&mut session.borrow_mut()),
            Store::Engine {
                engine,
                doc,
                spare,
                catalog,
            } => {
                let mut f = Some(f);
                if let Some(r) = engine.with_session(doc, |s| (f.take().expect("called once"))(s)) {
                    return r;
                }
                let mut spare = spare.borrow_mut();
                let specs: Arc<dyn graft_graph::SpecSource> = catalog.clone();
                let session = spare.get_or_insert_with(|| {
                    Session::new(GraphDoc::new("Closed"), specs, Arc::new(super::DocModels)).0
                });
                (f.take().expect("the engine did not call it"))(session)
            }
        }
    }

    /// One edit of the window, with the settings that fit a new model and the assets a text names, in the same undo step.
    pub fn apply(
        &self,
        tx: graft_graph::Transaction,
    ) -> Result<graft_graph::Applied, graft_graph::EditError> {
        let engine = match self {
            Store::Engine { engine, .. } => Some(engine.clone()),
            Store::Local(_) => None,
        };
        self.with(|s| {
            let tx = s.with_fitting(tx);
            let tx = match engine {
                Some(engine) => engine.bind_assets(s, tx),
                None => tx,
            };
            s.apply(tx, graft_graph::Origin::Ui, None)
        })
    }

    /// The catalog a stand-in session types against (an engine document follows the engine's
    /// registry by itself; a local session keeps the specs it was opened with).
    pub fn set_catalog(&mut self, next: Arc<Catalog>) {
        if let Store::Engine { catalog, .. } = self {
            *catalog = next;
        }
    }

    /// The engine document this store is, if it is one.
    pub fn doc_id(&self) -> Option<&DocId> {
        match self {
            Store::Engine { doc, .. } => Some(doc),
            Store::Local(_) => None,
        }
    }

    /// Its state now needs no recovery file: saved, or given up.
    pub fn forget_recovery(&self) {
        if let Store::Engine { engine, doc, .. } = self {
            engine.forget_recovery(doc);
        }
    }

    /// The tab became the one on screen (the MCP default target follows).
    pub fn activate(&self) {
        if let Store::Engine { engine, doc, .. } = self
            && let Err(e) = engine.set_active_document(doc)
        {
            tracing::warn!("could not make document {doc:?} the active one: {e}");
        }
    }
}

impl Drop for Store {
    /// The document goes with its editor. Unsaved changes nobody gave up stay in the recovery folder: the window
    /// may go because the desktop session does.
    fn drop(&mut self) {
        if let Store::Engine { engine, doc, .. } = self {
            match engine.release_document(doc) {
                // Another client closed it first (its tab is closing because of that).
                Ok(()) | Err(graft_core::CoreError::UnknownDocument { .. }) => {}
                Err(e) => tracing::warn!("could not close document {doc:?}: {e}"),
            }
        }
    }
}
