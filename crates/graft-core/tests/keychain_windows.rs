//! The real Windows Credential Manager, once, in CI (Windows only; other systems have no test here, their
//! keychain is a user session service a CI runner does not have). Everything uses a throwaway service name and
//! account names made for this run, and deletes them at the end, also when an assertion fails.
#![cfg(windows)]

use graft_core::CredentialStore;
use graft_core::variables::Variables;
use std::sync::Arc;

const SERVICE: &str = "graft-ci-throwaway";

/// Removes what a run saved, whatever happened.
struct Cleanup(Vec<String>);

impl Drop for Cleanup {
    fn drop(&mut self) {
        let store = CredentialStore::new(SERVICE);
        for account in &self.0 {
            let _ = store.delete(account);
        }
    }
}

fn unique(tag: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{tag}-{}-{nanos}", std::process::id())
}

#[test]
fn the_credential_manager_stores_replaces_and_deletes_a_secret() {
    let store = CredentialStore::new(SERVICE);
    let account = unique("round-trip");
    let _cleanup = Cleanup(vec![account.clone()]);
    assert_eq!(store.get(&account).unwrap(), None, "nothing there yet");
    store.set(&account, "first-value-ß-灯").unwrap();
    assert_eq!(
        store.get(&account).unwrap().as_deref(),
        Some("first-value-ß-灯")
    );
    store.set(&account, "second-value").unwrap();
    assert_eq!(
        store.get(&account).unwrap().as_deref(),
        Some("second-value")
    );
    assert!(store.delete(&account).unwrap(), "an entry was removed");
    assert_eq!(store.get(&account).unwrap(), None, "gone");
    assert!(!store.delete(&account).unwrap(), "nothing left to remove");
}

#[test]
fn a_variables_secret_lives_in_the_keychain_and_never_in_the_file() {
    let dir = std::env::temp_dir().join(unique("graft-keychain-vars"));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("variables.toml");
    let name = format!("CI_THROWAWAY_{}", std::process::id());
    let _cleanup = Cleanup(vec![format!("variable:{name}")]);
    let vars = Variables::new(file.clone(), Arc::new(CredentialStore::new(SERVICE)));
    vars.set_secret(
        &name,
        Some("ci-secret-value-0123"),
        &["api.example.com".to_owned()],
    )
    .unwrap();
    let info = vars.get(&name).unwrap().expect("listed");
    assert!(info.secret && info.set && info.value.is_none());
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(
        text.contains(&name) && !text.contains("ci-secret-value-0123"),
        "{text}"
    );
    assert_eq!(
        CredentialStore::new(SERVICE)
            .get(&format!("variable:{name}"))
            .unwrap()
            .as_deref(),
        Some("ci-secret-value-0123")
    );
    assert!(vars.delete(&name).unwrap());
    assert_eq!(
        CredentialStore::new(SERVICE)
            .get(&format!("variable:{name}"))
            .unwrap(),
        None,
        "the keychain entry went with the variable"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Secrets saved and deleted on several threads at once, each thread its own: a deleted one never comes back.
#[test]
fn a_deleted_secret_stays_deleted_while_others_are_saved() {
    std::thread::scope(|scope| {
        for thread in 0..4 {
            scope.spawn(move || {
                let store = CredentialStore::new(SERVICE);
                let accounts: Vec<String> = (0..25)
                    .map(|i| unique(&format!("threads-{thread}-{i}")))
                    .collect();
                let _cleanup = Cleanup(accounts.clone());
                for account in &accounts {
                    store.set(account, "value").unwrap();
                    assert!(store.delete(account).unwrap(), "{account} was removed");
                    assert_eq!(store.get(account).unwrap(), None, "{account} came back");
                }
                for account in &accounts {
                    assert_eq!(
                        store.get(account).unwrap(),
                        None,
                        "{account} came back later"
                    );
                }
            });
        }
    });
}
