//! App-lane launcher until M3 wires the real binary: builds a `LocalEngine` from the layered config
//! (`LEAXER_DEV_CONFIG`, `LEAXER_DATA_DIR`, …) and opens the UI on it.
//!
//! `cargo run -p leaxer-ui --example dev_app`; add `--no-engine` for the engine-less shell (before K7).

fn main() {
    let no_engine = std::env::args().any(|a| a == "--no-engine");
    let engine = (!no_engine).then(|| {
        let cwd = std::env::current_dir().expect("working directory");
        let config = leaxer_core::Config::load(&cwd).expect("configuration");
        leaxer_core::LocalEngine::start(config, false).expect("engine start")
    });
    leaxer_ui::run(engine);
}
