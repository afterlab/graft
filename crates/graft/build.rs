//! Windows: the program icon goes into graft.exe as a resource. Other targets need nothing.

use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let icon = manifest.join("../../assets/icon.ico");
    println!("cargo::rerun-if-changed={}", icon.display());
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("set by cargo"));
    let icon = icon.canonicalize().unwrap_or(icon);
    let rc = out.join("graft.rc");
    let path = icon.display().to_string().replace('\\', "/");
    std::fs::write(&rc, format!("1 ICON \"{path}\"\n")).expect("write graft.rc");
    // A build without a resource compiler (some cross builds) still links; it only lacks the icon.
    let _ = embed_resource::compile(&rc, embed_resource::NONE).manifest_optional();
}
