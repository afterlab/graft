//! A stand-in for NVIDIA's `nvidia-smi`, for the driver lookup tests (`src/host_tests.rs`) and CI's
//! first-run job, whose runners have no NVIDIA GPU. It answers the two queries Graft makes like a driver
//! 581.57 with a 24 GiB card: `--query-gpu=driver_version` prints `581.57`, `--query-gpu=memory.*`
//! prints `1024, 24576` (MiB used, total), and with the use, temperature and name after them also `37, 54, NVIDIA GeForce RTX 4090`. `FAKE_SMI_DRIVER` is another driver version and `FAKE_SMI_CARD` a card
//! (`NVIDIA GeForce GTX 1080, 6.1`) for `--query-gpu=name,compute_cap`. With `FAKE_SMI_HANG=1`, or when its file name contains
//! `hang`, it never answers (the time-limit test). Only the standard library, so CI can build it with
//! plain `rustc`.
//!
//! `cargo build -p graft-workers --example fake_nvidia_smi`

fn main() {
    let named_hang = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().contains("hang")))
        .unwrap_or(false);
    if named_hang || std::env::var_os("FAKE_SMI_HANG").is_some_and(|v| v == "1") {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
    }
    let query = std::env::args()
        .find_map(|a| a.strip_prefix("--query-gpu=").map(str::to_owned))
        .unwrap_or_default();
    if query.starts_with("driver_version") {
        println!(
            "{}",
            std::env::var("FAKE_SMI_DRIVER").unwrap_or_else(|_| "581.57".into())
        );
    } else if let (true, Ok(card)) = (query == "name,compute_cap", std::env::var("FAKE_SMI_CARD")) {
        println!("{card}");
    } else if query.starts_with("memory.used,memory.total,utilization") {
        println!("1024, 24576, 37, 54, NVIDIA GeForce RTX 4090");
    } else if query.starts_with("memory.") {
        println!("1024, 24576");
    } else {
        println!("fake nvidia-smi (driver 581.57)");
    }
}
