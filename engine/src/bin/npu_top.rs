//! `npu-top`: live terminal HUD for the Nemotron-NPU OpenAI server.

fn main() {
    if let Err(e) = nemotron_npu::hud::run_cli() {
        eprintln!("npu_top: {e}");
        std::process::exit(1);
    }
}
