use std::path::PathBuf;

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--headless-render") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("headless_out"));
        if let Err(e) = lumen_app::render_headless_verification(&out_dir, 960, 540) {
            eprintln!("Headless render failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    lumen_app::run_desktop();
}
